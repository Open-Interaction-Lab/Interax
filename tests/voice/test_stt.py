import pytest

pytest.importorskip("pipecat")

import asyncio
import base64
import json
import os
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from pipecat.frames.frames import (
    CancelFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from websockets.asyncio.server import ServerConnection, serve

from interax_voice.stt import QwenRealtimeSTTService
from omni_serving.asr_sse import create_app

CONNECT_WAIT = 0.3
SPEECH_TIMEOUT = 0.1
VAD_STOP_SECS = 0.2
WEATHER = "今天天气怎么样"


def segment(segment_id: int, text: str, is_final: bool) -> dict[str, Any]:
    return {
        "type": "transcription.segment",
        "segment_id": segment_id,
        "audio_start_ms": 0,
        "audio_end_ms": 1000,
        "text": text,
        "is_final": is_final,
    }


class FakeASRServer:
    """SGLang-Omni transcription session stand-in that records client events."""

    def __init__(
        self,
        on_connect: list[dict[str, Any]] | None = None,
        on_commit: list[dict[str, Any]] | None = None,
        drop_first_connection: bool = False,
    ):
        self.on_connect = on_connect or []
        self.on_commit = on_commit or []
        self.drop_first_connection = drop_first_connection
        self.connections = 0
        self.events: list[dict[str, Any]] = []
        self.closed = asyncio.Event()

    async def handle(self, websocket: ServerConnection) -> None:
        self.connections += 1
        session = {"id": "sess_1", "model": "qwen3-asr", "decode_interval_ms": 400}
        await websocket.send(json.dumps({"type": "session.created", "session": session}))
        for event in self.on_connect:
            await websocket.send(json.dumps(event))
        try:
            async for message in websocket:
                event = json.loads(message)
                self.events.append(event)
                if event["type"] == "session.update":
                    if self.drop_first_connection and self.connections == 1:
                        await websocket.close(code=1011)
                        return
                    await websocket.send(
                        json.dumps({"type": "session.updated", "session": session})
                    )
                elif event["type"] == "input_audio_buffer.commit":
                    for reply in self.on_commit:
                        await websocket.send(json.dumps(reply))
        finally:
            self.closed.set()

    def types(self) -> list[str]:
        return [event["type"] for event in self.events]

    def audio(self) -> bytes:
        return b"".join(
            base64.b64decode(event["audio"])
            for event in self.events
            if event["type"] == "input_audio_buffer.append"
        )


@asynccontextmanager
async def serving(server: FakeASRServer) -> AsyncIterator[str]:
    async with serve(server.handle, "127.0.0.1", 0) as ws_server:
        backend_port = next(iter(ws_server.sockets)).getsockname()[1]
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            adapter_port = probe.getsockname()[1]
        app = create_app(f"ws://127.0.0.1:{backend_port}/v1/realtime?intent=transcription")
        uvicorn_server = uvicorn.Server(
            uvicorn.Config(
                app, host="127.0.0.1", port=adapter_port, log_config=None, lifespan="off"
            )
        )
        task = asyncio.create_task(uvicorn_server.serve())
        while not uvicorn_server.started:
            await asyncio.sleep(0.01)
        try:
            yield f"http://127.0.0.1:{adapter_port}/v1/realtime/sessions"
        finally:
            uvicorn_server.should_exit = True
            await task


def pcm(seconds: float, sample_rate: int = 16000) -> bytes:
    return os.urandom(int(seconds * sample_rate) * 2)


def audio_frame(audio: bytes, sample_rate: int = 16000) -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=audio, sample_rate=sample_rate, num_channels=1)


def utterance(audio: bytes) -> list[Frame]:
    return [
        SleepFrame(sleep=CONNECT_WAIT),
        VADUserStartedSpeakingFrame(),
        audio_frame(audio),
        VADUserStoppedSpeakingFrame(stop_secs=VAD_STOP_SECS),
        SleepFrame(sleep=CONNECT_WAIT),
    ]


@pytest.mark.parametrize("language", [None, "English", "Chinese"])
async def test_session_update_preroll_append_and_commit(language: str | None) -> None:
    server = FakeASRServer()
    early, preroll, speech_a, speech_b, after = (pcm(0.5), pcm(1.0), pcm(0.2), pcm(0.2), pcm(0.2))
    async with serving(server) as url:
        await run_test(
            QwenRealtimeSTTService(url=url, language=language),
            frames_to_send=[
                SleepFrame(sleep=CONNECT_WAIT),
                audio_frame(early),
                audio_frame(preroll),
                VADUserStartedSpeakingFrame(),
                audio_frame(speech_a),
                audio_frame(speech_b),
                VADUserStoppedSpeakingFrame(stop_secs=VAD_STOP_SECS),
                audio_frame(after),
                SleepFrame(sleep=CONNECT_WAIT),
            ],
        )
        await asyncio.wait_for(server.closed.wait(), 2)

    assert server.events[0] == {
        "type": "session.update",
        "session": {"language": language, "turn_detection": None},
    }
    assert server.types()[1:] == [
        "input_audio_buffer.append",
        "input_audio_buffer.append",
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
        "transcription.done",
    ]
    # Only the last PREROLL_SECS before VAD start is sent; audio after the commit is held back.
    assert server.audio() == preroll + speech_a + speech_b


async def test_audio_before_session_is_flushed_once_ready() -> None:
    server = FakeASRServer()
    speech = pcm(0.3)
    async with serving(server) as url:
        await run_test(
            QwenRealtimeSTTService(url=url),
            frames_to_send=[
                VADUserStartedSpeakingFrame(),
                audio_frame(speech),
                SleepFrame(sleep=CONNECT_WAIT),
                VADUserStoppedSpeakingFrame(stop_secs=VAD_STOP_SECS),
                SleepFrame(sleep=CONNECT_WAIT),
            ],
        )

    assert server.types()[0] == "session.update"
    assert server.audio() == speech
    assert server.types()[-2:] == ["input_audio_buffer.commit", "transcription.done"]


async def test_resamples_to_16k() -> None:
    server = FakeASRServer()
    async with serving(server) as url:
        await run_test(
            QwenRealtimeSTTService(url=url, sample_rate=24000),
            frames_to_send=[
                SleepFrame(sleep=CONNECT_WAIT),
                VADUserStartedSpeakingFrame(),
                audio_frame(bytes(24000 * 2), sample_rate=24000),
                VADUserStoppedSpeakingFrame(stop_secs=VAD_STOP_SECS),
                SleepFrame(sleep=CONNECT_WAIT),
            ],
        )

    # One second at 24 kHz becomes about one second at 16 kHz (the stream filter holds a few ms).
    assert 15000 * 2 <= len(server.audio()) <= 16000 * 2


@pytest.mark.parametrize("language", [None, "Chinese"])
async def test_interim_replaces_and_final_is_finalized(language: str | None) -> None:
    server = FakeASRServer(
        on_commit=[
            segment(0, "今天", False),
            segment(0, "今天天汽", False),
            segment(0, "今天天气", False),
            segment(0, WEATHER, True),
            segment(1, "", True),
            {"type": "input_audio_buffer.committed", "segment_id": 1},
        ]
    )
    async with serving(server) as url:
        down, _ = await run_test(
            QwenRealtimeSTTService(url=url, language=language), frames_to_send=utterance(pcm(0.5))
        )

    interims = [frame for frame in down if isinstance(frame, InterimTranscriptionFrame)]
    finals = [frame for frame in down if isinstance(frame, TranscriptionFrame)]
    assert [frame.text for frame in interims] == ["今天", "今天天汽", "今天天气"]
    assert len(finals) == 1
    assert finals[0].text == WEATHER
    assert finals[0].finalized
    assert finals[0].language == (Language.ZH if language == "Chinese" else None)
    assert finals[0].timestamp
    assert finals[0].result == segment(0, WEATHER, True)


async def test_server_error_is_pushed_upstream() -> None:
    error = {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "code": "session_active",
            "message": "Language cannot change while audio is buffered.",
        },
    }
    server = FakeASRServer(on_connect=[error])
    async with serving(server) as url:
        _, up = await run_test(
            QwenRealtimeSTTService(url=url), frames_to_send=[SleepFrame(sleep=CONNECT_WAIT)]
        )

    errors = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert len(errors) == 1
    assert "session_active" in errors[0].error
    assert not errors[0].fatal


async def test_reconnects_after_server_drop() -> None:
    server = FakeASRServer(drop_first_connection=True, on_commit=[segment(0, WEATHER, True)])
    speech = pcm(0.3)
    async with serving(server) as url:
        down, _ = await run_test(QwenRealtimeSTTService(url=url), frames_to_send=utterance(speech))

    assert server.connections == 2
    assert server.types() == [
        "session.update",
        "session.update",
        "input_audio_buffer.append",
        "input_audio_buffer.commit",
        "transcription.done",
    ]
    assert server.audio() == speech
    assert [frame.text for frame in down if isinstance(frame, TranscriptionFrame)] == [WEATHER]


async def test_cancel_closes_without_transcription_done() -> None:
    server = FakeASRServer()
    async with serving(server) as url:
        await run_test(
            QwenRealtimeSTTService(url=url),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), CancelFrame()],
            send_end_frame=False,
        )
        await asyncio.wait_for(server.closed.wait(), 2)

    assert server.types() == ["session.update"]


async def test_final_transcript_reaches_context_without_aggregator_vad() -> None:
    server = FakeASRServer(on_commit=[segment(0, "今天天气", False), segment(0, WEATHER, True)])
    context = LLMContext()
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=SPEECH_TIMEOUT)]
            )
        ),
    )
    user_aggregator = aggregators.user()
    stopped_messages = []

    @user_aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        stopped_messages.append(message)

    async with serving(server) as url:
        down, _ = await run_test(
            Pipeline([QwenRealtimeSTTService(url=url), user_aggregator]),
            frames_to_send=utterance(pcm(0.5)) + [SleepFrame(sleep=SPEECH_TIMEOUT + 0.3)],
        )

    turn_frames = [
        type(frame)
        for frame in down
        if isinstance(frame, UserStartedSpeakingFrame | UserStoppedSpeakingFrame)
    ]
    assert turn_frames == [UserStartedSpeakingFrame, UserStoppedSpeakingFrame]
    assert [message.content for message in stopped_messages] == [WEATHER]
    assert context.get_messages() == [{"role": "user", "content": WEATHER}]


@pytest.mark.parametrize("body", [{}, {"language": None}, {"language": "English"}])
async def test_sse_adapter_preserves_optional_language(body: dict[str, str | None]) -> None:
    server = FakeASRServer()
    async with serving(server) as url:
        async with httpx.AsyncClient() as client:
            response = await client.post(url, json=body)
            assert response.status_code == 200
            session_id = response.json()["session_id"]
            response = await client.delete(f"{url}/{session_id}")
            assert response.status_code == 200
        await asyncio.wait_for(server.closed.wait(), 2)
    assert server.events[0] == {
        "type": "session.update",
        "session": {"language": body.get("language"), "turn_detection": None},
    }


async def test_auto_asr_reuses_one_session_across_utterances() -> None:
    server = FakeASRServer()
    async with serving(server) as url:
        await run_test(
            QwenRealtimeSTTService(url=url),
            frames_to_send=[*utterance(pcm(0.1)), *utterance(pcm(0.1))],
        )
    updates = [
        event["session"]["language"] for event in server.events if event["type"] == "session.update"
    ]
    assert updates == [None]
    assert server.types().count("input_audio_buffer.commit") == 2
