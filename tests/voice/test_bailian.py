"""Cloud speech contracts tested against local WebSocket endpoints."""

import pytest

pytest.importorskip("pipecat")

import asyncio
import base64
import re
import sys
import tomllib
from collections.abc import AsyncIterator
from pathlib import Path

import aiohttp
from aiohttp import web
from aiohttp.test_utils import BaseTestServer, TestServer
from pipecat.frames.frames import (
    CancelFrame,
    ErrorFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transcriptions.language import Language
from pydantic import JsonValue, SecretStr, TypeAdapter, ValidationError

from interax_voice.bailian import SpeechEvent, SpeechProtocol
from interax_voice.config import VoiceConfig, load_config
from interax_voice.server import probe_asr_protocol
from interax_voice.services import ASRConfig, BailianASRConfig, BailianTTSConfig, TTSConfig
from scripts import configure

PCM = bytes(range(256)) * 40


class SpeechServer:
    def __init__(self, protocol: str, *, is_asr: bool = False, failure: str = "") -> None:
        self.protocol = protocol
        self.is_asr = is_asr
        self.failure = failure
        self.first_audio_delay = 0.0
        self.events: list[dict[str, JsonValue]] = []
        self.audio = bytearray()
        self.authorization: list[str | None] = []
        self.closed = asyncio.Event()

    async def transcript(self, socket: web.WebSocketResponse) -> None:
        if self.protocol == "realtime":
            await socket.send_json(
                {
                    "type": "conversation.item.input_audio_transcription.text",
                    "text": "你好",
                    "stash": "世界",
                }
            )
            await socket.send_json(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "transcript": "你好世界",
                }
            )
        else:
            for sentence in [
                {"heartbeat": True},
                {"text": "你好", "sentence_end": False},
                {"text": "你好世界", "sentence_end": True, "end_time": None},
            ]:
                await socket.send_json(
                    {
                        "header": {"event": "result-generated"},
                        "payload": {"output": {"sentence": sentence}},
                    }
                )

    async def synthesis(self, socket: web.WebSocketResponse) -> None:
        await asyncio.sleep(self.first_audio_delay)
        if self.failure == "provider":
            await socket.send_json({"type": "error", "error": {"message": "private-text"}})
            return
        if self.failure == "closed":
            await socket.close()
            return
        if self.failure != "empty":
            for chunk in [PCM[:1], PCM[1:4001], PCM[4001:]]:
                if self.protocol == "realtime":
                    await socket.send_json(
                        {
                            "type": "response.audio.delta",
                            "delta": base64.b64encode(chunk).decode(),
                        }
                    )
                else:
                    await socket.send_bytes(chunk)
                await asyncio.sleep(0.005)
        if self.protocol == "realtime":
            await socket.send_json({"type": "response.done", "response": {"status": "completed"}})
        else:
            await socket.send_json({"header": {"event": "task-finished"}})

    async def handle(self, request: web.Request) -> web.WebSocketResponse:
        self.authorization.append(request.headers.get("Authorization"))
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        if self.protocol == "realtime":
            await socket.send_json({"type": "session.created"})
        try:
            async for message in socket:
                if message.type == aiohttp.WSMsgType.BINARY:
                    self.audio.extend(message.data)
                    continue
                if message.type != aiohttp.WSMsgType.TEXT:
                    continue
                event = message.json()
                self.events.append(event)
                kind = event.get("type", event.get("header", {}).get("action"))
                if kind == "session.update":
                    await socket.send_json({"type": "session.updated"})
                elif kind == "run-task":
                    await socket.send_json({"header": {"event": "task-started"}})
                    if event["header"]["streaming"] == "out":
                        await self.synthesis(socket)
                elif kind == "input_audio_buffer.append":
                    self.audio.extend(base64.b64decode(event["audio"]))
                elif kind == "input_audio_buffer.commit":
                    await self.transcript(socket)
                elif kind == "input_text_buffer.commit":
                    await self.synthesis(socket)
                elif kind in {"finish-task", "session.finish"}:
                    if self.is_asr and self.protocol == "inference" and self.audio:
                        await self.transcript(socket)
                    if not self.is_asr and kind == "finish-task":
                        await self.synthesis(socket)
                    elif self.protocol == "realtime":
                        await socket.send_json({"type": "session.finished"})
                    else:
                        await socket.send_json({"header": {"event": "task-finished"}})
        finally:
            self.closed.set()
        return socket


@pytest.fixture
async def speech_server() -> AsyncIterator[tuple[SpeechServer, BaseTestServer]]:
    fake = SpeechServer("realtime")
    app = web.Application()
    app.router.add_get("/speech", fake.handle)
    async with TestServer(app) as server:
        yield fake, server


def websocket_url(server: BaseTestServer) -> str:
    return str(server.make_url("/speech")).replace("http:", "ws:")


@pytest.mark.parametrize(
    ("protocol", "model", "voice"),
    [
        ("realtime", "qwen3-tts-flash-realtime", "Cherry"),
        ("inference", "qwen-audio-3.1-tts-plus", "longanhuan_v3.1"),
        ("inference", "qwen-audio-3.1-tts-flash", "longanhuan_v3.1"),
        ("inference", "cosyvoice-v3.5-plus", "cosyvoice-v3.5-plus-custom-voice"),
        ("inference", "cosyvoice-v3.5-flash", "cosyvoice-v3.5-flash-custom-voice"),
        ("inference", "cosyvoice-v3-plus", "longanyang"),
        ("inference", "cosyvoice-v3-flash", "longanyang"),
    ],
)
async def test_tts_pipeline_streams_pcm_and_releases_socket(
    speech_server, protocol: SpeechProtocol, model: str, voice: str
) -> None:
    fake, server = speech_server
    fake.protocol = protocol
    config = BailianTTSConfig(
        api_key=SecretStr("test-key"),
        url=websocket_url(server),
        protocol=protocol,
        model=model,
        voice=voice,
    )
    down, up = await run_test(
        config.build(),
        frames_to_send=[TTSSpeakFrame("你好世界")],
        pipeline_params=PipelineParams(audio_out_sample_rate=24000),
    )
    audio = [frame for frame in down if isinstance(frame, TTSAudioRawFrame)]
    assert b"".join(frame.audio for frame in audio) == PCM
    assert len(audio) > 1
    assert all(len(frame.audio) % 2 == 0 for frame in audio)
    assert any(isinstance(frame, TTSStartedFrame) for frame in down)
    assert any(isinstance(frame, TTSStoppedFrame) for frame in down)
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert fake.authorization == ["Bearer test-key"]
    if protocol == "inference":
        assert fake.events[0]["payload"]["model"] == model
        assert fake.events[0]["payload"]["parameters"]["voice"] == voice
    await asyncio.wait_for(fake.closed.wait(), 1)


@pytest.mark.parametrize(("language", "expected"), [("en", "English"), ("zh", "Chinese")])
async def test_realtime_tts_uses_session_language(speech_server, language, expected) -> None:
    fake, server = speech_server
    service = BailianTTSConfig(api_key=SecretStr("key"), url=websocket_url(server)).build()
    service.language_provider = lambda: language
    await run_test(service, frames_to_send=[TTSSpeakFrame("Hello 世界")])
    assert fake.events[0]["session"]["language_type"] == expected


@pytest.mark.parametrize("language", ["en", "zh"])
async def test_cloud_bailian_preset_sends_synthesis_hint(
    speech_server, tmp_path, monkeypatch, language
):
    fake, server = speech_server
    fake.protocol = "inference"
    path = tmp_path / "voice.toml"
    monkeypatch.setattr(
        sys, "argv", ["configure", "--preset", "cloud-bailian", "--output", str(path)]
    )
    configure.main()
    monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
    config = load_config(path, {"INTERAX_VOICE_TTS_URL": websocket_url(server)})
    assert isinstance(config.tts, BailianTTSConfig)
    service = config.tts.build()
    service.language_provider = lambda: language
    await run_test(service, frames_to_send=[TTSSpeakFrame("110")])
    assert fake.events[0]["header"]["action"] == "run-task"
    assert fake.events[0]["payload"]["model"] == "cosyvoice-v3-flash"
    assert fake.events[0]["payload"]["parameters"]["language_hints"] == [language]


async def test_tts_preserves_context_during_cloud_first_audio_latency(speech_server) -> None:
    fake, server = speech_server
    fake.first_audio_delay = 3.1
    down, up = await run_test(
        BailianTTSConfig(api_key=SecretStr("test-key"), url=websocket_url(server)).build(),
        frames_to_send=[TTSSpeakFrame("你好世界")],
    )
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down)
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert sum(isinstance(frame, TTSStartedFrame) for frame in down) == 1
    assert sum(isinstance(frame, TTSStoppedFrame) for frame in down) == 1


async def test_tts_cancellation_closes_pending_cloud_request() -> None:
    disconnected = asyncio.Event()

    async def handle(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.send_json({"type": "session.created"})
        async for message in socket:
            if message.type == aiohttp.WSMsgType.TEXT:
                if message.json()["type"] == "session.update":
                    await socket.send_json({"type": "session.updated"})
        disconnected.set()
        return socket

    app = web.Application()
    app.router.add_get("/speech", handle)
    async with TestServer(app) as server:
        down, _ = await run_test(
            BailianTTSConfig(api_key=SecretStr("test-key"), url=websocket_url(server)).build(),
            frames_to_send=[TTSSpeakFrame("你好"), SleepFrame(0.1), CancelFrame()],
            send_end_frame=False,
        )
        await asyncio.wait_for(disconnected.wait(), 1)
    assert not [frame for frame in down if isinstance(frame, TTSAudioRawFrame)]


@pytest.mark.parametrize(
    "model",
    ["paraformer-realtime-v2", "fun-asr-realtime", "qwen-audio-3.1-asr-flash-streaming"],
)
async def test_asr_concurrent_sessions_have_separate_tasks(speech_server, model: str) -> None:
    fake, server = speech_server
    fake.protocol, fake.is_asr = "inference", True
    config = BailianASRConfig(
        api_key=SecretStr("test-key"),
        protocol="inference",
        model=model,
        url=websocket_url(server),
    )
    sessions = await asyncio.gather(
        *[
            run_test(
                config.build(),
                frames_to_send=[InputAudioRawFrame(bytes(6400), 16000, 1)],
            )
            for _ in range(2)
        ]
    )
    task_ids = {
        event["header"]["task_id"]
        for event in fake.events
        if event["header"]["action"] == "run-task"
    }
    assert len(task_ids) == 2
    assert all(
        event["payload"]["parameters"]["heartbeat"]
        for event in fake.events
        if event["header"]["action"] == "run-task"
    )
    for down, up in sessions:
        assert any(isinstance(frame, TranscriptionFrame) for frame in down)
        assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


@pytest.mark.parametrize("failure", ["provider", "closed", "empty"])
async def test_tts_reports_failed_stream(speech_server, failure: str) -> None:
    fake, server = speech_server
    fake.failure = failure
    down, up = await run_test(
        BailianTTSConfig(api_key=SecretStr("test-key"), url=websocket_url(server)).build(),
        frames_to_send=[TTSSpeakFrame("private-text")],
    )
    errors = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert errors and all("private-text" not in frame.error for frame in errors)
    assert not [frame for frame in down if isinstance(frame, TTSAudioRawFrame)]


@pytest.mark.parametrize("protocol", ["realtime", "inference"])
async def test_asr_pipeline_emits_interim_and_final(
    speech_server, protocol: SpeechProtocol
) -> None:
    fake, server = speech_server
    fake.protocol, fake.is_asr = protocol, True
    service = BailianASRConfig(
        api_key=SecretStr("test-key"),
        url=websocket_url(server),
        protocol=protocol,
    ).build()
    down, up = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(bytes(6400), 16000, 1),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(0.1),
        ],
    )
    finals = [frame for frame in down if isinstance(frame, TranscriptionFrame)]
    assert finals and finals[-1].text == "你好世界" and finals[-1].finalized
    assert finals[-1].language is None
    if protocol == "realtime":
        assert "language" not in fake.events[0]["session"]["input_audio_transcription"]
    else:
        assert fake.events[0]["payload"]["parameters"]["language_hints"] == ["zh", "en"]
    assert any(isinstance(frame, InterimTranscriptionFrame) for frame in down)
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert len(fake.audio) == 6400
    await asyncio.wait_for(fake.closed.wait(), 1)


@pytest.mark.parametrize("protocol", ["realtime", "inference"])
async def test_asr_probe_validates_handshake_and_closes_connection(
    speech_server, protocol: SpeechProtocol, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, server = speech_server
    fake.protocol, fake.is_asr = protocol, True
    monkeypatch.setenv("DASHSCOPE_API_KEY", "probe-key")
    config = BailianASRConfig(url=websocket_url(server), protocol=protocol, language=Language.EN)
    async with aiohttp.ClientSession() as http:
        assert (await probe_asr_protocol(http, config))["ok"]
    await asyncio.wait_for(fake.closed.wait(), 1)
    assert fake.authorization == ["Bearer probe-key"]
    if protocol == "realtime":
        assert fake.events[0]["session"]["input_audio_transcription"] == {"language": "en"}
    else:
        assert fake.events[0]["payload"]["parameters"]["language_hints"] == ["en"]
    assert not fake.audio
    assert all(event.get("header", {}).get("action") != "finish-task" for event in fake.events)


def test_config_uses_toml_key_and_preserves_local_defaults() -> None:
    config = TypeAdapter(ASRConfig).validate_python({"provider": "bailian", "api_key": "test-key"})
    assert isinstance(config, BailianASRConfig)
    assert "test-key" not in repr(config)
    assert VoiceConfig().asr.provider == "qwen_realtime"
    assert VoiceConfig().tts.provider == "qwen3_tts"


@pytest.mark.parametrize("provider", [BailianASRConfig, BailianTTSConfig])
def test_bailian_credentials(
    provider: type[BailianASRConfig] | type[BailianTTSConfig], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    config = provider()
    with pytest.raises(ValueError, match="DASHSCOPE_API_KEY"):
        config.build()
    with pytest.raises(ValueError, match="api_key_env"):
        provider(api_key_env=None).resolve_api_key()
    with pytest.raises(ValidationError, match="extra_forbidden"):
        provider.model_validate({"unknown": 1})

    monkeypatch.setenv("DASHSCOPE_API_KEY", "default-key")
    monkeypatch.setenv("SPEECH_KEY", "custom-key")
    assert config.build().api_key == "default-key"
    assert provider(api_key=SecretStr(""), api_key_env="SPEECH_KEY").build().api_key == "custom-key"
    direct = provider(api_key=SecretStr("file-key"), api_key_env="SPEECH_KEY")
    assert direct.build().api_key == "file-key"
    assert "file-key" not in repr(direct)


@pytest.mark.parametrize(
    "fields",
    [
        {"api_key": "key", "unknown": 1},
        {"api_key": "key", "url": "https://example.com"},
        {"api_key": "key", "sample_rate": 8000},
    ],
)
def test_asr_rejects_invalid_configuration(fields: dict[str, JsonValue]) -> None:
    with pytest.raises(ValidationError):
        BailianASRConfig.model_validate(fields)


def test_provider_events_validate_nested_types() -> None:
    with pytest.raises(ValidationError):
        SpeechEvent.model_validate({"payload": {"output": {"sentence": {"text": 42}}}})


def test_realtime_asr_transcription_failure_is_reported() -> None:
    event = SpeechEvent.model_validate(
        {
            "type": "conversation.item.input_audio_transcription.failed",
            "error": {"code": "invalid_audio", "message": "private-audio-details"},
        }
    )
    with pytest.raises(ValueError, match="invalid_audio") as failure:
        event.check_error()
    assert "private-audio-details" not in str(failure.value)


async def test_realtime_asr_preserves_preroll_and_pads_short_commit(speech_server) -> None:
    fake, server = speech_server
    fake.is_asr = True
    service = BailianASRConfig(api_key=SecretStr("test-key"), url=websocket_url(server)).build()
    down, up = await run_test(
        service,
        frames_to_send=[
            InputAudioRawFrame(bytes(640), 16000, 1),
            VADUserStartedSpeakingFrame(),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(0.1),
        ],
    )
    assert len(fake.audio) == 3200
    assert any(isinstance(frame, TranscriptionFrame) for frame in down)
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]
    identifiers = [event["event_id"] for event in fake.events]
    assert len(identifiers) == len(set(identifiers))


async def test_realtime_asr_commits_repeated_turns(speech_server) -> None:
    fake, server = speech_server
    fake.is_asr = True
    service = BailianASRConfig(api_key=SecretStr("test-key"), url=websocket_url(server)).build()
    down, up = await run_test(
        service,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(bytes(6400), 16000, 1),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(0.1),
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(bytes(6400), 16000, 1),
            VADUserStoppedSpeakingFrame(),
            SleepFrame(0.1),
        ],
    )
    assert len([frame for frame in down if isinstance(frame, TranscriptionFrame)]) == 2
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


async def test_tts_resamples_to_pipeline_output_rate(speech_server) -> None:
    _, server = speech_server
    down, up = await run_test(
        BailianTTSConfig(api_key=SecretStr("test-key"), url=websocket_url(server)).build(),
        frames_to_send=[TTSSpeakFrame("你好")],
        pipeline_params=PipelineParams(audio_out_sample_rate=16000),
    )
    audio = [frame for frame in down if isinstance(frame, TTSAudioRawFrame)]
    assert all(frame.sample_rate == 16000 for frame in audio)
    assert abs(sum(len(frame.audio) for frame in audio) - len(PCM) * 2 / 3) < 8
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


@pytest.mark.parametrize("server_rate", [8000, 16000])
async def test_asr_resamples_browser_audio(speech_server, server_rate: int) -> None:
    fake, server = speech_server
    fake.protocol, fake.is_asr = "inference", True
    service = BailianASRConfig.model_validate(
        {
            "api_key": "test-key",
            "url": websocket_url(server),
            "protocol": "inference",
            "model": "paraformer-realtime-v2",
            "sample_rate": server_rate,
        }
    ).build()
    down, up = await run_test(
        service,
        frames_to_send=[InputAudioRawFrame(bytes(48000 * 2), 48000, 1)],
        pipeline_params=PipelineParams(audio_in_sample_rate=48000),
    )
    assert len(fake.audio) == server_rate * 2
    assert any(isinstance(frame, TranscriptionFrame) for frame in down)
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


async def test_sambert_sends_complete_text_without_voice(speech_server) -> None:
    fake, server = speech_server
    fake.protocol = "inference"
    service = BailianTTSConfig(
        api_key=SecretStr("test-key"),
        url=websocket_url(server),
        protocol="inference",
        model="sambert-zhichu-v1",
    ).build()
    service.language_provider = lambda: "en"
    down, up = await run_test(
        service,
        frames_to_send=[TTSSpeakFrame("你好")],
    )
    assert any(isinstance(frame, TTSAudioRawFrame) for frame in down)
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert fake.events == [
        {
            "header": {
                "action": "run-task",
                "task_id": fake.events[0]["header"]["task_id"],
                "streaming": "out",
            },
            "payload": {
                "task_group": "audio",
                "task": "tts",
                "function": "SpeechSynthesizer",
                "model": "sambert-zhichu-v1",
                "parameters": {"text_type": "PlainText", "format": "pcm", "sample_rate": 24000},
                "input": {"text": "你好"},
            },
        }
    ]


async def test_tts_yields_first_chunk_before_provider_completion() -> None:
    can_finish = asyncio.Event()
    disconnected = asyncio.Event()

    async def handle(request: web.Request) -> web.WebSocketResponse:
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.send_json({"header": {"event": "task-started"}})
        async for message in socket:
            if (
                message.type == aiohttp.WSMsgType.TEXT
                and message.json()["header"]["action"] == "finish-task"
            ):
                await socket.send_bytes(PCM)
                await can_finish.wait()
                await socket.send_json({"header": {"event": "task-finished"}})
        disconnected.set()
        return socket

    app = web.Application()
    app.router.add_get("/speech", handle)
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        service = BailianTTSConfig(
            api_key=SecretStr("test-key"),
            url=websocket_url(server),
            protocol="inference",
            model="cosyvoice-v3-plus",
        ).build()
        async with http.ws_connect(service.url) as socket:
            chunks = service.audio_chunks(socket, "你好")
            assert await asyncio.wait_for(anext(chunks), 1) == PCM
            can_finish.set()
            assert [chunk async for chunk in chunks] == []
        await asyncio.wait_for(disconnected.wait(), 1)


@pytest.mark.parametrize("status", ["failed", "incomplete", "cancelled"])
def test_realtime_tts_rejects_unsuccessful_response(status: str) -> None:
    event = SpeechEvent.model_validate({"type": "response.done", "response": {"status": status}})
    with pytest.raises(ValueError, match="did not complete"):
        event.check_error()


def test_all_example_speech_alternatives_parse() -> None:
    example = (Path(__file__).parents[2] / "interax.example.toml").read_text()
    alternatives = re.findall(r"(?m)^# \[(asr|tts)\]\n((?:# [a-z_]+ = [^\n]+\n)+)", example)
    assert len(alternatives) == 6
    for section, body in alternatives:
        fields = tomllib.loads(body.replace("# ", ""))
        adapter = TypeAdapter(ASRConfig) if section == "asr" else TypeAdapter(TTSConfig)
        assert adapter.validate_python(fields).provider in {"bailian", "openai"}
