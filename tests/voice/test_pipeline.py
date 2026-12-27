import pytest

pytest.importorskip("pipecat")

import asyncio
import errno
import json
import re
import socket
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import AsyncMock, Mock

import aiohttp
import numpy as np
import uvicorn
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import WebSocket
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.audio.turn.smart_turn.base_smart_turn import BaseSmartTurn, SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.frames.frames import (
    Frame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    StartFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.observers.user_bot_latency_observer import (
    LatencyBreakdown,
    LatencyContribution,
    LatencyOwnerKind,
    UserBotLatencyObserver,
)
from pipecat.pipeline.parallel_pipeline import ParallelPipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMUserAggregator
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIObserver, RTVIServerMessageFrame
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIClientMessageFrame,
    RTVIConfigureObserverFrame,
)
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_output import BaseOutputTransport
from pipecat.transports.base_transport import BaseTransport, TransportParams
from websockets.asyncio.server import ServerConnection, serve

from interax_voice import pipeline
from interax_voice.application import SessionExtension, VoiceApplication, VoiceSession
from interax_voice.backend.interface import BackendEvent, TaskUpdated
from interax_voice.backend.processor import TOOLS, BackendTaskProcessor
from interax_voice.config import (
    A2AConfig,
    AgentConfig,
    RecordingConfig,
    TurnConfig,
    VoiceConfig,
)
from interax_voice.conversations import (
    ConversationRecorder,
    ConversationStore,
    Turn,
    new_conversation,
)
from interax_voice.harness.action_tags import ActionTagProcessor
from interax_voice.harness.character_task.character_task_harness import CHARACTER_TASK_PROMPT
from interax_voice.harness.prompt.total_prompt import LANGUAGE_PROMPT_EN, build_system_prompt
from interax_voice.jobs import JobStore
from interax_voice.jobs.tools import JobTools
from interax_voice.live import OpenAILiveLLMService
from interax_voice.pipeline import (
    AUDIO_IN_SAMPLE_RATE,
    AUDIO_LAYER_FAILED,
    AUDIO_OUT_SAMPLE_RATE,
    FUNCTION_CALL_REPORT_LEVEL,
    ToolFillers,
    TurnSchemes,
    create_pipeline,
    create_worker,
    log_latency_breakdown,
    resolve_turn_schemes,
    run_session,
)
from interax_voice.recording import AudioTrack, SessionRecording
from interax_voice.search import SearchConfig
from interax_voice.services import (
    DeepSeekLLMConfig,
    OpenAILiveLLMConfig,
    OpenAILLMConfig,
    OpenAITTSConfig,
    Qwen3TTSConfig,
    QwenRealtimeASRConfig,
)
from interax_voice.trace import SessionTrace, TraceObserver
from interax_voice.turn import (
    ChineseCharsUserTurnStartStrategy,
    ChineseTurnStopStrategy,
)
from interax_voice.voxturn import (
    VoxTurnAnalyzer,
    VoxTurnClient,
    VoxTurnError,
    VoxTurnStopStrategy,
    VoxTurnUserTurnStartStrategy,
)
from omni_serving.asr_sse import create_app as create_asr_sse_app
from voice_intent.config import IntentConfig
from voice_intent.model import Decision
from voice_mem.config import MEMORY_AUDIO, MemoryAudio, MemoryConfig
from voice_mem.processor import MemoryRecallProcessor
from voice_mem.store import MemoryStore, Recall

from .test_recording import new_recording
from .test_search import FakeSearch
from .test_search import result as search_result

FIXTURES = Path(__file__).parent / "fixtures"
LLM_KEY_ENV = "INTERAX_VOICE_TEST_LLM_KEY"
TTS_SAMPLE_RATE = 24000
SENTENCE_SECS = 2.0
CONNECT_WAIT = 0.3
FRAME_SECS = 0.02
PIPELINE_PARAMS = PipelineParams(
    audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE, audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE
)
# The session tests script SmartTurn, and must not reach a VoxTurn service running nearby.
OLD_TURN = TurnConfig(eot="smartturn", barge_in="lexicon")


class FakeASR:
    """SGLang-Omni transcription stand-in: one final per commit, optional interim per segment."""

    def __init__(self, finals: list[str], interims: dict[int, str]):
        self.finals = finals
        self.interims = interims
        self.session_languages: list[str | None] = []

    async def handle(self, websocket: ServerConnection) -> None:
        session = {"id": "sess", "model": "qwen3-asr", "decode_interval_ms": 400}
        await websocket.send(json.dumps({"type": "session.created", "session": session}))
        num_commits = 0
        interim_sent = False
        async for message in websocket:
            event = json.loads(message)
            if event["type"] == "session.update":
                self.session_languages.append(event["session"]["language"])
            elif event["type"] == "input_audio_buffer.append" and not interim_sent:
                interim_sent = True
                if num_commits in self.interims:
                    await websocket.send(segment(num_commits, self.interims[num_commits], False))
            elif event["type"] == "input_audio_buffer.commit":
                await websocket.send(segment(num_commits, self.finals[num_commits], True))
                num_commits += 1
                interim_sent = False


def segment(segment_id: int, text: str, is_final: bool) -> str:
    return json.dumps(
        {
            "type": "transcription.segment",
            "segment_id": segment_id,
            "audio_start_ms": 0,
            "audio_end_ms": 1000,
            "text": text,
            "is_final": is_final,
        }
    )


class FakeModels:
    """OpenAI-compatible chat completions and Qwen TTS speech stand-in.

    A reply is text, a ``(function name, arguments)`` call, or a list of calls.
    """

    def __init__(
        self,
        replies: list[str | tuple[str, dict[str, Any]] | list[tuple[str, dict[str, Any]]]],
        before_tool_reply: str | list[str] = "",
    ):
        self.replies = replies
        self.before_tool_reply = before_tool_reply
        self.chat_requests: list[dict[str, Any]] = []
        self.speech_inputs: list[str] = []
        self.speech_requests: list[dict[str, object]] = []
        self.speech_times: list[float] = []

    async def chat(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        reply = self.replies[len(self.chat_requests)]
        self.chat_requests.append(body)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if isinstance(reply, str):
            deltas = [{"role": "assistant", "content": ""}] + [{"content": c} for c in reply]
            finish_reason = "stop"
        else:
            calls = reply if isinstance(reply, list) else [reply]
            tool_calls = [
                {
                    "index": index,
                    "id": f"call-{index + 1}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
                for index, (name, arguments) in enumerate(calls)
            ]
            deltas = [
                {"role": "assistant", "content": None, "tool_calls": [call]} for call in tool_calls
            ]
            preamble = self.before_tool_reply
            if isinstance(preamble, list):
                chunks = preamble[len(self.chat_requests) - 1] + "\n"
                deltas[0:0] = [{"role": "assistant", "content": char} for char in chunks]
            elif preamble:
                deltas.insert(0, {"role": "assistant", "content": preamble + "\n"})
            finish_reason = "tool_calls"
        for delta in deltas:
            await response.write(chunk_event(delta, None))
        await response.write(chunk_event({}, finish_reason))
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    async def speech(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.speech_requests.append(body)
        self.speech_inputs.append(body["input"])
        self.speech_times.append(time.monotonic())
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        # Audible (non-silent) audio, so the TTS pause limiter keeps the full sentence.
        pcm = b"\x00\x10\x00\xf0" * int(SENTENCE_SECS * TTS_SAMPLE_RATE / 2)
        for offset in range(0, len(pcm), 4800):
            await response.write(pcm[offset : offset + 4800])
        await response.write_eof()
        return response


def chunk_event(delta: dict[str, Any], finish_reason: str | None) -> bytes:
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    chunk = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "fake",
        "choices": [choice],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


class FakeInterax:
    """A2A 1.0 JSON-RPC stand-in; no model or native backend access."""

    def __init__(self, delegate_s: float = 0.0):
        self.completed = True
        self.calls: list[tuple[str, Any]] = []
        self.delegate_s = delegate_s
        self.delegated_at = 0.0
        self.context_id = "ctx1"

    async def card(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "name": "Test agent",
                "description": "Prepare slides",
                "version": "1",
                "supportedInterfaces": [
                    {
                        "url": str(request.url.with_path("/a2a")),
                        "protocolBinding": "JSONRPC",
                        "protocolVersion": "1.0",
                    }
                ],
                "capabilities": {},
                "defaultInputModes": ["text/plain"],
                "defaultOutputModes": ["text/plain"],
                "skills": [],
            }
        )

    async def rpc(self, request: web.Request) -> web.Response:
        data = await request.json()
        method = data["method"]
        if method == "SendMessage":
            msg = data["params"]["message"]
            assert data["params"]["configuration"]["returnImmediately"] is True
            args = {"agent": "interax", "message": msg["parts"][0]["text"]}
            if msg.get("contextId"):
                args["context_id"] = msg["contextId"]
                self.context_id = msg["contextId"]
            if "metadata" in msg:
                args["metadata"] = msg["metadata"]
            self.calls.append((method, args))
            await asyncio.sleep(self.delegate_s)
            self.delegated_at = time.monotonic()
        state = "WORKING" if method == "SendMessage" or not self.completed else "COMPLETED"
        task = {
            "id": "t1",
            "contextId": self.context_id,
            "status": {"state": "TASK_STATE_" + state},
            "artifacts": [{"artifactId": "answer", "parts": [{"text": "Slides ready"}]}],
        }
        result = {"task": task} if method == "SendMessage" else task
        return web.json_response({"jsonrpc": "2.0", "id": data["id"], "result": result})


class PlaybackOutputTransport(BaseOutputTransport):
    """Output transport that plays audio in real time and records it and client messages."""

    def __init__(self, params: TransportParams):
        super().__init__(params)
        self.audio: list[OutputAudioRawFrame] = []
        self.messages: list[Any] = []

    async def send_message(
        self, frame: OutputTransportMessageFrame | OutputTransportMessageUrgentFrame
    ):
        self.messages.append(frame.message)

    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        self.audio.append(frame)
        await asyncio.sleep(len(frame.audio) / 2 / frame.sample_rate)
        return True


class FakeInputTransport(BaseInputTransport):
    async def start(self, frame: StartFrame):
        await super().start(frame)
        await self.set_transport_ready(frame)


class FakeTransport(BaseTransport):
    def __init__(self):
        super().__init__()
        params = TransportParams(audio_in_enabled=True, audio_out_enabled=True)
        self.input_transport = FakeInputTransport(params)
        self.output_transport = PlaybackOutputTransport(params)

    def input(self) -> FakeInputTransport:
        return self.input_transport

    def output(self) -> PlaybackOutputTransport:
        return self.output_transport


@asynccontextmanager
async def fake_upstreams(
    asr: FakeASR,
    models: FakeModels,
    interax: FakeInterax | None = None,
    search: FakeSearch | None = None,
) -> AsyncIterator[VoiceConfig]:
    app = web.Application()
    app.router.add_post("/v1/chat/completions", models.chat)
    app.router.add_post("/v1/audio/speech", models.speech)
    app.router.add_post("/v1/tools/search", (search or FakeSearch([])).search)
    interax = interax or FakeInterax()
    app.router.add_get("/.well-known/agent-card.json", interax.card)
    app.router.add_post("/a2a", interax.rpc)
    async with (
        serve(asr.handle, "127.0.0.1", 0) as asr_server,
        TestServer(app) as http_server,
    ):
        asr_port = next(iter(asr_server.sockets)).getsockname()[1]
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            adapter_port = probe.getsockname()[1]
        adapter = uvicorn.Server(
            uvicorn.Config(
                create_asr_sse_app(f"ws://127.0.0.1:{asr_port}/v1/realtime?intent=transcription"),
                host="127.0.0.1",
                port=adapter_port,
                log_config=None,
                lifespan="off",
            )
        )
        adapter_task = asyncio.create_task(adapter.serve())
        while not adapter.started:
            await asyncio.sleep(0.01)
        base_url = str(http_server.make_url("")).rstrip("/")
        try:
            yield VoiceConfig(
                asr=QwenRealtimeASRConfig(
                    url=f"http://127.0.0.1:{adapter_port}/v1/realtime/sessions"
                ),
                tts=Qwen3TTSConfig(base_url=base_url, sample_rate=TTS_SAMPLE_RATE),
                llm=DeepSeekLLMConfig(
                    base_url=f"{base_url}/v1", model="fake-chat", api_key_env=LLM_KEY_ENV
                ),
                a2a=A2AConfig(agents={"interax": AgentConfig(url=base_url)}, poll_interval_s=0.05),
                turn=OLD_TURN,
                search=SearchConfig(base_url=base_url),
            )
        finally:
            adapter.should_exit = True
            await adapter_task


class ScriptedSmartTurn(BaseSmartTurn):
    """SmartTurn with a fixed verdict, since the real model needs real speech."""

    def __init__(self, *, complete: bool, params: SmartTurnParams):
        super().__init__(params=params)
        self.complete = complete

    def _predict_endpoint(self, audio_array: np.ndarray) -> dict[str, Any]:
        return {"prediction": int(self.complete), "probability": float(self.complete)}


def script_smart_turn(monkeypatch: pytest.MonkeyPatch, *, complete: bool) -> None:
    monkeypatch.setattr(
        pipeline,
        "LocalSmartTurnAnalyzerV3",
        lambda params: ScriptedSmartTurn(complete=complete, params=params),
    )


@pytest.fixture(autouse=True)
def session_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the LLM key; SmartTurn calls every turn complete unless a test scripts it."""
    monkeypatch.setenv(LLM_KEY_ENV, "test-key")
    script_smart_turn(monkeypatch, complete=True)


def silence(seconds: float) -> list[Frame]:
    """Real-time paced silent microphone audio; Silero VAD stays quiet on it."""
    frame_bytes = int(FRAME_SECS * AUDIO_IN_SAMPLE_RATE) * 2
    frames: list[Frame] = []
    for _ in range(int(seconds / FRAME_SECS)):
        frames.append(InputAudioRawFrame(bytes(frame_bytes), AUDIO_IN_SAMPLE_RATE, 1))
        frames.append(SleepFrame(sleep=FRAME_SECS))
    return frames


def utterance() -> list[Frame]:
    return [
        *silence(0.2),
        VADUserStartedSpeakingFrame(),
        *silence(0.3),
        VADUserStoppedSpeakingFrame(stop_secs=0.2),
    ]


@pytest.mark.parametrize(
    ("page_language", "expected_asr_language"), [("en", "English"), ("zh", "Chinese")]
)
async def test_asr_session_uses_page_language(
    page_language: Literal["en", "zh"], expected_asr_language: str
) -> None:
    asr = FakeASR(finals=[], interims={})
    async with fake_upstreams(asr, FakeModels([])) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(
                config,
                FakeTransport(),
                http,
                "client:language",
                conversation_language=page_language,
            ),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT)],
            pipeline_params=PIPELINE_PARAMS,
        )

    assert asr.session_languages == [expected_asr_language]


@pytest.mark.parametrize("tag", ["", "<answer>"])
async def test_user_turn_runs_llm_and_speaks_reply(tag: str):
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=[tag + "今天是晴天。"])
    transport = FakeTransport()
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, transport, http, "client:1"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(2.0)],
            pipeline_params=PIPELINE_PARAMS,
        )

    assert len(models.chat_requests) == 1
    request = models.chat_requests[0]
    assert request["model"] == "fake-chat"
    assert request["thinking"] == {"type": "disabled"}
    assert [tool["function"]["name"] for tool in request["tools"]] == [
        "send_message",
        "get_task",
        "cancel_task",
        "create_job",
        "update_job",
        "get_job",
        "web_search",
    ]
    system, capabilities, user = request["messages"]
    # Pipecat appends its own note on async tools to the system instruction.
    assert system["role"] == "system"
    assert system["content"].startswith(build_system_prompt(search_enabled=True, language="en"))
    assert user == {"role": "user", "content": "今天天气怎么样"}
    assert models.speech_inputs == ["今天是晴天。"]
    assert sum(len(frame.audio) for frame in transport.output_transport.audio) > 0


def trace_batches(transport: "FakeTransport") -> list[list[dict[str, Any]]]:
    """The events of each trace message the page received."""
    return [
        message["data"]["events"]
        for message in transport.output_transport.messages
        if message.get("type") == "server-message" and message["data"].get("kind") == "trace"
    ]


async def test_trace_stays_on_the_server_until_the_page_subscribes():
    asr = FakeASR(finals=["一", "二", "三", "四", "五"], interims={})
    models = FakeModels(replies=["好。"] * 5)
    transport = FakeTransport()
    trace = SessionTrace()
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        turns = [frame for _ in range(5) for frame in [*utterance(), *silence(2.0)]]
        await run_test(
            create_pipeline(config, transport, http, "client:1", trace=trace),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *turns],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    assert len(models.chat_requests) == 5
    assert trace_batches(transport) == []
    # The events were kept all the same, for a page that subscribes later.
    trace.subscribe(True)
    assert len([e for e in trace.drain() if e.track == "tts"]) == 5


async def test_subscribing_sends_the_kept_trace_then_new_events():
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=["今天是晴天。"])
    transport = FakeTransport()
    trace = SessionTrace()
    earlier = trace.record("asr", "open")
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, transport, http, "client:1", trace=trace),
            frames_to_send=[
                SleepFrame(sleep=CONNECT_WAIT),
                RTVIClientMessageFrame(msg_id="t", type="trace", data={"on": True}),
                *utterance(),
                *silence(2.0),
            ],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    batches = trace_batches(transport)
    assert batches[0][0] == earlier.to_dict()
    ids = [event["id"] for batch in batches for event in batch]
    assert ids == sorted(set(ids))


async def test_a_recorded_session_keeps_the_text_off_the_pushed_trace(tmp_path: Path):
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=["今天是晴天。"])
    transport = FakeTransport()
    recording = SessionRecording(
        tmp_path,
        "client:1",
        None,
        user_sample_rate=AUDIO_IN_SAMPLE_RATE,
        bot_sample_rate=AUDIO_OUT_SAMPLE_RATE,
    )
    trace = SessionTrace(sink=recording.event)
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, transport, http, "client:1", trace=trace),
            frames_to_send=[
                SleepFrame(sleep=CONNECT_WAIT),
                RTVIClientMessageFrame(msg_id="t", type="trace", data={"on": True}),
                *utterance(),
                *silence(2.0),
            ],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
            observers=[TraceObserver(trace)],
        )
    await recording.close()

    events = [
        json.loads(line) for line in (recording.directory / "events.jsonl").read_text().splitlines()
    ]
    [final] = [e for e in events if (e["track"], e["kind"]) == ("asr", "final")]
    assert final["content"] == {"text": "今天天气怎么样"}
    pushed = json.dumps(trace_batches(transport), ensure_ascii=False)
    assert '"final"' in pushed
    assert "今天" not in pushed and "content" not in pushed


@pytest.mark.parametrize("with_context_note", [False, True], ids=["plain", "with-note"])
async def test_trace_observer_follows_a_real_turn(with_context_note: bool) -> None:
    asr = FakeASR(finals=["今天天气怎么样"], interims={0: "今天"})
    models = FakeModels(replies=["今天是晴天。"])
    trace = SessionTrace()

    def create_session(_session: VoiceSession) -> SessionExtension:
        annotate = IdentityFilter()

        async def append_note(_processor: FrameProcessor, frame: Frame) -> None:
            if isinstance(frame, LLMContextFrame):
                frame.context.add_message(
                    {"role": "developer", "content": "Use the saved location."}
                )

        annotate.add_event_handler("on_before_push_frame", append_note)
        return SessionExtension(before_llm=(annotate,))

    application = VoiceApplication(create_session=create_session) if with_context_note else None
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(
                config, FakeTransport(), http, "client:1", trace=trace, application=application
            ),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(2.0)],
            pipeline_params=PipelineParams(
                audio_in_sample_rate=AUDIO_IN_SAMPLE_RATE,
                audio_out_sample_rate=AUDIO_OUT_SAMPLE_RATE,
                enable_metrics=True,
                enable_usage_metrics=True,
            ),
            observers=[TraceObserver(trace)],
        )

    trace.subscribe(True)
    events = trace.drain()
    kinds = [(e.track, e.kind) for e in events if e.track in ("asr", "turn", "llm", "output")]
    assert kinds == [
        ("asr", "open"),
        ("turn", "user_started"),
        ("asr", "interim"),
        ("asr", "commit"),
        ("asr", "final"),
        ("turn", "eot"),
        ("turn", "user_stopped"),
        ("llm", "request"),
        ("output", "bot_started"),
        ("output", "bot_stopped"),
    ]
    [request] = [e for e in events if e.kind == "request"]
    assert request.attrs["purpose"] == "user"
    assert request.attrs["outcome"] == "completed"
    assert request.attrs["first_token_ms"] is not None
    assert request.end is not None and request.end > request.start
    # The fake service reports no usage, which stays unknown rather than 0.
    assert request.attrs["prompt_tokens"] is None
    assert trace.active_turn is None


async def test_tts_audio_reaches_client_at_browser_rate_whatever_the_server_rate():
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=["今天是晴天。"])
    transport = FakeTransport()
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        # The fake's 2 s of 24 kHz PCM now counts as 3 s of 16 kHz server audio.
        assert isinstance(config.tts, Qwen3TTSConfig)
        config.tts = Qwen3TTSConfig(base_url=config.tts.base_url, sample_rate=16000)
        await run_test(
            create_pipeline(config, transport, http, "client:1"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(4.5)],
            pipeline_params=PIPELINE_PARAMS,
        )

    audio = transport.output_transport.audio
    assert audio and all(frame.sample_rate == AUDIO_OUT_SAMPLE_RATE for frame in audio)
    played_secs = sum(len(frame.audio) for frame in audio) / 2 / AUDIO_OUT_SAMPLE_RATE
    # The output transport appends its end-of-speech silence to the 3 s sentence.
    expected_secs = 3.0 + TransportParams().audio_out_end_silence_secs
    assert abs(played_secs - expected_secs) < 0.1


async def test_user_turn_through_openai_compatible_llm_and_tts():
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=["今天是晴天。"])
    transport = FakeTransport()
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        base_url = config.a2a.agents["interax"].url
        config.llm = OpenAILLMConfig(base_url=f"{base_url}/v1", model="fake-chat")
        config.tts = OpenAITTSConfig(base_url=f"{base_url}/v1", model="fake-tts", voice="vivian")
        await run_test(
            create_pipeline(config, transport, http, "client:1"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(3.5)],
            pipeline_params=PIPELINE_PARAMS,
        )

    assert len(models.chat_requests) == 1
    request = models.chat_requests[0]
    assert request["model"] == "fake-chat" and "thinking" not in request
    assert [tool["function"]["name"] for tool in request["tools"]] == [
        "send_message",
        "get_task",
        "cancel_task",
        "create_job",
        "update_job",
        "get_job",
    ]
    assert request["messages"][-1] == {"role": "user", "content": "今天天气怎么样"}
    assert models.speech_inputs == ["今天是晴天。"]
    audio = transport.output_transport.audio
    assert audio and all(frame.sample_rate == AUDIO_OUT_SAMPLE_RATE for frame in audio)
    played_secs = sum(len(frame.audio) for frame in audio) / 2 / AUDIO_OUT_SAMPLE_RATE
    expected_secs = SENTENCE_SECS + TransportParams().audio_out_end_silence_secs
    assert abs(played_secs - expected_secs) < 0.1


async def test_session_plays_audio_at_browser_rate(monkeypatch: pytest.MonkeyPatch):
    captured: list[PipelineParams] = []

    class SessionBuilt(Exception):
        pass

    def capture_worker(session_pipeline: Any, *, params: PipelineParams, **kwargs: Any):
        captured.append(params)
        raise SessionBuilt

    monkeypatch.setattr(pipeline, "SendAheadWebsocketTransport", lambda **kwargs: FakeTransport())
    monkeypatch.setattr(pipeline, "PipelineWorker", capture_worker)
    config = VoiceConfig(
        llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV),
        turn=OLD_TURN,
        recording=RecordingConfig(enabled=False),
    )
    async with aiohttp.ClientSession() as http:
        with pytest.raises(SessionBuilt):
            await run_session(cast(WebSocket, SimpleNamespace(client=None)), config, http)

    assert AUDIO_OUT_SAMPLE_RATE == 24000
    assert [params.audio_out_sample_rate for params in captured] == [24000]


@pytest.mark.parametrize("search_enabled", [False, True])
def test_system_prompt_ends_with_the_universal_output_order(search_enabled: bool):
    from interax_voice.harness.prompt.backend import A2A_PROMPT, PROCESS_PROMPT
    from interax_voice.harness.prompt.output_order import OUTPUT_ORDER_PROMPT
    from interax_voice.harness.prompt.tools import JOBS_PROMPT, SEARCH_PROMPT
    from interax_voice.harness.prompt.ui import HTML_UI_PROMPT

    prompt = build_system_prompt(search_enabled=search_enabled)
    assert prompt.endswith(OUTPUT_ORDER_PROMPT.strip())
    for section in (A2A_PROMPT, HTML_UI_PROMPT, JOBS_PROMPT):
        assert prompt.count(section.strip()) == 1
    assert (SEARCH_PROMPT in prompt) == search_enabled
    assert PROCESS_PROMPT not in prompt
    assert "只输出口头承诺不能代替必要的工具调用" in prompt
    assert "尚未执行时不能声称已接纳、已取消或已完成" in prompt


def test_system_prompt_can_replace_the_default_character():
    default = build_system_prompt()
    assert default.startswith(CHARACTER_TASK_PROMPT.strip() + "\n\n")
    assert build_system_prompt(character_prompt=None) == default
    assert build_system_prompt(character_prompt="你是一位老师。") == default.replace(
        CHARACTER_TASK_PROMPT.strip(), "你是一位老师。", 1
    )


def calls_started(*names: str) -> FunctionCallsStartedFrame:
    return FunctionCallsStartedFrame(
        function_calls=[
            FunctionCallFromLLM(
                function_name=name, tool_call_id=f"call-{i}", arguments={}, context=None
            )
            for i, name in enumerate(names)
        ]
    )


def in_progress(*names: str) -> list[Frame]:
    """The in-progress frames the LLM's call tasks broadcast, a moment after the calls start."""
    return [
        FunctionCallInProgressFrame(function_name=name, tool_call_id=f"call-{i}", arguments={})
        for i, name in enumerate(names)
    ]


def filler_order(frames: Sequence[Frame]) -> list[str]:
    return [
        frame.text
        if isinstance(frame, TTSSpeakFrame)
        else "end"
        if isinstance(frame, LLMFullResponseEndFrame)
        else frame.tool_call_id
        for frame in frames
        if isinstance(frame, (TTSSpeakFrame, LLMFullResponseEndFrame, FunctionCallInProgressFrame))
    ]


async def test_tool_fillers_speak_once_per_response_before_its_end():
    fillers = ToolFillers({"send_message": ("一", "二"), "web_search": ("搜",)})
    responses = [
        ["send_message"],
        ["other", "web_search", "send_message"],
        ["send_message"],
        ["send_message"],
        ["other"],
        [],
    ]
    frames: list[Frame] = []
    for names in responses:
        # The calls' start is a system frame; responses are apart, as from a real LLM.
        frames += [calls_started(*names)] if names else []
        frames += [LLMFullResponseEndFrame(), *in_progress(*names), SleepFrame(sleep=0.05)]
    down, _ = await run_test(fillers, frames_to_send=frames)

    spoken = [step for step in filler_order(down) if not step.startswith("call-")]
    assert spoken == ["一", "end", "搜", "end", "二", "end", "一", "end", "end", "end"]


async def test_the_filler_follows_the_calls_in_progress_frames():
    down, _ = await run_test(
        ToolFillers({"web_search": ("搜",)}),
        frames_to_send=[
            calls_started("web_search", "other"),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.05),
            *in_progress("web_search", "other"),
        ],
    )

    assert filler_order(down) == ["call-0", "call-1", "搜", "end"]


async def test_an_interruption_drops_the_pending_filler():
    down, _ = await run_test(
        ToolFillers({"send_message": ("一",)}),
        frames_to_send=[
            calls_started("send_message"),
            LLMFullResponseEndFrame(),
            SleepFrame(sleep=0.05),
            InterruptionFrame(),
            SleepFrame(sleep=0.05),
            *in_progress("send_message"),
        ],
    )

    assert filler_order(down) == ["end", "call-0"]


async def test_delegation_notifies_client_and_announces_completion():
    asr = FakeASR(finals=["帮我做两页介绍太阳系的幻灯片"], interims={})
    models = FakeModels(
        replies=[
            ("send_message", {"agent": "interax", "message": "做两页介绍太阳系的幻灯片"}),
            "幻灯片做好了。",
        ],
        before_tool_reply="I will prepare the slides.",
    )
    interax = FakeInterax(delegate_s=0.5)
    transport = FakeTransport()
    async with (
        fake_upstreams(asr, models, interax) as config,
        aiohttp.ClientSession() as http,
    ):
        await run_test(
            create_pipeline(config, transport, http, "client:1"),
            # run_test cannot pass observer params; apply the worker's report level instead.
            frames_to_send=[
                RTVIConfigureObserverFrame(function_call_report_level=FUNCTION_CALL_REPORT_LEVEL),
                SleepFrame(sleep=CONNECT_WAIT),
                *utterance(),
                *silence(6.0),
            ],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    assert interax.calls == [
        (
            "SendMessage",
            {
                "agent": "interax",
                "message": "做两页介绍太阳系的幻灯片",
                "metadata": {"conversation_language": "en"},
            },
        ),
    ]
    server_messages = [
        message["data"]
        for message in transport.output_transport.messages
        if message.get("type") == "server-message"
    ]
    assert any(m["type"] == "a2a_task" and m["task"]["id"] == "t1" for m in server_messages)
    assert len(models.chat_requests) == 2
    assert models.speech_times[0] < interax.delegated_at
    tool_results = [m for m in models.chat_requests[1]["messages"] if m["role"] == "tool"]
    request_id = "t1"
    results = [json.loads(m["content"]) for m in tool_results]
    assert results == [
        {
            "status": "accepted",
            "agent": "interax",
            "context_id": "ctx1",
            "task_id": request_id,
            "task_state": "working",
        }
    ]
    # The browser's delegation card is built from the RTVI function call events.
    calls = {
        message["type"]: message["data"]
        for message in transport.output_transport.messages
        if message.get("type", "").startswith("llm-function-call-")
    }
    in_progress = calls["llm-function-call-in-progress"]
    assert in_progress["function_name"] == "send_message"
    assert in_progress["arguments"] == {"agent": "interax", "message": "做两页介绍太阳系的幻灯片"}
    assert calls["llm-function-call-stopped"]["result"] == {
        "status": "accepted",
        "agent": "interax",
        "context_id": "ctx1",
        "task_id": request_id,
        "task_state": "working",
    }
    context_text = json.dumps(models.chat_requests[1]["messages"], ensure_ascii=False)
    assert "A2A reference data" in context_text
    from interax_voice.harness.prompt.backend import PROCESS_PROMPT_EN

    # DeepSeek converts developer messages to user messages before sending.
    assert models.chat_requests[1]["messages"][-1]["content"] == PROCESS_PROMPT_EN
    assert "A2A pending data" in context_text and "completed" in context_text
    assert models.speech_inputs == ["I will prepare the slides.", "幻灯片做好了。"]


@pytest.mark.parametrize(
    ("language", "question", "answer"),
    [
        ("zh", "今天上海天气怎么样", "今天上海多云。"),
        ("en", "What is the weather in Shanghai? Answer in English.", "It is cloudy in Shanghai."),
    ],
)
async def test_search_answers_without_a_fixed_language_filler(
    language: Literal["en", "zh"], question: str, answer: str
):
    asr = FakeASR(finals=[question], interims={})
    models = FakeModels(replies=[("web_search", {"query": "上海 今天 天气"}), answer])
    search = FakeSearch([search_result(1)], delay_s=0.3)
    transport = FakeTransport()
    memory = FakeMemory({})
    async with (
        fake_upstreams(asr, models, search=search) as config,
        aiohttp.ClientSession() as http,
    ):
        await run_test(
            create_pipeline(
                config,
                transport,
                http,
                "client:1",
                cast(MemoryStore, memory),
                conversation_language=language,
            ),
            frames_to_send=[
                RTVIConfigureObserverFrame(function_call_report_level=FUNCTION_CALL_REPORT_LEVEL),
                SleepFrame(sleep=CONNECT_WAIT),
                *utterance(),
                *silence(6.0),
            ],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    [(body, _)] = search.requests
    assert body["query"] == "上海 今天 天气"
    assert body["ori_question"] == question
    # External Chinese search results must not insert a fixed Chinese spoken filler.
    assert models.speech_inputs == [answer]
    assert len(models.chat_requests) == 2
    system = models.chat_requests[0]["messages"][0]["content"]
    [tool] = [m for m in models.chat_requests[1]["messages"] if m["role"] == "tool"]
    if language == "en":
        assert "web_search once" in system
        assert re.search(r"[\u4e00-\u9fff]", system) is None
        assert "上海天气 1 — 中国天气网 (2026-11-02)" in tool["content"]
    else:
        assert "调用 web_search 搜索一次" in system
        assert "没有调用工具时，绝对不要说我搜一下" in system
        assert "上海天气 1 — 中国天气网（2026-11-02）" in tool["content"]
    assert "http" not in tool["content"]
    # The page gets the query and the outcome, never the results.
    messages = transport.output_transport.messages
    calls = {m["type"]: m["data"] for m in messages if m.get("type", "").startswith("llm-function")}
    assert calls["llm-function-call-in-progress"]["arguments"] == {"query": "上海 今天 天气"}
    assert "result" not in calls["llm-function-call-stopped"]
    statuses = [
        m["data"]
        for m in messages
        if m.get("type") == "server-message" and m["data"].get("type") == "web-search"
    ]
    assert statuses == [
        {"type": "web-search", "tool_call_id": "call-1", "outcome": "ok", "num_results": 1}
    ]
    assert "中国天气网" not in json.dumps(messages, ensure_ascii=False)
    assert memory.writes == [(question, answer, "client:1")]


@pytest.mark.parametrize("search_last", [False, True])
async def test_mixed_delegation_and_search_do_not_insert_a_language_specific_filler(
    search_last: bool,
):
    asr = FakeASR(finals=["做幻灯片，顺便查上海天气"], interims={})
    models = FakeModels(
        replies=[
            [
                ("send_message", {"agent": "interax", "message": "Make slides"}),
                ("web_search", {"query": "上海 今天 天气"}),
            ],
            "今天上海多云。",
        ],
        before_tool_reply="<start_job>I will prepare the slides.",
    )
    interax = FakeInterax(delegate_s=0.1 if search_last else 0.6)
    interax.completed = False
    search = FakeSearch([search_result(1)], delay_s=0.6 if search_last else 0.1)
    async with (
        fake_upstreams(asr, models, interax, search) as config,
        aiohttp.ClientSession() as http,
    ):
        await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(6.0)],
            pipeline_params=PIPELINE_PARAMS,
        )

    assert len(models.chat_requests) == 2
    results = [m for m in models.chat_requests[1]["messages"] if m["role"] == "tool"]
    assert len(results) == 2
    assert "accepted" in results[0]["content"]
    assert "上海天气" in results[1]["content"]
    assert models.speech_inputs == [
        "I will prepare the slides.",
        "今天上海多云。",
    ]


async def test_clarification_blocks_task_tools_until_next_user_turn(monkeypatch):
    asr = FakeASR(finals=["Make a chart", "For beginners"], interims={})
    models = FakeModels(
        replies=[
            [
                ("send_message", {"agent": "interax", "message": "Premature request"}),
                ("get_task", {"agent": "interax", "task_id": "prepared"}),
            ],
            ("send_message", {"agent": "interax", "message": "Prepare a chart for beginners"}),
        ],
        before_tool_reply=[
            "<needs_clarification>Who is it for?",
            "<send_requirement>I will prepare it.",
        ],
    )
    backend = FakeInterax()
    backend.completed = False

    async def run_operation(_method, _args, call, **_kwargs):
        await call()

    observe_operation = AsyncMock(side_effect=run_operation)
    monkeypatch.setattr(pipeline.VoiceIntent, "main_operation", observe_operation)

    async with fake_upstreams(asr, models, backend) as config, aiohttp.ClientSession() as http:
        config.intent = IntentConfig(enabled=True)
        intent_model = AsyncMock(return_value=Decision())
        intent_model.set_agents = Mock()
        intent_model.close = AsyncMock()
        monkeypatch.setattr(pipeline, "IntentModel", lambda config, **kwargs: intent_model)
        transport = FakeTransport()
        await run_test(
            create_pipeline(config, transport, http, "client:1"),
            frames_to_send=[
                RTVIConfigureObserverFrame(function_call_report_level=FUNCTION_CALL_REPORT_LEVEL),
                SleepFrame(sleep=CONNECT_WAIT),
                *utterance(),
                *silence(2.8),
                *utterance(),
                *silence(2.8),
            ],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    assert models.speech_inputs == ["Who is it for?", "I will prepare it."]
    assert backend.calls == [
        (
            "SendMessage",
            {
                "agent": "interax",
                "message": "Prepare a chart for beginners",
                "metadata": {"conversation_language": "en"},
            },
        ),
    ]
    observe_operation.assert_awaited_once()
    assert len(models.chat_requests) == 2
    assert models.chat_requests[1]["messages"][-1] == {
        "role": "user",
        "content": "For beginners",
    }
    tool_results = [
        json.loads(m["content"]) for m in models.chat_requests[1]["messages"] if m["role"] == "tool"
    ]
    assert [r["status"] for r in tool_results] == [
        "blocked_by_clarification",
        "blocked_by_clarification",
    ]


@pytest.mark.parametrize("job_finishes_first", [True, False])
async def test_clarification_survives_mixed_tool_continuation(
    monkeypatch: pytest.MonkeyPatch,
    job_finishes_first: bool,
) -> None:
    asr = FakeASR(finals=["Make a chart", "For beginners"], interims={})
    models = FakeModels(
        replies=[
            [
                ("send_message", {"agent": "interax", "message": "Too early"}),
                ("create_job", {"title": "Chart", "goal": "Record the chart request"}),
            ],
            [
                ("send_message", {"agent": "interax", "message": "Still too early"}),
                ("get_task", {"agent": "interax", "task_id": "prepared"}),
            ],
            ("send_message", {"agent": "interax", "message": "Prepare it for beginners"}),
        ],
        before_tool_reply=[
            "<needs_clarification>Who is it for?",
            "<create_pending_job>I recorded the request.",
            "<send_requirement>I will prepare it.",
        ],
    )
    backend = FakeInterax()
    backend.completed = False
    transport = FakeTransport()
    results: list[tuple[str, str]] = []
    first_result = asyncio.Event()

    async def observe_result(_llm: LLMService, frame: Frame) -> None:
        if isinstance(frame, FunctionCallResultFrame) and (
            frame.broadcast_sibling_id is None or frame.id < frame.broadcast_sibling_id
        ):
            result = cast(dict[str, str], frame.result)
            results.append((frame.function_name, result["status"]))
            first_result.set()

    reject = BackendTaskProcessor.reject_clarification_tool
    create = JobTools.handle

    async def reject_after_job(processor: BackendTaskProcessor, params: FunctionCallParams) -> bool:
        if not first_result.is_set():
            await asyncio.wait_for(first_result.wait(), 2)
            await asyncio.sleep(0.15)
        return await reject(processor, params)

    async def job_after_rejection(tools: JobTools, params: FunctionCallParams) -> None:
        await asyncio.wait_for(first_result.wait(), 2)
        await asyncio.sleep(0.15)
        await create(tools, params)

    if job_finishes_first:
        monkeypatch.setattr(BackendTaskProcessor, "reject_clarification_tool", reject_after_job)
    else:
        monkeypatch.setattr(JobTools, "handle", job_after_rejection)

    async with fake_upstreams(asr, models, backend) as config, aiohttp.ClientSession() as http:
        assembled = create_pipeline(config, transport, http, "client:1")
        llm = next(
            processor for processor in assembled.processors if isinstance(processor, LLMService)
        )
        llm.add_event_handler("on_before_push_frame", observe_result)
        await run_test(
            assembled,
            frames_to_send=[
                SleepFrame(sleep=CONNECT_WAIT),
                *utterance(),
                *silence(4.0),
                *utterance(),
                *silence(3.0),
            ],
            pipeline_params=PIPELINE_PARAMS,
        )

    expected_first = [
        ("create_job", "result"),
        ("send_message", "blocked_by_clarification"),
    ]
    if not job_finishes_first:
        expected_first.reverse()
    assert results == [
        *expected_first,
        ("send_message", "blocked_by_clarification"),
        ("get_task", "blocked_by_clarification"),
        ("send_message", "accepted"),
    ]
    assert backend.calls == [
        (
            "SendMessage",
            {
                "agent": "interax",
                "message": "Prepare it for beginners",
                "metadata": {"conversation_language": "en"},
            },
        ),
    ]
    assert len(models.chat_requests) == 3
    assert models.speech_inputs == [
        "Who is it for?",
        "I recorded the request.",
        "I will prepare it.",
    ]


@pytest.mark.parametrize("cancel_finishes_first", [True, False])
async def test_clarification_reports_cancellation_in_either_result_order(
    monkeypatch: pytest.MonkeyPatch,
    cancel_finishes_first: bool,
) -> None:
    cancel_args = {"agent": "interax", "task_id": "t1"}
    models = FakeModels(
        replies=[
            [
                ("cancel_task", cancel_args),
                ("send_message", {"agent": "interax", "message": "Too early"}),
            ],
            "<answer>The previous task was cancelled.",
        ],
        before_tool_reply="<needs_clarification>Who is it for?",
    )
    results: list[tuple[str, str]] = []
    first_result = asyncio.Event()

    class CancellingBackend(FakeInterax):
        async def rpc(self, request: web.Request) -> web.Response:
            data = await request.json()
            if data["method"] != "CancelTask":
                return await super().rpc(request)
            if not cancel_finishes_first:
                await asyncio.wait_for(first_result.wait(), 2)
                await asyncio.sleep(0.15)
            assert data["params"]["id"] == cancel_args["task_id"]
            self.calls.append(("CancelTask", cancel_args))
            return web.json_response(
                {
                    "jsonrpc": "2.0",
                    "id": data["id"],
                    "result": {
                        "id": cancel_args["task_id"],
                        "contextId": self.context_id,
                        "status": {"state": "TASK_STATE_CANCELED"},
                    },
                }
            )

    async def observe_result(_llm: LLMService, frame: Frame) -> None:
        if isinstance(frame, FunctionCallResultFrame) and (
            frame.broadcast_sibling_id is None or frame.id < frame.broadcast_sibling_id
        ):
            result = cast(dict[str, str], frame.result)
            results.append((frame.function_name, result["status"]))
            first_result.set()

    if cancel_finishes_first:
        reject = BackendTaskProcessor.reject_clarification_tool

        async def reject_after_cancel(
            processor: BackendTaskProcessor, params: FunctionCallParams
        ) -> bool:
            if params.function_name == "send_message":
                await asyncio.wait_for(first_result.wait(), 2)
                await asyncio.sleep(0.15)
            return await reject(processor, params)

        monkeypatch.setattr(BackendTaskProcessor, "reject_clarification_tool", reject_after_cancel)

    backend = CancellingBackend()
    async with (
        fake_upstreams(FakeASR(["Cancel it and make a chart"], {}), models, backend) as config,
        aiohttp.ClientSession() as http,
    ):
        assembled = create_pipeline(config, FakeTransport(), http, "client:1")
        llm = next(
            processor for processor in assembled.processors if isinstance(processor, LLMService)
        )
        llm.add_event_handler("on_before_push_frame", observe_result)
        await run_test(
            assembled,
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(3.0)],
            pipeline_params=PIPELINE_PARAMS,
        )

    expected = [("cancel_task", "result"), ("send_message", "blocked_by_clarification")]
    assert results == (expected if cancel_finishes_first else expected[::-1])
    assert backend.calls == [("CancelTask", cancel_args)]
    assert len(models.chat_requests) == 2
    assert models.speech_inputs == ["Who is it for?", "The previous task was cancelled."]


@pytest.mark.parametrize(
    ("first", "last", "should_delegate"),
    [("answer", "needs_clarification", False), ("needs_clarification", "answer", True)],
)
async def test_delegation_uses_the_same_leading_tag_as_the_ui(
    first: str,
    last: str,
    should_delegate: bool,
) -> None:
    asr = FakeASR(finals=["Prepare a chart for beginners"], interims={})
    models = FakeModels(
        replies=[("send_message", {"agent": "interax", "message": "Prepare the chart"})],
        before_tool_reply=[f" <{first}> <{last}>Let me check."],
    )
    backend = FakeInterax()
    backend.completed = False
    transport = FakeTransport()
    async with fake_upstreams(asr, models, backend) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, transport, http, "client:1"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(3.0)],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    assert [
        m["data"]["tag"]
        for m in transport.output_transport.messages
        if m.get("type") == "server-message" and m["data"].get("type") == "action_tag"
    ] == [
        f"<{last}>",
    ]
    assert bool(backend.calls) is should_delegate
    assert models.speech_inputs == ["Let me check."]


async def test_clarification_stays_silent_with_an_explicitly_silent_sibling() -> None:
    tool = FunctionSchema(
        name="silent_ack",
        description="Record an acknowledgment.",
        properties={},
        required=[],
    )
    marked = asyncio.Event()

    def create_session(session: VoiceSession) -> SessionExtension:
        async def acknowledge(params: FunctionCallParams) -> None:
            marked.set()
            await params.result_callback(
                {"status": "ok"},
                properties=FunctionCallResultProperties(run_llm=False),
            )

        session.llm.register_function(tool.name, acknowledge)
        return SessionExtension()

    asr = FakeASR(finals=["Make a chart"], interims={})
    models = FakeModels(
        replies=[
            [(tool.name, {}), ("send_message", {"agent": "interax", "message": "Too early"})],
            "An unsolicited follow-up.",
        ],
        before_tool_reply="<needs_clarification>Who is it for?",
    )
    backend = FakeInterax()
    backend.completed = False
    application = VoiceApplication(create_session=create_session, tools=[tool])
    async with fake_upstreams(asr, models, backend) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1", application=application),
            frames_to_send=[SleepFrame(CONNECT_WAIT), *utterance(), *silence(4.0)],
            pipeline_params=PIPELINE_PARAMS,
        )

    assert marked.is_set()
    assert not backend.calls
    assert len(models.chat_requests) == 1


@pytest.mark.parametrize("fail_first", [False, True])
async def test_task_only_group_is_silent_unless_a_sibling_failed(fail_first: bool):
    asr = FakeASR(finals=["Make slides and a chart"], interims={})
    models = FakeModels(
        replies=[
            [
                (
                    "send_message",
                    {"agent": "interax", "message": "" if fail_first else "Prepare slides"},
                ),
                ("send_message", {"agent": "interax", "message": "Prepare a chart"}),
            ],
            "The first request was empty.",
        ],
        before_tool_reply="<start_job>I will prepare the content.",
    )
    backend = FakeInterax()
    backend.completed = False
    async with fake_upstreams(asr, models, backend) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(5.0)],
            pipeline_params=PIPELINE_PARAMS,
        )

    assert len(models.chat_requests) == (2 if fail_first else 1)
    assert models.speech_inputs == ["I will prepare the content."] + (
        ["The first request was empty."] if fail_first else []
    )


async def test_a_barge_in_during_a_search_cancels_it():
    asr = FakeASR(finals=["今天上海天气怎么样", "算了不用查了"], interims={1: "算了不用查了"})
    models = FakeModels(replies=[("web_search", {"query": "上海 今天 天气"}), "好的。"])
    search = FakeSearch([search_result(1)], delay_s=3.0)
    async with (
        fake_upstreams(asr, models, search=search) as config,
        aiohttp.ClientSession() as http,
    ):
        await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1"),
            # The barge-in lands in the filler, while the search is still running.
            frames_to_send=[
                SleepFrame(sleep=CONNECT_WAIT),
                *utterance(),
                *silence(1.0),
                *utterance(),
                *silence(4.0),
            ],
            pipeline_params=PIPELINE_PARAMS,
        )

    # No rerun for the cancelled search: the second request answers the barge-in.
    assert len(models.chat_requests) == 2
    last = models.chat_requests[1]["messages"]
    [tool] = [m for m in last if m["role"] == "tool"]
    assert tool["content"] == "CANCELLED"
    assert last[-1] == {"role": "user", "content": "算了不用查了"}
    assert models.speech_inputs[-1] == "好的。"


async def test_without_a_search_key_the_llm_has_no_search_tool(monkeypatch: pytest.MonkeyPatch):
    asr = FakeASR(finals=["今天上海天气怎么样"], interims={})
    models = FakeModels(replies=["我没法联网查询。"])
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
            config.llm = OpenAILLMConfig(base_url=config.llm.base_url, model="fake-chat")
            await run_test(
                create_pipeline(config, FakeTransport(), http, "client:1"),
                frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(2.0)],
                pipeline_params=PIPELINE_PARAMS,
            )
    finally:
        logger.remove(sink)

    request = models.chat_requests[0]
    assert [tool["function"]["name"] for tool in request["tools"]] == [
        "send_message",
        "get_task",
        "cancel_task",
        "create_job",
        "update_job",
        "get_job",
    ]
    assert "web_search" not in request["messages"][0]["content"]
    assert request["messages"][0]["content"].startswith(build_system_prompt(language="en"))
    assert any("Web search off for session client:1: no API key" in line for line in lines)
    assert not any("test-key" in line for line in lines)


async def test_resumed_conversation_seeds_context_and_edits_its_session(tmp_path: Path):
    asr = FakeASR(finals=["把第二页标题改短"], interims={})
    models = FakeModels(
        replies=[
            (
                "send_message",
                {"agent": "interax", "message": "第二页标题改短", "context_id": "ctx0"},
            ),
            "改好了。",
        ],
        before_tool_reply="I will shorten the title.",
    )
    interax = FakeInterax()
    transport = FakeTransport()
    store = ConversationStore(tmp_path)
    conversation = new_conversation()
    job = await JobStore().create(title="太阳系讲解", goal="持续维护两页", remind_in_seconds=600)
    conversation.jobs = [job]
    conversation.interax_session_id = "s0"  # Historical native identity is not reused.
    conversation.turns = [
        Turn(role="user", text="帮我做两页幻灯片"),
        Turn(
            role="delegation",
            text="做两页幻灯片",
            a2a_arguments={"agent": "interax", "message": "做两页幻灯片"},
            a2a_result={
                "status": "accepted",
                "agent": "interax",
                "context_id": "ctx0",
                "task_id": "t0",
            },
        ),
        Turn(role="assistant", text="好的，已经开始做了。"),
    ]
    recorder = ConversationRecorder(store, conversation)
    async with (
        fake_upstreams(asr, models, interax) as config,
        aiohttp.ClientSession() as http,
    ):
        await run_test(
            create_pipeline(config, transport, http, "client:1", recorder=recorder),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(6.0)],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    assert interax.calls == [
        (
            "SendMessage",
            {
                "agent": "interax",
                "message": "第二页标题改短",
                "context_id": "ctx0",
                "metadata": {"conversation_language": "en"},
            },
        )
    ]
    messages = models.chat_requests[0]["messages"]
    assert any("太阳系讲解" in (m.get("content") or "") for m in messages)
    result = next(m for m in messages if m["role"] == "tool")
    assert json.loads(result["content"])["context_id"] == "ctx0"
    assert messages[-1] == {"role": "user", "content": "把第二页标题改短"}
    saved = store.load(conversation.id)
    assert saved is not None
    assert saved.interax_session_id == "s0"
    assert saved.jobs == [job]
    submission = next(t for t in saved.turns[3:] if t.role == "delegation")
    assert submission.a2a_arguments == {
        "agent": "interax",
        "message": "第二页标题改短",
        "context_id": "ctx0",
    }
    assert submission.a2a_result is not None
    assert submission.a2a_result["context_id"] == "ctx0"
    assert submission.a2a_result["task_id"] == "t1"


async def test_job_tool_saves_local_intention_without_backend_submission(tmp_path: Path):
    asr = FakeASR(finals=["记下做太阳系讲解，十分钟后问我"], interims={})
    models = FakeModels(
        replies=[
            (
                "create_job",
                {"title": "太阳系讲解", "goal": "等用户确认制作", "remind_in_seconds": 600},
            ),
            "记好了，十分钟后问你。",
        ]
    )
    interax = FakeInterax()
    store = ConversationStore(tmp_path)
    recorder = ConversationRecorder(store, new_conversation())
    async with fake_upstreams(asr, models, interax) as config, aiohttp.ClientSession() as http:
        frames, _ = await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1", recorder=recorder),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(4.0)],
            pipeline_params=PIPELINE_PARAMS,
        )
    updates = [
        f.data
        for f in frames
        if isinstance(f, RTVIServerMessageFrame) and f.data.get("type") == "job_updated"
    ]
    assert len(updates) == 1
    assert updates[0]["job"]["title"] == "太阳系讲解"
    assert "references" not in updates[0]["job"]
    assert not interax.calls
    saved = store.load(recorder.conversation.id)
    assert saved is not None and len(saved.jobs) == 1
    assert saved.jobs[0].goal == "等用户确认制作"
    assert saved.jobs[0].status == "pending" and saved.jobs[0].remind_at is not None
    assert any("十分钟后问你" in text for text in models.speech_inputs)


async def test_resumed_due_reminder_runs_once_and_saves_handling(tmp_path: Path):
    asr = FakeASR(finals=[], interims={})
    models = FakeModels(replies=["之前记下的太阳系讲解，现在要开始吗？"])
    store = ConversationStore(tmp_path)
    conversation = new_conversation()
    conversation.jobs = [
        await JobStore().create(
            title="太阳系讲解",
            goal="等用户确认制作",
            remind_in_seconds=0,
        )
    ]
    recorder = ConversationRecorder(store, conversation)
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        frames, _ = await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1", recorder=recorder),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *silence(6.0)],
            pipeline_params=PIPELINE_PARAMS,
        )
    assert len(models.chat_requests) == 1
    assert any(
        "job_reminder" in (m.get("content") or "") for m in models.chat_requests[0]["messages"]
    )
    saved = store.load(conversation.id)
    assert saved is not None
    updates = [
        f.data
        for f in frames
        if isinstance(f, RTVIServerMessageFrame) and f.data.get("type") == "job_updated"
    ]
    assert len(updates) == 1 and updates[0]["job"]["remind_at"] is None
    assert saved.jobs[0].remind_at is None
    assert saved.jobs[0].status == "pending"


async def test_new_conversation_is_saved_from_its_first_turn(tmp_path: Path):
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=["今天是晴天。"])
    store = ConversationStore(tmp_path)
    recorder = ConversationRecorder(store, new_conversation())
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1", recorder=recorder),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(2.0)],
            pipeline_params=PIPELINE_PARAMS,
        )

    system, capabilities, user = models.chat_requests[0]["messages"]
    assert user == {"role": "user", "content": "今天天气怎么样"}
    [saved] = store.list_all()
    assert saved.title == "今天天气怎么样"
    assert saved.interax_session_id is None
    assert saved.turns == [
        Turn(role="user", text="今天天气怎么样"),
        Turn(role="assistant", text="今天是晴天。"),
    ]


async def test_tts_failure_reaches_client_as_error():
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=["今天是晴天。"])
    transport = FakeTransport()
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        assert isinstance(config.tts, Qwen3TTSConfig)
        config.tts.base_url = "http://127.0.0.1:1"  # nothing listens; the connection is refused
        await run_test(
            create_pipeline(config, transport, http, "client:1"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(1.0)],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    errors = [
        message["data"]["error"]
        for message in transport.output_transport.messages
        if message.get("type") == "error"
    ]
    assert any("Qwen TTS request failed: ClientConnectorError" in error for error in errors)


async def test_worker_traces_into_the_session_trace():
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    async with aiohttp.ClientSession() as http:
        worker = create_worker(config, FakeTransport(), http, "client:1", trace=SessionTrace())

    assert any(isinstance(o, TraceObserver) for o in worker._observer._observers)


async def test_worker_reports_delegations_fully_and_searches_without_results():
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    async with aiohttp.ClientSession() as http:
        worker = create_worker(config, FakeTransport(), http, "client:1")

    rtvi = next(
        observer for observer in worker._observer._observers if isinstance(observer, RTVIObserver)
    )
    levels = rtvi._params.function_call_report_level
    assert levels == {
        "*": "none",
        "send_message": "full",
        "get_task": "full",
        "cancel_task": "full",
        "web_search": "arguments",
    }


async def test_worker_observes_turn_latency():
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    async with aiohttp.ClientSession() as http:
        worker = create_worker(config, FakeTransport(), http, "client:1")

    observer = next(
        observer
        for observer in worker._observer._observers
        if isinstance(observer, UserBotLatencyObserver)
    )
    breakdown = LatencyBreakdown(
        contributions=[
            LatencyContribution(
                key="llm",
                label="LLM inference",
                owner="llm",
                owner_kind=LatencyOwnerKind.SERVICE,
                start_time=0.0,
                duration_secs=0.3,
            )
        ],
        total_secs=0.3,
    )
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        await observer._call_event_handler("on_latency_breakdown", breakdown)
        # The observer runs its handlers in tasks.
        await asyncio.sleep(0.05)
    finally:
        logger.remove(sink)
    assert any("Turn latency in session client:1" in line for line in lines)


async def test_latency_breakdown_is_logged_as_one_line():
    stages = [
        ("endpointing wait", "config: VAD stop_secs", LatencyOwnerKind.SETTING, 0.2),
        ("transcription", "QwenRealtimeSTTService#0", LatencyOwnerKind.SERVICE, 0.125),
        ("turn detection", "config: user turn strategies", LatencyOwnerKind.SETTING, 0.7),
        ("LLM inference", "DeepSeekLLMService#0", LatencyOwnerKind.SERVICE, 0.336),
        ("speech synthesis", "QwenTTSService#0", LatencyOwnerKind.SERVICE, 0.359),
    ]
    breakdown = LatencyBreakdown(
        contributions=[
            LatencyContribution(
                key=label.replace(" ", "_"),
                label=label,
                owner=owner,
                owner_kind=kind,
                start_time=0.0,
                duration_secs=secs,
            )
            for label, owner, kind, secs in stages
        ],
        total_secs=1.72,
    )
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        await log_latency_breakdown(UserBotLatencyObserver(), breakdown, session="client:1")
        await log_latency_breakdown(
            UserBotLatencyObserver(), LatencyBreakdown(), session="client:1"
        )
    finally:
        logger.remove(sink)

    assert len(lines) == 1
    for fragment in [
        "session client:1",
        "endpointing wait 200ms",
        "transcription 125ms",
        "turn detection 700ms",
        "LLM inference 336ms",
        "speech synthesis 359ms",
        "total 1720ms",
    ]:
        assert fragment in lines[0]


async def test_pipeline_ends_turns_with_the_configured_stop_strategy(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(pipeline, "LocalSmartTurnAnalyzerV3", LocalSmartTurnAnalyzerV3)
    config = VoiceConfig(
        llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV),
        turn=OLD_TURN.model_copy(update={"incomplete_timeout_s": 1.5, "speculative_reply": False}),
    )
    async with aiohttp.ClientSession() as http:
        processors = create_pipeline(config, FakeTransport(), http, "client:1").processors

    aggregator = next(p for p in processors if isinstance(p, LLMUserAggregator))
    (stop,) = aggregator._user_turn_controller.user_turn_strategies.stop or []
    assert isinstance(stop, ChineseTurnStopStrategy)
    assert isinstance(stop._turn_analyzer, LocalSmartTurnAnalyzerV3)
    assert stop._turn_analyzer.params.stop_secs == 1.5
    assert stop._speculative_reply is False


async def test_speculative_reply_is_spoken_once_the_turn_ends(monkeypatch: pytest.MonkeyPatch):
    script_smart_turn(monkeypatch, complete=False)
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=["今天是晴天。"])
    transport = FakeTransport()
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    try:
        async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
            await run_test(
                create_pipeline(config, transport, http, "client:1"),
                frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(3.0)],
                pipeline_params=PIPELINE_PARAMS,
            )
    finally:
        logger.remove(sink)

    # The speculative inference is the only one: the turn end confirmed it.
    assert any("keeping the speculative reply" in line for line in lines)
    assert len(models.chat_requests) == 1
    assert models.chat_requests[0]["messages"][-1] == {"role": "user", "content": "今天天气怎么样"}
    assert models.speech_inputs == ["今天是晴天。"]
    assert sum(len(frame.audio) for frame in transport.output_transport.audio) > 0


async def test_speculative_tool_call_delegates_once(monkeypatch: pytest.MonkeyPatch):
    script_smart_turn(monkeypatch, complete=False)
    asr = FakeASR(finals=["帮我做两页介绍太阳系的幻灯片"], interims={})
    delegate = ("send_message", {"agent": "interax", "message": "做两页介绍太阳系的幻灯片"})
    models = FakeModels(
        replies=[delegate, delegate, "幻灯片做好了。"],
        before_tool_reply=[
            "<needs_clarification>Who is it for?",
            "<answer>I will prepare the slides.",
        ],
    )
    interax = FakeInterax()
    transport = FakeTransport()
    async with (
        fake_upstreams(asr, models, interax) as config,
        aiohttp.ClientSession() as http,
    ):
        await run_test(
            create_pipeline(config, transport, http, "client:1"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(7.0)],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )

    # The speculative inference asked for the tool and was withdrawn before its spoken reply; the
    # real one ran it and spoke one.
    assert [path for path, _ in interax.calls] == ["SendMessage"]
    assert len(models.chat_requests) == 3
    assert models.speech_inputs == ["I will prepare the slides.", "幻灯片做好了。"]


TRIP = "我上次说想去哪儿旅游来着"
TRIP_RECALL = Recall(
    route="deep",
    context="factual memory CONTEXT you know about the user:\n- 用户想去云南旅游",
    left=[{"id": "m1", "text": "用户想去云南旅游", "date": "2026-10-01", "score": 0.91}],
    right=[{"content": "喜欢安静的地方（喜好与厌恶）", "slot": "喜好与厌恶"}],
    elapsed_ms=12.0,
)


class FakeMemory:
    """MemoryStore stand-in: scripted recalls, recorded writes, an audio layer loaded on demand.

    ``loaded`` is set to let a requested audio layer finish loading as ``layer``.
    """

    def __init__(self, recalls: dict[str, Recall], layer: Any = "audio layer"):
        self.recalls = recalls
        self.writes: list[tuple[str, str, str]] = []
        self.audio: Any = None
        self.audio_error = ""
        self.layer = layer
        self.num_audio_loads = 0
        self.loaded = asyncio.Event()

    async def ensure_audio(self) -> Any:
        self.num_audio_loads += 1
        await self.loaded.wait()
        if self.layer is None:
            self.audio_error = "ModuleNotFoundError: No module named 'sherpa_onnx'"
        self.audio = self.layer
        return self.layer

    async def recall(
        self, text: str, audio: bytes = b"", *, emotion: bool = False, voiceprint: bool = False
    ) -> Recall | None:
        return self.recalls.get(text, Recall("shallow", "", [], [], 1.0))

    def write(
        self,
        user_text: str,
        agent_reply: str,
        session: str,
        trace: SessionTrace | None = None,
        turn: int | None = None,
        audio: bytes = b"",
        *,
        emotion: bool = False,
        voiceprint: bool = False,
    ) -> None:
        self.writes.append((user_text, agent_reply, session))

    def flush(self) -> None:
        pass


def test_memory_recall_sits_between_user_aggregator_and_llm():
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    http = cast(aiohttp.ClientSession, None)
    without = create_pipeline(config, FakeTransport(), http, "client:1").processors
    memory = cast(MemoryStore, FakeMemory({}))
    with_memory = create_pipeline(config, FakeTransport(), http, "client:1", memory).processors

    assert not any(isinstance(p, MemoryRecallProcessor) for p in without)
    assert [type(p) for p in with_memory if not isinstance(p, MemoryRecallProcessor)] == [
        type(p) for p in without
    ]
    index = next(i for i, p in enumerate(with_memory) if isinstance(p, MemoryRecallProcessor))
    assert isinstance(with_memory[index - 1], LLMUserAggregator)
    assert isinstance(with_memory[index + 1], LLMService)
    plain = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    quiet = create_pipeline(plain, FakeTransport(), http, "client:1", memory).processors
    at = next(i for i, p in enumerate(quiet) if isinstance(p, MemoryRecallProcessor))
    assert isinstance(quiet[at - 1], LLMUserAggregator) and isinstance(quiet[at + 1], LLMService)


@pytest.mark.parametrize(
    ("emotion", "voiceprint"), [(False, False), (True, False), (False, True), (True, True)]
)
def test_the_audio_layer_settings_reach_the_memory_processor(emotion: bool, voiceprint: bool):
    config = VoiceConfig(
        llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV),
        memory=MemoryConfig(emotion=emotion, voiceprint=voiceprint),
    )
    http = cast(aiohttp.ClientSession, None)
    memory = cast(MemoryStore, FakeMemory({}))
    processors = create_pipeline(config, FakeTransport(), http, "client:1", memory).processors
    [processor] = [p for p in processors if isinstance(p, MemoryRecallProcessor)]

    assert (processor.turn_audio is not None) == (emotion or voiceprint)
    assert (processor.emotion, processor.voiceprint) == (emotion, voiceprint)


@pytest.mark.parametrize(("text", "sends_hits"), [(TRIP, True), ("讲个笑话", False)])
async def test_recalled_memory_reaches_llm_and_browser(text: str, sends_hits: bool):
    asr = FakeASR(finals=[text], interims={})
    models = FakeModels(replies=["你说过想去云南。"])
    transport = FakeTransport()
    memory = FakeMemory({TRIP: TRIP_RECALL})
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
            await run_test(
                create_pipeline(config, transport, http, "client:1", cast(MemoryStore, memory)),
                frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(3.0)],
                pipeline_params=PIPELINE_PARAMS,
                enable_rtvi=True,
            )
    finally:
        logger.remove(sink)

    events = [
        message["data"]["type"] if message.get("type") == "server-message" else message["type"]
        for message in transport.output_transport.messages
    ]
    hits = [
        message["data"]
        for message in transport.output_transport.messages
        if message.get("type") == "server-message" and message["data"]["type"] == "memory_hits"
    ]
    user = models.chat_requests[0]["messages"][-1]
    if sends_hits:
        assert user == {"role": "user", "content": f"{TRIP_RECALL.context}\n\n{TRIP}"}
        assert hits == [
            {
                "type": "memory_hits",
                "route": "deep",
                "left": TRIP_RECALL.left,
                "right": TRIP_RECALL.right,
            }
        ]
        assert events.index("bot-started-speaking") < events.index("memory_hits")
        assert any(
            "Memory recall in session client:1: route deep, 1 facts, 1 profile notes, 12ms" in line
            for line in lines
        )
    else:
        assert user == {"role": "user", "content": text}
        assert hits == []
    assert memory.writes == [(text, "你说过想去云南。", "client:1")]


def turn_strategies(config: VoiceConfig, schemes: TurnSchemes | None = None) -> Any:
    processors = create_pipeline(
        config, FakeTransport(), cast(Any, None), "client:1", schemes=schemes
    )
    aggregator = next(p for p in processors.processors if isinstance(p, LLMUserAggregator))
    return aggregator._user_turn_controller.user_turn_strategies


async def test_a_delegation_turn_remembers_the_models_spoken_intention():
    asr = FakeASR(finals=["帮我做两页介绍太阳系的幻灯片，我下周要讲"], interims={})
    models = FakeModels(
        replies=[
            ("send_message", {"agent": "interax", "message": "做两页介绍太阳系的幻灯片"}),
            "做好了。",
        ],
        before_tool_reply="<start_job>I will prepare the slides.",
    )
    memory = FakeMemory({})
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1", cast(MemoryStore, memory)),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(6.0)],
            pipeline_params=PIPELINE_PARAMS,
        )

    assert memory.writes == [
        ("帮我做两页介绍太阳系的幻灯片，我下周要讲", "I will prepare the slides.", "client:1")
    ]


async def test_voxturn_schemes_build_the_voxturn_strategies():
    turn = TurnConfig(eot="voxturn", barge_in="voxturn", voxturn_incomplete_timeout_s=1.8)
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV), turn=turn)

    strategies = turn_strategies(config)

    (start,) = strategies.start
    (stop,) = strategies.stop
    assert isinstance(start, VoxTurnUserTurnStartStrategy)
    assert isinstance(stop, VoxTurnStopStrategy)
    assert isinstance(stop._turn_analyzer, VoxTurnAnalyzer)
    assert stop._turn_analyzer.params.stop_secs == 1.8
    assert stop._recheck == stop._turn_analyzer.recheck and stop._recheck_s == 0.1


async def test_old_schemes_when_configured_and_on_fallback():
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    fallback = TurnSchemes("smartturn", "lexicon", eot_fallback=True, barge_in_fallback=True)

    for strategies in (
        turn_strategies(VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV), turn=OLD_TURN)),
        turn_strategies(config, fallback),
    ):
        (start,) = strategies.start
        (stop,) = strategies.stop
        assert type(start) is ChineseCharsUserTurnStartStrategy
        # An autouse fixture swaps SmartTurn for a scripted stand-in; it is never VoxTurn.
        assert not isinstance(stop._turn_analyzer, VoxTurnAnalyzer)
        assert type(stop) is ChineseTurnStopStrategy


@pytest.mark.parametrize("healthy", [True, False])
async def test_resolve_turn_schemes_checks_the_voxturn_service(
    monkeypatch: pytest.MonkeyPatch, healthy: bool
):
    def health(self: VoxTurnClient, timeout_s: float = 1.0) -> dict[str, Any]:
        if not healthy:
            raise VoxTurnError("refused")
        return {"ok": True}

    monkeypatch.setattr(VoxTurnClient, "health", health)

    schemes = await resolve_turn_schemes(TurnConfig(eot="voxturn", barge_in="lexicon"))

    if healthy:
        assert schemes == TurnSchemes("voxturn", "lexicon")
        assert schemes.describe() == "end of turn voxturn, barge-in lexicon"
    else:
        assert schemes == TurnSchemes("smartturn", "lexicon", eot_fallback=True)
        assert schemes.describe() == "end of turn smartturn (voxturn unavailable), barge-in lexicon"
        assert schemes.message(TurnConfig())["eot"] == {
            "scheme": "smartturn",
            "requested": "voxturn",
            "fallback": True,
        }
        assert schemes.message(TurnConfig())["barge_in"]["fallback"] is False


async def test_old_schemes_skip_the_health_check(monkeypatch: pytest.MonkeyPatch):
    def health(self: VoxTurnClient, timeout_s: float = 1.0) -> dict[str, Any]:
        raise AssertionError("not needed")

    monkeypatch.setattr(VoxTurnClient, "health", health)
    assert await resolve_turn_schemes(OLD_TURN) == TurnSchemes("smartturn", "lexicon")


@pytest.mark.parametrize("healthy", [True, False])
async def test_default_schemes_are_voxturn_with_the_old_ones_as_fallback(
    monkeypatch: pytest.MonkeyPatch, healthy: bool
):
    def health(self: VoxTurnClient, timeout_s: float = 1.0) -> dict[str, Any]:
        if not healthy:
            raise VoxTurnError("refused")
        return {"ok": True}

    monkeypatch.setattr(VoxTurnClient, "health", health)

    schemes = await resolve_turn_schemes(TurnConfig())

    if healthy:
        assert schemes == TurnSchemes("voxturn", "voxturn")
    else:
        assert schemes == TurnSchemes("smartturn", "lexicon", True, True)
        message = schemes.message(TurnConfig())
        assert message["eot"] == {"scheme": "smartturn", "requested": "voxturn", "fallback": True}
        assert message["barge_in"] == {
            "scheme": "lexicon",
            "requested": "voxturn",
            "fallback": True,
        }


async def ready_client_messages(
    monkeypatch: pytest.MonkeyPatch, worker: Any, before_ready: Any = None
) -> list[dict[str, Any]]:
    """The server messages the worker sends once its client is ready.

    ``before_ready`` runs between building the worker and the client becoming ready.
    """
    queued: list[Any] = []

    async def queue_frame(frame: Any, direction: Any = None) -> None:
        queued.append(frame)

    monkeypatch.setattr(worker, "queue_frame", queue_frame)
    if before_ready is not None:
        await before_ready()
    # The worker's own handler (set_bot_ready) needs a running pipeline; run only ours.
    ours = worker.rtvi._event_handlers["on_client_ready"].handlers[-1]
    await ours(worker.rtvi)
    return [frame.data for frame in queued]


async def test_worker_tells_the_ready_client_its_turn_schemes(monkeypatch: pytest.MonkeyPatch):
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    schemes = TurnSchemes("voxturn", "lexicon")
    async with aiohttp.ClientSession() as http:
        worker = create_worker(config, FakeTransport(), http, "client:1", schemes=schemes)

    [data] = await ready_client_messages(monkeypatch, worker)
    off = {"requested": "off", "effective": "off", "state": "off", "error": ""}
    # Asked for by the default config, but no recording was started.
    record = {"requested": "on", "effective": "off", "error": ""}
    assert data == {**schemes.message(config.turn), "memory_audio": off, "record": record}
    assert data["settings"]["vad_stop_secs"] == 0.2
    assert "eot" not in data["settings"]
    assert data["type"] == "turn-schemes"


def memory_audio_config(choice: MemoryAudio) -> VoiceConfig:
    emotion, voiceprint = MEMORY_AUDIO[choice]
    return VoiceConfig(
        llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV),
        turn=OLD_TURN,
        memory=MemoryConfig(emotion=emotion, voiceprint=voiceprint),
    )


async def test_the_default_memory_audio_never_loads_the_audio_layer(
    monkeypatch: pytest.MonkeyPatch,
):
    memory = FakeMemory({})
    async with aiohttp.ClientSession() as http:
        worker = create_worker(
            memory_audio_config("off"), FakeTransport(), http, "client:1", cast(Any, memory)
        )
    [data] = await ready_client_messages(monkeypatch, worker)

    assert memory.num_audio_loads == 0
    assert data["memory_audio"]["state"] == "off"


@pytest.mark.parametrize("choice", ["emotion", "voiceprint", "both"])
async def test_a_chosen_audio_layer_loads_and_the_page_is_told_twice(
    monkeypatch: pytest.MonkeyPatch, choice: MemoryAudio
):
    memory = FakeMemory({})
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="INFO")
    try:
        async with aiohttp.ClientSession() as http:
            worker = create_worker(
                memory_audio_config(choice), FakeTransport(), http, "client:1", cast(Any, memory)
            )

        async def release_later() -> None:
            # The client becomes ready while the layer is still loading.
            asyncio.get_running_loop().call_later(0.05, memory.loaded.set)

        first, second = await ready_client_messages(monkeypatch, worker, release_later)
    finally:
        logger.remove(sink)

    assert memory.num_audio_loads == 1
    loading = {"requested": choice, "effective": "off", "state": "loading", "error": ""}
    assert first["memory_audio"] == loading
    assert second["memory_audio"] == {**loading, "effective": choice, "state": "on"}
    assert first["eot"] == second["eot"]
    assert f"Memory audio for session client:1: {choice}" in lines


async def test_a_failed_audio_layer_tells_the_page_why(monkeypatch: pytest.MonkeyPatch):
    memory = FakeMemory({}, layer=None)
    memory.loaded.set()
    async with aiohttp.ClientSession() as http:
        worker = create_worker(
            memory_audio_config("both"), FakeTransport(), http, "client:1", cast(Any, memory)
        )
    # Loaded (and failed) before the client is ready: one message, already final.
    [data] = await ready_client_messages(monkeypatch, worker, lambda: asyncio.sleep(0.01))

    assert data["memory_audio"] == {
        "requested": "both",
        "effective": "off",
        "state": "unavailable",
        "error": AUDIO_LAYER_FAILED,
    }
    # A later session is told at once, without loading again.
    async with aiohttp.ClientSession() as http:
        later = create_worker(
            memory_audio_config("emotion"), FakeTransport(), http, "client:2", cast(Any, memory)
        )
    [data] = await ready_client_messages(monkeypatch, later)
    assert data["memory_audio"]["state"] == "unavailable" and memory.num_audio_loads == 1


async def test_memory_audio_without_memory_is_unavailable(monkeypatch: pytest.MonkeyPatch):
    async with aiohttp.ClientSession() as http:
        worker = create_worker(memory_audio_config("voiceprint"), FakeTransport(), http, "c:1")
    [data] = await ready_client_messages(monkeypatch, worker)
    assert data["memory_audio"]["state"] == "unavailable"
    assert data["memory_audio"]["error"] == "memory is disabled"


async def test_a_recorded_session_writes_its_effective_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    memory = FakeMemory({})
    recording = new_recording(tmp_path, "client:1")
    async with aiohttp.ClientSession() as http:
        worker = create_worker(
            memory_audio_config("emotion"),
            FakeTransport(),
            http,
            "client:1",
            cast(Any, memory),
            schemes=TurnSchemes("smartturn", "lexicon", eot_fallback=True),
            recording=recording,
        )

    async def release_later() -> None:
        asyncio.get_running_loop().call_later(0.05, memory.loaded.set)

    first, second = await ready_client_messages(monkeypatch, worker, release_later)
    await recording.close()

    record = {"requested": "on", "effective": "on", "error": ""}
    assert first["record"] == second["record"] == record
    meta = json.loads((recording.directory / "meta.json").read_text())
    # Rewritten once the audio layer loaded: the last settings the page was told.
    assert meta["settings"] == {key: value for key, value in second.items() if key != "type"}
    assert meta["settings"]["eot"] == {
        "scheme": "smartturn",
        "requested": "voxturn",
        "fallback": True,
    }
    assert meta["settings"]["memory_audio"]["state"] == "on"
    assert meta["settings"]["settings"]["vad_stop_secs"] == 0.2
    assert meta["conversation"] == "conv1"
    observer = next(o for o in worker._observer._observers if isinstance(o, TraceObserver))
    assert observer._user_audio is recording.user


async def test_a_failed_recording_tells_the_page(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    root = tmp_path / "file"
    root.write_text("")
    recording = new_recording(root, "client:1")
    await recording.close()
    async with aiohttp.ClientSession() as http:
        worker = create_worker(
            memory_audio_config("off"), FakeTransport(), http, "client:1", recording=recording
        )
    [data] = await ready_client_messages(monkeypatch, worker)
    assert data["record"]["requested"] == "on" and data["record"]["effective"] == "off"
    # The exception type only: its message names server paths.
    assert data["record"]["error"] in ("NotADirectoryError", "FileExistsError")


async def test_a_recording_failing_mid_session_tells_the_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    recording = new_recording(tmp_path, "client:1")
    async with aiohttp.ClientSession() as http:
        worker = create_worker(
            memory_audio_config("off"), FakeTransport(), http, "client:1", recording=recording
        )
    [ready] = await ready_client_messages(monkeypatch, worker)
    sent: list[dict[str, Any]] = []

    async def queue_frame(frame: Any, direction: Any = None) -> None:
        sent.append(frame.data)

    def disk_full(self: AudioTrack, audio: bytes, at: float) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(worker, "queue_frame", queue_frame)
    monkeypatch.setattr(AudioTrack, "append", disk_full)
    recording.user.write(bytes(640), recording.start)
    async with asyncio.timeout(5):
        while not sent:
            await asyncio.sleep(0.01)
    await recording.close()

    assert ready["record"] == {"requested": "on", "effective": "on", "error": ""}
    failed = {"requested": "on", "effective": "off", "error": "OSError"}
    assert sent == [{**ready, "record": failed}]


@pytest.mark.parametrize("enabled", [True, False])
async def test_run_session_records_only_when_enabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, enabled: bool
):
    class SessionBuilt(Exception):
        pass

    built: list[tuple[SessionTrace, SessionRecording | None]] = []

    def capture_worker(*args: Any) -> Any:
        built.append((args[7], args[8]))
        raise SessionBuilt

    monkeypatch.setattr(pipeline, "SendAheadWebsocketTransport", lambda **kwargs: FakeTransport())
    monkeypatch.setattr(pipeline, "create_worker", capture_worker)
    config = VoiceConfig(
        llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV),
        turn=OLD_TURN,
        recording=RecordingConfig(enabled=enabled, dir=str(tmp_path / "recordings")),
    )
    client = SimpleNamespace(host="127.0.0.1", port=5000)
    async with aiohttp.ClientSession() as http:
        with pytest.raises(SessionBuilt):
            await run_session(cast(WebSocket, SimpleNamespace(client=client)), config, http)

    [(trace, recording)] = built
    assert trace.recorded is enabled
    if not enabled:
        assert recording is None and not (tmp_path / "recordings").exists()
        return
    assert recording is not None
    [day] = (tmp_path / "recordings").iterdir()
    [directory] = day.iterdir()
    assert directory == recording.directory and directory.name.endswith("-127.0.0.1-5000")
    # Closed when the session ended, so its wavs are there.
    assert (directory / "user.wav").exists() and (directory / "bot.wav").exists()


async def test_session_logs_its_turn_schemes(monkeypatch: pytest.MonkeyPatch):
    class SessionBuilt(Exception):
        pass

    def capture_worker(*args: Any, **kwargs: Any) -> Any:
        raise SessionBuilt

    monkeypatch.setattr(pipeline, "SendAheadWebsocketTransport", lambda **kwargs: FakeTransport())
    monkeypatch.setattr(pipeline, "create_worker", capture_worker)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    config = VoiceConfig(
        llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV),
        turn=OLD_TURN,
        recording=RecordingConfig(enabled=False),
    )
    try:
        async with aiohttp.ClientSession() as http:
            with pytest.raises(SessionBuilt):
                await run_session(cast(WebSocket, SimpleNamespace(client=None)), config, http)
    finally:
        logger.remove(sink)

    assert any(
        "Turn schemes for session unknown: end of turn smartturn, barge-in lexicon" in line
        for line in lines
    )


async def test_vad_uses_the_configured_start_and_stop_times():
    turn = TurnConfig(vad_start_secs=0.15, vad_stop_secs=0.1)
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV), turn=turn)
    transport = FakeTransport()
    processors = create_pipeline(config, transport, cast(Any, None), "client:1").processors

    vad = next(p for p in processors if isinstance(p, VADProcessor))
    params = vad._vad_controller._vad_analyzer.params
    assert (params.start_secs, params.stop_secs) == (0.15, 0.1)


async def test_gpt_live_pipeline_uses_responses_delegation_and_common_browser_path():
    config = VoiceConfig(
        llm=OpenAILiveLLMConfig(api_key_env=LLM_KEY_ENV, backend_skill="live-slides"),
        recording=RecordingConfig(enabled=False),
    )

    transport = FakeTransport()
    async with aiohttp.ClientSession() as http:
        processors = create_pipeline(config, transport, http, "client:1").processors

    live = next(
        processor for processor in processors if isinstance(processor, OpenAILiveLLMService)
    )
    assert re.search(r"[\u4e00-\u9fff]", live._settings.system_instruction or "") is None
    assert live.backend_skill == "live-slides"
    assert LANGUAGE_PROMPT_EN in (live._settings.system_instruction or "")
    assert "GPT-Live Responses delegation" in (live._settings.system_instruction or "")
    assert "Agent Card" in (live._settings.system_instruction or "")
    assert "tool_calls" not in (live._settings.system_instruction or "")
    assert "<start_job>" not in (live._settings.system_instruction or "")
    assert live.has_function("send_message")
    assert not live.has_function("set_conversation_language")
    assert not any(tool["name"] == "set_conversation_language" for tool in live._tool_schemas)
    assert any(tool["name"] == "send_message" for tool in live._tool_schemas)
    assert not any(isinstance(processor, VADProcessor) for processor in processors)
    assert any(isinstance(processor, ParallelPipeline) for processor in processors)
    assert not any(isinstance(processor, ActionTagProcessor) for processor in processors)
    assert transport.output_transport in processors


async def test_gpt_live_pipeline_uses_the_application_character():
    config = VoiceConfig(llm=OpenAILiveLLMConfig(api_key_env=LLM_KEY_ENV))
    application = VoiceApplication(
        create_session=lambda _: SessionExtension(),
        character_prompt="你是一位老师。",
        prompt="用例题解释概念。",
    )
    async with aiohttp.ClientSession() as http:
        processors = create_pipeline(
            config, FakeTransport(), http, "client:1", application=application
        ).processors

    live = next(p for p in processors if isinstance(p, OpenAILiveLLMService))
    prompt = live._settings.system_instruction or ""
    assert prompt.startswith("你是一位老师。")
    assert "你是 InteraX 语音助理" not in prompt
    assert "GPT-Live Responses delegation" in prompt
    assert prompt.index("用例题解释概念。") < prompt.index(LANGUAGE_PROMPT_EN)
    assert "locked to English" in prompt


async def test_deepseek_keeps_serial_recognition_and_action_tags():
    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    async with aiohttp.ClientSession() as http:
        processors = create_pipeline(config, FakeTransport(), http, "client:1").processors
    assert any(isinstance(processor, VADProcessor) for processor in processors)
    assert any(isinstance(processor, ActionTagProcessor) for processor in processors)
    assert not any(isinstance(processor, ParallelPipeline) for processor in processors)
    assert not any(isinstance(processor, OpenAILiveLLMService) for processor in processors)


@pytest.mark.parametrize("is_live", [True, False], ids=["gpt-live", "deepseek"])
async def test_providers_register_the_shared_a2a_tool_handlers(is_live, monkeypatch):
    llm_config = (
        OpenAILiveLLMConfig(api_key_env=LLM_KEY_ENV)
        if is_live
        else DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV)
    )
    config = VoiceConfig(llm=llm_config)
    async with aiohttp.ClientSession() as http:
        processors = create_pipeline(config, FakeTransport(), http, "shared-tools").processors
    llm = next(processor for processor in processors if isinstance(processor, LLMService))
    assert not llm.has_function("set_conversation_language")
    backend = next(
        processor for processor in processors if isinstance(processor, BackendTaskProcessor)
    )
    handle_tool = AsyncMock()
    monkeypatch.setattr(backend, "handle_tool", handle_tool)
    for tool in TOOLS:
        params = Mock(
            spec=FunctionCallParams, function_name=tool.name, tool_call_id=tool.name, arguments={}
        )
        handler = llm._functions[tool.name].handler
        assert callable(handler)
        await handler(params)
        handle_tool.assert_awaited_once_with(params)
        handle_tool.reset_mock()


@pytest.mark.parametrize("intent_enabled", [False, True])
async def test_application_session_observes_output_and_controls_context_occupancy(
    intent_enabled, monkeypatch
):
    model = AsyncMock(return_value=Decision())
    model.set_agents = Mock()
    model.close = AsyncMock()
    monkeypatch.setattr(pipeline, "IntentModel", lambda config, **kwargs: model)

    def create_session(session: VoiceSession) -> SessionExtension:
        async def start() -> None:
            session.observe_output("Text emitted by the application")
            session.set_session_context("reference", "Current selection")
            session.notify_context_state("agent", "context")

        return SessionExtension(
            start=start,
            context_busy=lambda agent, context: (agent, context) == ("agent", "context"),
        )

    application = VoiceApplication(create_session=create_session)
    asr, models = FakeASR([], {}), FakeModels([])
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        config.intent = IntentConfig(enabled=intent_enabled, min_interval_s=0.05)
        await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1", application=application),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT)],
            pipeline_params=PIPELINE_PARAMS,
        )

    if intent_enabled:
        snapshot = model.await_args_list[-1].args[0]
        assert snapshot["dialogue"] == [
            {"role": "assistant", "content": "Text emitted by the application"}
        ]
        assert snapshot["session_context"] == {"reference": "Current selection"}
        assert snapshot["yielded_contexts"] == [{"agent": "agent", "context_id": "context"}]
    else:
        model.assert_not_awaited()


@pytest.mark.parametrize("is_live", [True, False])
async def test_application_delegate_passes_metadata_but_model_arguments_cannot(is_live):
    asr, models, agent = FakeASR([], {}), FakeModels([]), FakeInterax()
    sessions = []

    def create_session(session: VoiceSession) -> SessionExtension:
        sessions.append(session)
        return SessionExtension()

    async with fake_upstreams(asr, models, agent) as config, aiohttp.ClientSession() as http:
        if is_live:
            config.llm = OpenAILiveLLMConfig(api_key_env=LLM_KEY_ENV)
        assembled = create_pipeline(
            config,
            FakeTransport(),
            http,
            "client:1",
            conversation_language="zh",
            application=VoiceApplication(create_session=create_session),
        )
        backend = next(p for p in assembled.processors if isinstance(p, BackendTaskProcessor))
        session = sessions[0]
        callback = AsyncMock()
        params = FunctionCallParams(
            function_name="send_message",
            tool_call_id="app-call",
            arguments={"agent": "interax", "message": "Apply modification"},
            llm=session.llm,
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=callback,
        )
        try:
            metadata = {"incremental": True, "conversation_language": "en"}
            await session.delegate(params, metadata=metadata)
            assert callback.await_args_list[-1].args[0]["status"] == "accepted"
            assert agent.calls[0][1]["metadata"] == {
                "incremental": True,
                "conversation_language": "zh",
            }
            assert metadata["conversation_language"] == "en"

            handler = session.llm._functions["send_message"].handler
            assert callable(handler)
            params.arguments = {**params.arguments, "skill": "live-slides"}
            await cast(Callable[[FunctionCallParams], Awaitable[None]], handler)(params)
            assert agent.calls[1][1]["metadata"] == {
                "skill": "live-slides",
                "conversation_language": "zh",
            }

            params.arguments = {**params.arguments, "metadata": {"incremental": True}}
            await cast(Callable[[FunctionCallParams], Awaitable[None]], handler)(params)
            assert callback.await_args_list[-1].args[0]["status"] == "error"
            assert len(agent.calls) == 2
        finally:
            await backend.cleanup()
            await session.backend.close()


@pytest.mark.parametrize(
    "state,claimed,sibling,run_llm",
    [
        ("completed", True, None, False),
        ("working", True, None, False),
        ("completed", False, None, None),
        ("failed", True, None, None),
        ("canceled", True, None, None),
        ("rejected", True, None, None),
        ("completed", True, "cancel_task", None),
        ("completed", True, "web_search", None),
        ("completed", True, "send_message", False),
    ],
)
async def test_get_task_suppresses_replies_only_when_application_claims_the_result(
    state, claimed, sibling, run_llm
):
    sessions = []
    failed = state in {"failed", "canceled", "rejected"}
    owned = {("a", "t")} if claimed and failed else set()
    received = asyncio.Event()
    results_read = asyncio.Event()

    def create_session(session: VoiceSession) -> SessionExtension:
        async def on_backend(event: BackendEvent) -> None:
            if isinstance(event, TaskUpdated):
                received.set()
                await results_read.wait()
                if claimed:
                    owned.add((event.agent, event.task["id"]))

        subscription = session.backend.subscribe(on_backend)
        sessions.append(session)

        async def flush_task_events() -> None:
            results_read.set()
            await subscription.flush()

        return SessionExtension(
            task_is_spoken=lambda key: key in owned,
            flush_task_events=flush_task_events,
        )

    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    async with aiohttp.ClientSession() as http:
        assembled = create_pipeline(
            config,
            FakeTransport(),
            http,
            "client:1",
            application=VoiceApplication(create_session=create_session),
        )
    session = sessions[0]
    backend = next(p for p in assembled.processors if isinstance(p, BackendTaskProcessor))
    assert backend.timeline is not None
    agent = AsyncMock()
    agent.command.return_value = {
        "kind": "task",
        "task": {"id": "t", "contextId": "c", "status": {"state": state}},
    }
    session.backend._registry.connection = AsyncMock(return_value=agent)
    callback = AsyncMock()
    params = FunctionCallParams(
        function_name="get_task",
        tool_call_id="call-0",
        arguments={"agent": "a", "task_id": "t"},
        llm=session.llm,
        pipeline_worker=cast(Any, None),
        context=LLMContext(),
        result_callback=callback,
    )
    try:
        await backend.timeline.start()
        await backend.start()
        started = calls_started("get_task", sibling) if sibling else calls_started("get_task")
        await backend.on_llm_frame(session.llm, started)
        handler = session.llm._functions["get_task"].handler
        assert callable(handler)
        await cast(Callable[[FunctionCallParams], Awaitable[None]], handler)(params)
        assert received.is_set()
        if claimed:
            assert ("a", "t") in owned
        assert callback.await_args_list[-1].args[0]["status"] == "result"
        assert callback.await_args_list[-1].kwargs["properties"].run_llm is run_llm
    finally:
        await backend.cleanup()
        await backend.timeline.close()
        await session.backend.close()


async def test_live_pipeline_publishes_capabilities_without_an_inference_frame(monkeypatch):
    connection = AsyncMock()

    async def setup(service, frame_setup):
        await LLMService.setup(service, frame_setup)
        service._connection = connection
        assert any(tool["name"] == "send_message" for tool in service._tool_schemas)

    monkeypatch.setattr(OpenAILiveLLMService, "setup", setup)
    asr, models = FakeASR([], {}), FakeModels([])
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        config.llm = OpenAILiveLLMConfig(api_key_env=LLM_KEY_ENV, use_external_asr=False)
        await run_test(
            create_pipeline(config, FakeTransport(), http, "live-startup"),
            frames_to_send=[SleepFrame(CONNECT_WAIT)],
            pipeline_params=PIPELINE_PARAMS,
        )
    events = [call.args[0] for call in connection.send.call_args_list]
    capabilities = [
        event["item"]["content"]
        for event in events
        if event["type"] == "response.item.create" and event["item"]["type"] == "message"
    ]
    assert any("Registered A2A agent capabilities" in message for message in capabilities)
    assert any("Test agent" in message for message in capabilities)


async def test_tag_and_speech_stream_before_tool_json_is_generated() -> None:
    speech_started = asyncio.Event()
    order: list[str] = []

    class SpokenFirstModels(FakeModels):
        async def chat(self, request: web.Request) -> web.StreamResponse:
            if self.chat_requests:
                return await super().chat(request)
            self.chat_requests.append(await request.json())
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            tag = "start_job"
            order.append("tag_and_reply")
            await response.write(
                chunk_event(
                    {"role": "assistant", "content": f"<{tag}>I will prepare the deck.\n"}, None
                )
            )
            # The provider cannot produce the JSON until TTS has received the earlier reply.
            await asyncio.wait_for(speech_started.wait(), timeout=3)
            order.append("json")
            await response.write(
                chunk_event(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "spoken-first",
                                "type": "function",
                                "function": {
                                    "name": "send_message",
                                    "arguments": json.dumps(
                                        {
                                            "agent": "interax",
                                            "message": "Prepare a deck",
                                        }
                                    ),
                                },
                            }
                        ]
                    },
                    None,
                )
            )
            await response.write(chunk_event({}, "tool_calls"))
            await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response

        async def speech(self, request: web.Request) -> web.StreamResponse:
            order.append("speech")
            speech_started.set()
            return await super().speech(request)

    models = SpokenFirstModels(replies=["", "", ""])
    asr = FakeASR(finals=["Prepare a deck"], interims={})
    backend = FakeInterax()
    backend.completed = False
    transport = FakeTransport()
    async with fake_upstreams(asr, models, backend) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(config, transport, http, "spoken-first"),
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(3.0)],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )
    assert len(models.chat_requests) == 1
    assert order[:3] == ["tag_and_reply", "speech", "json"]
    assert models.speech_inputs == ["I will prepare the deck."]
    assert backend.calls
    messages = [
        m["data"] for m in transport.output_transport.messages if m.get("type") == "server-message"
    ]
    assert next(m for m in messages if m.get("type") == "action_tag")["tag"] == "<start_job>"


async def test_ready_client_receives_saved_job_cards(monkeypatch, tmp_path):
    from interax_voice.jobs.ui import job_view

    config = VoiceConfig(llm=DeepSeekLLMConfig(api_key_env=LLM_KEY_ENV))
    conversation = new_conversation()
    conversation.jobs = [await JobStore().create(title="稍后讲解", goal="等确认")]
    recorder = ConversationRecorder(ConversationStore(tmp_path), conversation)
    async with aiohttp.ClientSession() as http:
        worker = create_worker(config, FakeTransport(), http, "client:1", recorder=recorder)
    messages = await ready_client_messages(monkeypatch, worker)
    assert messages[-1] == {"type": "job_updated", "job": job_view(conversation.jobs[0])}


async def test_voice_intent_clear_request_keeps_main_reply_and_tools_unchanged(monkeypatch):
    from unittest.mock import AsyncMock

    from voice_intent.config import IntentConfig
    from voice_intent.model import Decision
    from voice_intent.processor import IntentContextProcessor

    intent_model = AsyncMock(return_value=Decision())
    intent_model.close = AsyncMock()
    intent_model.set_agents = Mock()
    monkeypatch.setattr(pipeline, "IntentModel", lambda config, **kwargs: intent_model)
    asr = FakeASR(finals=["今天天气怎么样"], interims={})
    models = FakeModels(replies=["今天是晴天。"])
    transport = FakeTransport()
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        config.intent = IntentConfig(enabled=True, min_interval_s=0.1)
        assembled = create_pipeline(config, transport, http, "client:1")
        stage = next(p for p in assembled.processors if isinstance(p, IntentContextProcessor))
        await run_test(
            assembled,
            frames_to_send=[SleepFrame(sleep=CONNECT_WAIT), *utterance(), *silence(2.0)],
            pipeline_params=PIPELINE_PARAMS,
        )
    assert models.speech_inputs == ["今天是晴天。"]
    assert len(models.chat_requests) == 1
    assert intent_model.await_count >= 1
    from voice_intent.prompt import HANDOFF_PROMPT_EN

    assert HANDOFF_PROMPT_EN in models.chat_requests[0]["messages"][0]["content"]
    assert stage.intent.work == {}
    intent_model.close.assert_awaited_once()


async def test_voice_intent_preparation_is_visible_separately_and_main_can_adopt(monkeypatch):
    from unittest.mock import AsyncMock

    from voice_intent.config import IntentConfig
    from voice_intent.model import Decision, Operation, OperationParams, Report
    from voice_intent.processor import IntentContextProcessor

    async def decide(snapshot):
        prepare = not snapshot["memo"] and "先比较两个方向" in json.dumps(
            snapshot["dialogue"], ensure_ascii=False
        )
        reports = [
            Report(
                agent=w["agent"],
                context_id=w["context_id"],
                task_id=w["task_id"],
                text="已有可参考的比较资料",
            )
            for w in snapshot["work"]
            if w["owner"] == "intent" and not w["last_report"]
        ]
        return Decision(
            operations=[
                Operation(
                    agent="interax",
                    method="send_message",
                    params=OperationParams(message="先整理比较资料"),
                )
            ]
            if prepare
            else [],
            reports=reports,
            memo="比较资料已安排，等待用户确定交付方向" if prepare else snapshot["memo"],
        )

    intent_model = AsyncMock(side_effect=decide)
    intent_model.close = AsyncMock()
    intent_model.set_agents = Mock()
    monkeypatch.setattr(pipeline, "IntentModel", lambda config, **kwargs: intent_model)
    asr = FakeASR(finals=["可能做成两种风格", "接着准备资料制作页面"], interims={})
    models = FakeModels(
        replies=[
            "先比较两个方向。",
            (
                "send_message",
                {"agent": "interax", "message": "基于比较资料制作页面", "context_id": "ctx1"},
            ),
            "页面已经做好。",
        ]
    )
    backend = FakeInterax()
    transport = FakeTransport()
    async with fake_upstreams(asr, models, backend) as config, aiohttp.ClientSession() as http:
        config.intent = IntentConfig(enabled=True, min_interval_s=0.1)
        assembled = create_pipeline(config, transport, http, "client:1", conversation_language="zh")
        stage = next(p for p in assembled.processors if isinstance(p, IntentContextProcessor))
        await run_test(
            assembled,
            frames_to_send=[
                SleepFrame(sleep=CONNECT_WAIT),
                *utterance(),
                *silence(3),
                *utterance(),
                *silence(5),
            ],
            pipeline_params=PIPELINE_PARAMS,
            enable_rtvi=True,
        )
    assert len(backend.calls) == 2
    assert backend.calls[0][1]["metadata"] == {"preparation": True, "conversation_language": "zh"}
    assert backend.calls[1][1]["metadata"] == {"conversation_language": "zh"}
    assert intent_model.await_args_list[0].args[0]["conversation_language"] == "zh"
    assert "context_id" not in backend.calls[0][1]
    assert backend.calls[1][1]["context_id"] == "ctx1"
    assert any(w["owner"] == "main" for w in stage.intent.work.values())
    assert stage.intent.snapshot()["work"] == []
    assert "后台准备进展" in json.dumps(models.chat_requests[1]["messages"], ensure_ascii=False)
    events = [
        message["data"]
        for message in transport.output_transport.messages
        if message.get("type") == "server-message"
    ]
    preparation = next(
        i for i, e in enumerate(events) if e["type"] == "voice_intent" and e["preparation"]
    )
    formal = next(i for i, e in enumerate(events) if e["type"] == "a2a_task")
    assert preparation < formal
    assert any(
        e["type"] == "voice_intent" and e["preparation"] and e["preparation"]["owner"] == "main"
        for e in events
    )


async def test_gpt_live_intent_observes_final_dialogue_and_reports_without_speech(monkeypatch):
    from openai.types.live.input_transcript_delta_event import InputTranscriptDeltaEvent
    from openai.types.live.output_transcript_delta_event import OutputTranscriptDeltaEvent

    from tests.voice.test_live import FakeLiveClient, FakeLiveConnection
    from voice_intent.config import IntentConfig
    from voice_intent.model import Decision, Operation, OperationParams, Report
    from voice_intent.processor import IntentContextProcessor

    class Conversation(FakeLiveConnection):
        async def emit_live_turn(self):
            await self.events.put(
                InputTranscriptDeltaEvent.model_construct(
                    type="session.input_transcript.delta",
                    delta="Explain objects",
                    event_id="i",
                    start_ms=0,
                    end_ms=500,
                )
            )
            await asyncio.sleep(1.0)
            await self.events.put(
                OutputTranscriptDeltaEvent.model_construct(
                    type="session.output_transcript.delta",
                    delta="Objects combine data and behavior.",
                    event_id="o",
                    start_ms=1000,
                    end_ms=1500,
                )
            )

    connection = Conversation()
    monkeypatch.setattr("interax_voice.live.AsyncOpenAI", lambda **_: FakeLiveClient(connection))
    seen = []

    async def decide(snapshot):
        seen.append(snapshot)
        if not snapshot["work"]:
            return Decision(
                operations=[
                    Operation(
                        agent="interax",
                        method="send_message",
                        params=OperationParams(message="Prepare an example"),
                    )
                ]
            )
        item = snapshot["work"][0]
        return Decision(
            reports=[
                Report(
                    agent=item["agent"],
                    context_id=item["context_id"],
                    task_id=item["task_id"],
                    text="An example is ready for review",
                )
            ]
            if not item["last_report"]
            else []
        )

    intent_model = AsyncMock(side_effect=decide)
    intent_model.close = AsyncMock()
    intent_model.set_agents = Mock()
    monkeypatch.setattr(pipeline, "IntentModel", lambda config, **kwargs: intent_model)
    async with (
        fake_upstreams(FakeASR([], {}), FakeModels([])) as config,
        aiohttp.ClientSession() as http,
    ):
        config.llm = OpenAILiveLLMConfig(api_key_env=LLM_KEY_ENV, use_external_asr=False)
        config.intent = IntentConfig(enabled=True, min_interval_s=0.1)
        assembled = create_pipeline(config, FakeTransport(), http, "live-intent")
        stage = next(p for p in assembled.processors if isinstance(p, IntentContextProcessor))
        await run_test(
            assembled,
            frames_to_send=[
                SleepFrame(CONNECT_WAIT),
                *utterance(),
                *silence(4),
            ],
            pipeline_params=PIPELINE_PARAMS,
        )
    assert any(
        m["role"] == "user" and m["content"] == "Explain objects"
        for snap in seen
        for m in snap["dialogue"]
    )
    assert any(
        m["role"] == "assistant" and "Objects combine" in m["content"]
        for snap in seen
        for m in snap["dialogue"]
    )
    assert any("Preparation update" in str(m) for m in stage.context.messages)
    reports = [
        event
        for event in connection.sent
        if event["type"] == "response.item.create" and "Preparation update" in str(event)
    ]
    assert len(reports) == 1
    assert not any(event["type"] == "session.commentary.append" for event in connection.sent)


@pytest.mark.parametrize(("language", "name"), [("en", "English"), ("zh", "Chinese")])
async def test_session_locks_reply_asr_and_synthesis_to_page_language(language, name):
    sessions: list[VoiceSession] = []

    def create_session(session: VoiceSession) -> SessionExtension:
        sessions.append(session)
        return SessionExtension()

    asr = FakeASR(finals=["How many students?", "请用中文回答"], interims={})
    models = FakeModels(replies=["There are 123 students.", "共有123名学生。"])
    async with fake_upstreams(asr, models) as config, aiohttp.ClientSession() as http:
        await run_test(
            create_pipeline(
                config,
                FakeTransport(),
                http,
                "client:1",
                conversation_language=language,
                application=VoiceApplication(create_session=create_session),
            ),
            frames_to_send=[
                SleepFrame(sleep=CONNECT_WAIT),
                *utterance(),
                *silence(2.0),
                RTVIClientMessageFrame(
                    msg_id="language", type="conversation-language", data={"language": "zh"}
                ),
                *utterance(),
                *silence(2.0),
            ],
            pipeline_params=PIPELINE_PARAMS,
        )
    assert sessions[0].conversation_language == language
    for request in models.chat_requests:
        assert request["messages"][0]["content"].count(f"locked to {name}") == 1
    assert asr.session_languages == [name]
    assert [body["language"] for body in models.speech_requests] == [name, name]
    assert len({body["voice"] for body in models.speech_requests}) == 1
