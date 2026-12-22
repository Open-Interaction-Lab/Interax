from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Literal, cast

import pytest

pytest.importorskip("pipecat")

import numpy as np
from loguru import logger
from pipecat.audio.turn.base_turn_analyzer import EndOfTurnState
from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import TurnMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager

from interax_voice.trace import SessionTrace, TraceEvent
from interax_voice.voxturn import (
    FALLBACK_WARNING_EVERY,
    NOISE_FLOOR_DBFS,
    Purpose,
    VoxTurnAnalyzer,
    VoxTurnClient,
    VoxTurnError,
    VoxTurnStopStrategy,
    VoxTurnUserTurnStartStrategy,
)


class FakeService:
    """A local HTTP server answering like the VoxTurn service, or failing on demand."""

    def __init__(self) -> None:
        self.mode = "ok"
        self.answers: dict[str, Any] = {"eot": {"yes": 0.9, "no": 0.1}}
        # Answers for the next calls, in order, before falling back to ``answers``.
        self.script: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.authorization: list[str | None] = []
        service = self

        class Handler(BaseHTTPRequestHandler):
            def reply(self, status: int, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                service.authorization.append(self.headers.get("Authorization"))
                self.reply(200, b'{"ok": true, "model": "fake"}')

            def do_POST(self) -> None:
                service.authorization.append(self.headers.get("Authorization"))
                service.requests.append(
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                )
                if service.mode == "slow":
                    time.sleep(1.0)
                if service.mode == "error":
                    self.reply(500, b"boom")
                    return
                answers = service.script.pop(0) if service.script else service.answers
                body = {"results": [answers], "latency_ms": 3}
                self.reply(200, json.dumps(body).encode())

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def service() -> Iterator[FakeService]:
    fake = FakeService()
    yield fake
    fake.server.shutdown()


def test_ask_sends_one_window_and_returns_its_answers(service: FakeService) -> None:
    client = VoxTurnClient(service.url, timeout_s=1.0)

    answers = client.ask(
        np.full(1600, 0.5, np.float32), purpose="eot", speaker="agent", text="不对"
    )

    assert answers == {"eot": {"yes": 0.9, "no": 0.1}}
    [item] = service.requests[0]["items"]
    assert item["speaker"] == "agent" and item["text"] == "不对"
    assert client.health() == {"ok": True, "model": "fake"}


def test_hosted_service_authorization_is_optional(
    service: FakeService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INF_API_KEY", "test-inference-key")
    client = VoxTurnClient(service.url, timeout_s=1.0)
    client.health()
    client.ask(np.zeros(160, np.int16), purpose="eot")
    assert service.authorization == ["Bearer test-inference-key"] * 2

    monkeypatch.delenv("INF_API_KEY")
    client.health()
    assert service.authorization[-1] is None


def test_error_status_raises(service: FakeService) -> None:
    service.mode = "error"
    with pytest.raises(VoxTurnError):
        VoxTurnClient(service.url, timeout_s=1.0).ask(np.zeros(160, np.int16), purpose="eot")


def test_timeout_raises_within_the_timeout(service: FakeService) -> None:
    service.mode = "slow"
    started = time.monotonic()
    with pytest.raises(VoxTurnError):
        VoxTurnClient(service.url, timeout_s=0.2).ask(np.zeros(160, np.int16), purpose="eot")
    assert time.monotonic() - started < 0.2 + 0.05


def test_refused_connection_raises() -> None:
    fake = FakeService()
    url = fake.url
    fake.server.shutdown()
    fake.server.server_close()
    with pytest.raises(VoxTurnError):
        VoxTurnClient(url, timeout_s=0.5).health()


def test_proxy_environment_is_ignored(
    service: FakeService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "")
    assert VoxTurnClient(service.url, timeout_s=1.0).health()["ok"] is True


class FakeClient(VoxTurnClient):
    """Answers with a set P(eot), or fails while ``failing``."""

    def __init__(self, p_eot: float = 0.9):
        super().__init__("http://unused", timeout_s=0.1)
        self.p_eot = p_eot
        self.failing = False
        self.windows: list[np.ndarray] = []

    def ask(
        self,
        audio: np.ndarray,
        *,
        purpose: Purpose,
        speaker: Literal["user", "agent"] = "user",
        text: str | None = None,
        barge_threshold: float | None = None,
    ) -> Any:
        if self.failing:
            raise VoxTurnError("down")
        self.windows.append(audio)
        return {"eot": {"yes": self.p_eot, "no": 1 - self.p_eot}}


def make_analyzer(client: FakeClient) -> VoxTurnAnalyzer:
    analyzer = VoxTurnAnalyzer(client=client, threshold=0.8, params=SmartTurnParams(stop_secs=2.0))
    analyzer.set_sample_rate(16000)
    return analyzer


@pytest.mark.parametrize("p_eot, prediction", [(0.95, 1), (0.3, 0)])
def test_analyzer_thresholds_p_eot(p_eot: float, prediction: int) -> None:
    analyzer = make_analyzer(FakeClient(p_eot))

    assert analyzer._predict_endpoint(np.zeros(16000, np.float32)) == {
        "prediction": prediction,
        "probability": p_eot,
    }
    assert analyzer.last_source == "voxturn"


def test_analyzer_falls_back_to_smartturn_and_rate_limits_the_warning() -> None:
    client = FakeClient()
    client.failing = True
    analyzer = make_analyzer(client)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    try:
        results = [
            analyzer._predict_endpoint(np.zeros(16000, np.float32))
            for _ in range(FALLBACK_WARNING_EVERY + 5)
        ]
    finally:
        logger.remove(sink)

    result = results[-1]

    assert set(result) == {"prediction", "probability"}
    assert analyzer.last_source == "smartturn"
    assert len(lines) == 2
    assert "SmartTurn decides" in lines[0]


async def test_verdict_metrics_name_the_model() -> None:
    client = FakeClient(0.95)
    analyzer = make_analyzer(client)
    speech, silence = bytes(np.full(320, 3000, "<i2").tobytes()), bytes(640)
    for _ in range(25):
        analyzer.append_audio(speech, is_speech=True)
    analyzer.append_audio(silence, is_speech=False)

    state, result = await analyzer.analyze_end_of_turn()

    assert state == EndOfTurnState.COMPLETE
    assert isinstance(result, TurnMetricsData)
    assert result.model == "voxturn" and result.probability == 0.95
    assert len(client.windows[0]) >= 25 * 320
    await analyzer.cleanup()


INTERVAL = 0.02
SPEECH = InputAudioRawFrame(np.full(320, 3000, "<i2").tobytes(), 16000, 1)


class BargeClient(VoxTurnClient):
    """Answers P(interrupt) from ``p_for(text)``; optionally slow or failing; counts overlaps."""

    def __init__(self, p_for: Any = lambda text: 0.1, delay: float = 0.0):
        super().__init__("http://unused", timeout_s=1.0)
        self.p_for = p_for
        self.delay = delay
        self.failing = False
        self.texts: list[str | None] = []
        self.in_flight = 0
        self.max_in_flight = 0

    def ask(
        self,
        audio: np.ndarray,
        *,
        purpose: Purpose,
        speaker: Literal["user", "agent"] = "user",
        text: str | None = None,
        barge_threshold: float | None = None,
    ) -> Any:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            time.sleep(self.delay)
            if self.failing:
                raise VoxTurnError("down")
            if speaker == "user":  # the end-of-turn analyzer
                return {"eot": {"yes": 0.95, "no": 0.05}}
            self.texts.append(text)
            p = self.p_for(text)
            wait = 0.7 if text == "等一下" else 0.0
            return {
                "intent": {"interrupt": p, "backchannel": 1 - p},
                "invalid": {"yes": 0.0, "no": 1.0},
                "state4": {"complete": 0.1, "incomplete": 0.1, "backchannel": 0.1, "wait": wait},
            }
        finally:
            self.in_flight -= 1


class Started:
    def __init__(self, strategy: VoxTurnUserTurnStartStrategy):
        self.started = 0
        self.resets = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            self.started += 1
            await strategy.handle_user_turn_started()

        @strategy.event_handler("on_reset_aggregation")
        async def on_reset_aggregation(strategy):
            self.resets += 1


async def barge_strategy(
    client: VoxTurnClient, trace: SessionTrace | None = None
) -> tuple[VoxTurnUserTurnStartStrategy, Started]:
    strategy = VoxTurnUserTurnStartStrategy(
        client=client, threshold=0.5, consecutive=2, interval_s=INTERVAL, min_chars=2, trace=trace
    )
    # The worker is only stored, never used by the strategy.
    await strategy.setup(
        FrameProcessorSetup(
            clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=cast(Any, None)
        )
    )
    return strategy, Started(strategy)


def final(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="user", timestamp="now", finalized=True)


def interim(text: str) -> InterimTranscriptionFrame:
    return InterimTranscriptionFrame(text=text, user_id="user", timestamp="now")


async def speak(strategy: VoxTurnUserTurnStartStrategy, seconds: float) -> None:
    for _ in range(int(seconds / 0.02)):
        await strategy.process_frame(SPEECH)
        await asyncio.sleep(0.02)


async def test_interrupting_answers_in_a_row_interrupt_while_the_user_speaks():
    client = BargeClient(lambda text: 0.9)
    strategy, events = await barge_strategy(client)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(interim("不对不对"))

    await speak(strategy, 0.3)

    assert events.started == 1
    assert len(client.texts) == 2
    assert client.texts[-1] == "不对不对"
    await strategy.cleanup()


async def test_backchannel_keeps_the_bot_talking_and_resets_the_aggregation():
    client = BargeClient(lambda text: 0.1)
    strategy, events = await barge_strategy(client)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(interim("嗯嗯"))
    await speak(strategy, 0.2)
    await strategy.process_frame(VADUserStoppedSpeakingFrame())
    result = await strategy.process_frame(final("嗯嗯，对。"))

    assert result == ProcessFrameResult.CONTINUE
    assert events.started == 0 and events.resets == 1
    assert client.texts[-1] == "嗯嗯，对。"
    await strategy.cleanup()


@pytest.mark.parametrize(
    "said",
    [
        "下一页。",
        "翻到第三页。",
        "这页再讲一遍。",
        "回到刚才那页",
        "Pause.",
        "Skip!",
        "Repeat.",
        "stop",
        "next",
        "back",
        "continue",
        "resume",
    ],
)
async def test_words_that_steer_the_page_interrupt_whatever_the_audio_sounded_like(said: str):
    client = BargeClient(lambda text: 0.0)
    strategy, events = await barge_strategy(client)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await speak(strategy, 0.06)
    await strategy.process_frame(VADUserStoppedSpeakingFrame())

    result = await strategy.process_frame(final(said))

    assert result == ProcessFrameResult.STOP
    assert events.started == 1 and events.resets == 0
    await strategy.cleanup()


async def test_short_stop_word_is_decided_on_its_final():
    client = BargeClient(lambda text: 0.9 if text == "停。" else 0.1)
    strategy, events = await barge_strategy(client)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await speak(strategy, 0.06)
    await strategy.process_frame(VADUserStoppedSpeakingFrame())

    result = await strategy.process_frame(final("停。"))

    assert result == ProcessFrameResult.STOP
    assert events.started == 1
    await strategy.cleanup()


async def test_speech_while_the_bot_is_idle_starts_without_asking():
    client = BargeClient(lambda text: 0.1)
    strategy, events = await barge_strategy(client)

    result = await strategy.process_frame(VADUserStartedSpeakingFrame())

    assert result == ProcessFrameResult.STOP
    assert events.started == 1 and client.texts == []


async def test_vad_start_during_the_latch_after_the_bot_stopped_starts_at_once():
    client = BargeClient(lambda text: 0.1)
    strategy, events = await barge_strategy(client)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame())
    await strategy.process_frame(BotStoppedSpeakingFrame())

    result = await strategy.process_frame(VADUserStartedSpeakingFrame())

    assert result == ProcessFrameResult.STOP
    assert events.started == 1
    calls = len(client.texts)
    await asyncio.sleep(5 * INTERVAL)
    assert len(client.texts) == calls


async def test_one_call_at_a_time_and_cleanup_stops_polling():
    client = BargeClient(lambda text: 0.1, delay=0.08)
    strategy, _ = await barge_strategy(client)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await speak(strategy, 0.4)

    assert client.max_in_flight == 1
    await strategy.cleanup()
    await asyncio.sleep(0.1)
    calls = len(client.texts)
    await asyncio.sleep(0.2)
    assert len(client.texts) == calls


@pytest.mark.parametrize("text, interrupts", [("等一下", True), ("对对对", False)])
async def test_failed_call_hands_the_utterance_to_the_word_lists(text: str, interrupts: bool):
    client = BargeClient()
    client.failing = True
    strategy, events = await barge_strategy(client)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await speak(strategy, 0.06)

    await strategy.process_frame(interim(text))

    assert events.started == int(interrupts)
    await strategy.cleanup()


async def test_fallback_warnings_are_rate_limited():
    client = BargeClient()
    client.failing = True
    strategy, _ = await barge_strategy(client)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    try:
        await strategy.process_frame(BotStartedSpeakingFrame())
        for _ in range(FALLBACK_WARNING_EVERY + 5):
            await strategy.process_frame(VADUserStartedSpeakingFrame())
            await speak(strategy, 0.04)
            await strategy.process_frame(VADUserStoppedSpeakingFrame())
            await strategy.process_frame(final("对。"))
    finally:
        logger.remove(sink)
        await strategy.cleanup()

    assert len(lines) == 2


async def test_decision_is_logged_without_the_text():
    client = BargeClient(lambda text: 0.91)
    strategy, _ = await barge_strategy(client)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(interim("不对"))
        await speak(strategy, 0.3)
    finally:
        logger.remove(sink)
        await strategy.cleanup()

    [verdict] = [line for line in lines if "barge-in verdict" in line]
    assert "interrupt (voxturn, p=0.91, state interrupt, 2 calls) after" in verdict
    assert " ms" in verdict
    assert "不对" not in verdict


async def test_short_stop_word_ends_its_turn_without_the_stop_timeout():
    client = BargeClient(lambda text: 0.9 if text == "停。" else 0.1)
    analyzer = VoxTurnAnalyzer(client=client, threshold=0.8)
    aggregator = LLMUserAggregator(
        LLMContext(),
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[
                    VoxTurnUserTurnStartStrategy(
                        client=client, threshold=0.5, consecutive=2, interval_s=0.05, min_chars=2
                    )
                ],
                stop=[VoxTurnStopStrategy(turn_analyzer=analyzer, recheck=analyzer.recheck)],
            ),
        ),
    )
    turns: list[tuple[str, float]] = []
    started = time.monotonic()

    @aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        turns.append((message.content, time.monotonic() - started))

    frames_to_send = [
        BotStartedSpeakingFrame(),
        VADUserStartedSpeakingFrame(),
        *[SPEECH] * 5,
        SleepFrame(),
        VADUserStoppedSpeakingFrame(),
        *[InputAudioRawFrame(bytes(640), 16000, 1)] * 5,
        SleepFrame(sleep=0.15),
        final("停。"),
        SleepFrame(sleep=2.0),
    ]
    down_frames, _ = await run_test(Pipeline([aggregator]), frames_to_send=frames_to_send)

    assert sum(isinstance(frame, InterruptionFrame) for frame in down_frames) == 1
    assert [text for text, _ in turns] == ["停。"]
    # The final arrives about 0.3 s in. A turn left without text would end only when the
    # pipeline ends (2 s later here) or on the aggregator's 5 s user_turn_stop_timeout.
    assert turns[0][1] < 1.0


async def test_recheck_asks_about_the_buffered_turn_and_names_voxturn() -> None:
    client = FakeClient(0.7)
    analyzer = make_analyzer(client)
    speech, silence = np.full(320, 3000, "<i2").tobytes(), bytes(640)
    for _ in range(25):
        analyzer.append_audio(speech, is_speech=True)
    for _ in range(10):
        analyzer.append_audio(silence, is_speech=False)

    result = await analyzer.recheck()

    assert result is not None and result.model == "voxturn"
    assert result.probability == 0.7 and result.is_complete is False
    assert len(client.windows[-1]) >= 25 * 320 + 10 * 320
    client.failing = True
    assert await analyzer.recheck() is None
    await analyzer.cleanup()


def test_ask_adds_the_noise_floor_the_model_was_evaluated_with(service: FakeService) -> None:
    VoxTurnClient(service.url, timeout_s=1.0).ask(np.zeros(16000, np.int16), purpose="eot")

    [item] = service.requests[0]["items"]
    sent = np.frombuffer(base64.b64decode(item["audio"]), "<i2").astype(np.float64) / 32768
    level_db = 20 * np.log10(np.sqrt(np.mean(sent**2)))
    assert abs(level_db - NOISE_FLOOR_DBFS) < 1.5


async def test_wait_state_interrupts_even_with_a_low_interrupt_probability():
    client = BargeClient(lambda text: 0.45)
    strategy, events = await barge_strategy(client)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(interim("等一下"))

    await speak(strategy, 0.3)

    assert events.started == 1
    await strategy.cleanup()


async def test_backchannel_log_reports_the_highest_interrupt_probability():
    client = BargeClient(lambda text: 0.3)
    strategy, _ = await barge_strategy(client)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await speak(strategy, 0.1)
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        await strategy.process_frame(final("嗯嗯。"))
    finally:
        logger.remove(sink)
        await strategy.cleanup()

    [verdict] = [line for line in lines if "barge-in verdict" in line]
    assert "backchannel (voxturn, max p=0.30," in verdict


def traced(trace: SessionTrace) -> list[tuple[str, dict[str, Any]]]:
    trace.subscribe(True)
    return [(e.kind, e.attrs) for e in trace.drain() if e.track == "voxturn"]


async def test_each_call_is_traced_with_its_purpose(service: FakeService) -> None:
    # Incomplete at the VAD stop, then rechecked three times until the third calls it complete.
    p_eots = [0.3, 0.4, 0.5, 0.9]
    service.script = [{"eot": {"yes": p, "no": 1 - p}} for p in p_eots]
    trace = SessionTrace()
    analyzer = VoxTurnAnalyzer(
        client=VoxTurnClient(service.url, timeout_s=1.0, trace=trace),
        threshold=0.8,
        params=SmartTurnParams(stop_secs=2.0),
    )
    analyzer.set_sample_rate(16000)
    speech, silence = np.full(320, 3000, "<i2").tobytes(), bytes(640)
    for _ in range(25):
        analyzer.append_audio(speech, is_speech=True)
    analyzer.append_audio(silence, is_speech=False)

    state, _ = await analyzer.analyze_end_of_turn()
    verdicts = []
    for _ in range(3):
        analyzer.append_audio(silence, is_speech=False)
        result = await analyzer.recheck()
        assert result is not None
        verdicts.append(result.is_complete)
    await analyzer.cleanup()

    assert state == EndOfTurnState.INCOMPLETE
    assert verdicts == [False, False, True]
    events = traced(trace)
    assert [kind for kind, _ in events] == ["eot", "recheck", "recheck", "recheck"]
    assert [attrs for _, attrs in events] == [{"ok": True, "p_eot": p} for p in p_eots]
    trace.subscribe(True)
    assert all(e.end is not None and e.end >= e.start for e in trace.drain())


async def test_each_barge_in_poll_is_traced(service: FakeService) -> None:
    service.answers = {
        "intent": {"interrupt": 0.2, "backchannel": 0.8},
        "invalid": {"yes": 0.0, "no": 1.0},
        "state4": {"complete": 0.1, "incomplete": 0.1, "backchannel": 0.7, "wait": 0.1},
    }
    received: list[tuple[TraceEvent, dict[str, Any] | None]] = []
    trace = SessionTrace(sink=lambda event, content: received.append((event, content)))
    strategy, _ = await barge_strategy(VoxTurnClient(service.url, 1.0, trace))
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(interim("嗯嗯"))
    await speak(strategy, 0.2)
    await strategy.cleanup()

    events = traced(trace)
    assert len(events) == len(service.requests) >= 3
    assert events[0] == (
        "barge",
        {
            "ok": True,
            "p_interrupt": 0.2,
            "state4": "backchannel",
            "invalid": 0.0,
            "interrupts": False,
        },
    )
    # The transcript sent to VoxTurn goes to the recording only.
    assert "嗯" not in str(events)
    assert {"text": "嗯嗯"} in [content for e, content in received if e.track == "voxturn"]


async def test_failed_calls_are_traced_and_left_to_the_fallbacks(service: FakeService) -> None:
    service.mode = "error"
    trace = SessionTrace()
    analyzer = VoxTurnAnalyzer(
        client=VoxTurnClient(service.url, timeout_s=1.0, trace=trace),
        threshold=0.8,
        params=SmartTurnParams(stop_secs=2.0),
    )
    analyzer.set_sample_rate(16000)
    assert set(analyzer._predict_endpoint(np.zeros(16000, np.float32))) == {
        "prediction",
        "probability",
    }
    strategy, _ = await barge_strategy(VoxTurnClient(service.url, 1.0, trace))
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await speak(strategy, 0.1)
    await strategy.cleanup()

    assert traced(trace) == [("eot", {"ok": False}), ("barge", {"ok": False})]


async def test_barge_in_decisions_are_traced_with_their_answers():
    received: list[tuple[TraceEvent, dict[str, Any] | None]] = []
    trace = SessionTrace(sink=lambda event, content: received.append((event, content)))
    strategy, events = await barge_strategy(BargeClient(lambda text: 0.9), trace)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(interim("不对不对"))
    await speak(strategy, 0.2)
    await strategy.cleanup()

    trace.subscribe(True)
    [decision] = [e for e in trace.drain() if e.kind == "barge_in"]
    assert events.started == 1
    assert decision.attrs["decision"] == "interrupt"
    assert decision.attrs["scheme"] == "voxturn" and decision.attrs["fallback"] is False
    assert decision.attrs["rule"] == "voxturn" and decision.attrs["state"] == "interrupt"
    assert decision.attrs["p_interrupt"] == 0.9 and decision.attrs["num_calls"] == 2
    # Recorded in the turn the interruption opens: the first one here.
    assert decision.turn == 1
    assert "不对" not in str(decision.to_dict())
    assert [content for e, content in received if e.id == decision.id] == [{"text": "不对不对"}]
