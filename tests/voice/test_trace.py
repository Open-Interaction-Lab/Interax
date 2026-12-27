import pytest

pytest.importorskip("pipecat")

import json
import threading
from pathlib import Path
from typing import Any, cast

from pipecat.adapters.llm.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EagerEndOfTurnCancelFrame,
    Frame,
    FunctionCallFromLLM,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MetricsFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import (
    LLMTokenUsage,
    LLMUsageMetricsData,
    ProcessingMetricsData,
    TTFBMetricsData,
)
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.deepseek.llm import DeepSeekLLMService
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.llm import OpenAILLMService

from interax_voice import trace as trace_module
from interax_voice.backend.processor import SEND_TOOL
from interax_voice.recording import SessionRecording
from interax_voice.stt import QwenRealtimeSTTService
from interax_voice.trace import SessionTrace, TraceEvent, TraceObserver


def test_attributes_outside_the_table_fail():
    trace = SessionTrace()
    trace.record("tts", "sentence", 1.0, 2.0, outcome="completed", num_chars=4)
    with pytest.raises(AssertionError):
        trace.record("tts", "sentence", text_len=4)
    with pytest.raises(AssertionError):
        # A string attribute takes only its declared values, never free text.
        trace.record("tts", "sentence", outcome="今天是晴天。")
    with pytest.raises(AssertionError):
        trace.record("asr", "interim", num_chars="今天")
    with pytest.raises(AssertionError):
        trace.record("tts", "paragraph")


def test_records_from_many_threads_are_all_kept():
    trace = SessionTrace()

    def record_many() -> None:
        for _ in range(200):
            trace.record("asr", "interim", num_chars=1)

    threads = [threading.Thread(target=record_many) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    trace.subscribe(True)
    events = trace.drain()
    assert len(events) == 1600
    assert sorted(e.id for e in events) == list(range(1, 1601))


def test_oldest_turns_are_dropped_beyond_the_limit():
    trace = SessionTrace(max_turns=3)
    trace.record("delegation", "progress", turn=None, num_notes=1)
    for _ in range(5):
        trace.open_turn()
        trace.record("asr", "open")
        trace.end_turn()
        trace.record("delegation", "progress", turn=trace.active_turn, num_notes=1)

    trace.subscribe(True)
    events = trace.drain()
    assert {e.turn for e in events if e.track == "asr"} == {3, 4, 5}
    # Background events between kept turns stay; older ones go with their turns.
    assert [e.id for e in events if e.turn is None] == [7, 9, 11]


def test_event_count_is_capped():
    trace = SessionTrace(max_events=10)
    for _ in range(25):
        trace.record("asr", "open")
    trace.subscribe(True)
    assert [e.id for e in trace.drain()] == list(range(16, 26))


def test_events_go_to_the_latest_turn_unless_given_one():
    trace = SessionTrace()
    assert trace.record("asr", "open").turn is None
    assert trace.open_turn() == 1
    assert trace.active_turn == 1
    trace.end_turn()
    assert trace.active_turn is None
    assert trace.record("asr", "open").turn == 1
    trace.open_turn()
    assert trace.record("memory", "write", turn=1, outcome="stored").turn == 1


def test_subscribing_hands_out_kept_events_then_new_ones():
    trace = SessionTrace()
    trace.record("asr", "open")
    trace.record("asr", "commit", vad_stop_secs=0.2)
    assert trace.drain() == []

    trace.subscribe(True)
    assert [e.kind for e in trace.drain()] == ["open", "commit"]
    assert trace.drain() == []
    trace.record("asr", "final", num_chars=3)
    [event] = trace.drain()
    assert event.to_dict()["attrs"] == {"num_chars": 3}

    trace.subscribe(False)
    trace.record("asr", "open")
    assert trace.drain() == []
    # Subscribing again hands out everything kept, for a page that reopened its panel.
    trace.subscribe(True)
    assert len(trace.drain()) == 4


def test_content_goes_to_the_sink_only():
    received: list[tuple[TraceEvent, dict[str, Any] | None]] = []
    trace = SessionTrace(sink=lambda event, content: received.append((event, content)))
    assert trace.recorded
    trace.subscribe(True)
    event = trace.record("asr", "final", content={"text": "今天天气怎么样"}, num_chars=7)
    trace.record("asr", "open")

    assert received == [(event, {"text": "今天天气怎么样"}), (received[1][0], None)]
    drained = [e.to_dict() for e in trace.drain()]
    assert "content" not in drained[0]
    assert "今天" not in json.dumps(drained, ensure_ascii=False)


def test_a_search_keeps_its_query_and_results_off_the_page():
    received: list[dict[str, Any] | None] = []
    trace = SessionTrace(sink=lambda event, content: received.append(content))
    trace.subscribe(True)
    content = {
        "query": "上海 天气",
        "ori_question": "今天上海天气怎么样",
        "results": [{"title": "上海"}],
    }
    trace.record("search", "query", 1.0, 1.5, content=content, outcome="ok", num_results=1)
    trace.record("llm", "function_call", 1.0, 1.5, function="web_search", cancelled=False)

    assert received == [content, None]
    drained = [e.to_dict() for e in trace.drain()]
    assert [e["attrs"] for e in drained] == [
        {"outcome": "ok", "num_results": 1},
        {"function": "web_search", "cancelled": False},
    ]
    assert "上海" not in json.dumps(drained, ensure_ascii=False)
    with pytest.raises(AssertionError):
        trace.record("search", "query", outcome="上海", num_results=1)


def test_without_a_sink_content_is_dropped():
    trace = SessionTrace()
    assert not trace.recorded
    trace.record("asr", "final", content={"text": "今天天气怎么样"}, num_chars=7)
    trace.subscribe(True)
    [event] = trace.drain()
    assert "今天" not in json.dumps(event.to_dict(), ensure_ascii=False)


class Clock:
    """Stands in for ``time.time`` in the trace module."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now

    def time(self) -> float:
        return self.now


class Hops:
    """Pushes frames to a TraceObserver the way the worker reports each hop."""

    def __init__(self, observer: TraceObserver, clock: Clock, llm: LLMService[Any] | None = None):
        self.observer = observer
        self.clock = clock
        self.vad = FrameProcessor(name="vad")
        self.stt = QwenRealtimeSTTService(url="ws://127.0.0.1:1")
        self.user_aggregator = FrameProcessor(name="user")
        self.memory = FrameProcessor(name="memory")
        self.llm = llm or OpenAILLMService(api_key="test")
        self.tts = FrameProcessor(name="tts")
        self.output = FrameProcessor(name="output")

    async def push(
        self,
        at: float,
        frame: Frame,
        source: FrameProcessor,
        destination: FrameProcessor,
        *,
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
        first_push: bool = True,
    ) -> None:
        self.clock.now = at
        await self.observer.on_push_frame(
            FramePushed(
                source=source,
                destination=destination,
                frame=frame,
                direction=direction,
                timestamp=0,
                first_push=first_push,
            )
        )

    async def user_turn(self, at: float, text: str = "今天天气怎么样") -> None:
        """A user turn from the VAD start to the final transcript, ending 1 s after ``at``."""
        vad_start = VADUserStartedSpeakingFrame()
        await self.push(at, vad_start, self.vad, self.stt)
        await self.push(at, vad_start, self.stt, self.user_aggregator, first_push=False)
        started = UserStartedSpeakingFrame()
        await self.push(at + 0.01, started, self.user_aggregator, self.memory)
        await self.push(at + 0.01, started, self.memory, self.llm, first_push=False)
        await self.push(at + 0.01, InterruptionFrame(), self.user_aggregator, self.memory)
        await self.push(
            at + 0.4, InterimTranscriptionFrame(text[:2], "u", ""), self.stt, self.user_aggregator
        )
        vad_stop = VADUserStoppedSpeakingFrame(stop_secs=0.2)
        await self.push(at + 0.8, vad_stop, self.vad, self.stt)
        await self.push(at + 0.8, vad_stop, self.stt, self.user_aggregator, first_push=False)
        final = TranscriptionFrame(text, "u", "")
        await self.push(at + 0.85, final, self.stt, self.user_aggregator)
        await self.push(at + 0.85, final, self.user_aggregator, self.memory, first_push=False)

    async def turn_stopped(self, at: float) -> None:
        await self.push(at, UserStoppedSpeakingFrame(), self.user_aggregator, self.memory)

    async def context(
        self,
        at: float,
        role: str = "user",
        *,
        speculation: bool = False,
        upstream: bool = False,
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        messages = messages or [{"role": role, "content": "x"}]
        frame = LLMContextFrame(
            context=LLMContext(messages=cast(list[LLMContextMessage], messages)),
            speculation=speculation,
        )
        if upstream:
            await self.push(at, frame, self.tts, self.llm, direction=FrameDirection.UPSTREAM)
            return
        await self.push(at, frame, self.user_aggregator, self.memory)
        await self.push(at, frame, self.memory, self.llm, first_push=False)

    async def metric(self, at: float, metric: Any) -> None:
        await self.push(at, MetricsFrame(data=[metric]), self.llm, self.tts)

    async def generate(self, start: float, ttfb: float, total: float) -> None:
        """TTFB and processing metrics of a request whose processing began at ``start``."""
        await self.metric(start + ttfb, TTFBMetricsData(processor="llm", value=ttfb))
        await self.metric(start + total, ProcessingMetricsData(processor="llm", value=total))

    async def respond(self, at: float, *texts: str, end: bool = True) -> None:
        """A response passing the speculation gate: start, ``texts`` and, with ``end``, end."""
        await self.push(at, LLMFullResponseStartFrame(), self.llm, self.tts)
        for text in texts:
            await self.push(at, LLMTextFrame(text), self.llm, self.tts)
        if end:
            await self.respond_end(at)

    async def respond_end(self, at: float) -> None:
        await self.push(at, LLMFullResponseEndFrame(), self.llm, self.tts)

    async def bot_speaks(self, start: float, stop: float) -> None:
        await self.push(start, BotStartedSpeakingFrame(), self.output, self.tts)
        await self.push(stop, BotStoppedSpeakingFrame(), self.output, self.tts)


@pytest.fixture
def hops(monkeypatch: pytest.MonkeyPatch) -> tuple[Hops, SessionTrace]:
    clock = Clock()
    monkeypatch.setattr(trace_module, "time", clock)
    trace = SessionTrace()
    return Hops(TraceObserver(trace), clock), trace


def recorded(trace: SessionTrace) -> list[TraceEvent]:
    trace.subscribe(True)
    return trace.drain()


def requests(trace: SessionTrace) -> list[TraceEvent]:
    return [e for e in recorded(trace) if (e.track, e.kind) == ("llm", "request")]


async def test_plain_turn(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0)
    usage = LLMTokenUsage(
        prompt_tokens=3100, completion_tokens=40, total_tokens=3140, cache_read_input_tokens=2800
    )
    await h.metric(11.6, TTFBMetricsData(processor="llm", value=0.6))
    await h.metric(11.9, LLMUsageMetricsData(processor="llm", value=usage))
    await h.metric(12.0, ProcessingMetricsData(processor="llm", value=1.0))
    await h.bot_speaks(12.2, 14.0)

    events = recorded(trace)
    assert [(e.track, e.kind, e.start) for e in events] == [
        ("asr", "open", 10.0),
        ("turn", "user_started", 10.01),
        ("asr", "interim", 10.4),
        ("asr", "commit", 10.8),
        ("asr", "final", 10.85),
        ("turn", "user_stopped", 11.0),
        ("llm", "request", 11.0),
        ("output", "bot_started", 12.2),
        ("output", "bot_stopped", 14.0),
    ]
    assert events[0].turn is None
    assert {e.turn for e in events[1:]} == {1}
    assert events[2].attrs == {"num_chars": 2}
    assert events[3].attrs == {"vad_stop_secs": 0.2}
    assert events[6].end == 12.0
    assert events[6].attrs == {
        "purpose": "user",
        "outcome": "completed",
        "first_token_ms": 600.0,
        "prompt_tokens": 3100,
        "cached_tokens": 2800,
        "completion_tokens": 40,
    }
    # The bot finished its reply: later background events belong to no turn.
    assert trace.active_turn is None


async def test_speculation_released(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    await h.context(10.9, speculation=True)
    await h.generate(10.9, ttfb=0.3, total=0.8)
    await h.turn_stopped(12.1)
    # The gate held the whole response; it is recorded once the released response has passed.
    assert requests(trace) == []
    await h.respond(12.1, "今天晴。")

    [request] = requests(trace)
    assert request.attrs["purpose"] == "speculative"
    assert request.attrs["outcome"] == "released"
    assert (request.start, request.end) == (10.9, pytest.approx(11.7))
    # The first token, 0.3 s after the request started, came 0.9 s before the turn ended.
    assert request.attrs["first_token_ms"] == pytest.approx(300)


async def test_speculation_released_while_still_generating(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    await h.context(10.9, speculation=True)
    await h.turn_stopped(11.0)
    await h.respond(11.0, end=False)
    await h.generate(10.9, ttfb=0.3, total=0.8)

    [request] = requests(trace)
    assert request.attrs["outcome"] == "released"


async def test_speculation_delayed_past_the_turn_end_is_released(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    frame = LLMContextFrame(
        context=LLMContext(messages=[cast(LLMContextMessage, {"role": "user", "content": "x"})]),
        speculation=True,
    )
    # Memory recall holds the speculative context while the turn is confirmed.
    await h.push(10.9, frame, h.user_aggregator, h.memory)
    await h.turn_stopped(11.0)
    await h.push(11.1, frame, h.memory, h.llm, first_push=False)
    await h.respond(11.1, end=False)
    await h.generate(11.1, ttfb=0.4, total=0.9)

    [request] = requests(trace)
    assert (request.turn, request.start) == (1, 11.1)
    assert request.attrs["purpose"] == "speculative"
    assert request.attrs["outcome"] == "released"
    assert request.end == pytest.approx(12.0)


async def test_speculation_withdrawn(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    await h.context(10.9, speculation=True)
    await h.metric(11.2, TTFBMetricsData(processor="llm", value=0.3))
    await h.push(11.4, EagerEndOfTurnCancelFrame(), h.user_aggregator, h.memory)
    await h.turn_stopped(11.4)
    await h.context(11.4)
    # The withdrawn request's processing metric lands after the next request started.
    await h.metric(11.45, ProcessingMetricsData(processor="llm", value=0.55))
    await h.generate(11.4, ttfb=0.5, total=0.9)

    withdrawn, answered = requests(trace)
    assert withdrawn.attrs["purpose"] == "speculative"
    assert withdrawn.attrs["outcome"] == "withdrawn"
    assert (withdrawn.start, withdrawn.end) == (10.9, 11.4)
    assert answered.attrs["purpose"] == "user"
    assert answered.attrs["outcome"] == "completed"
    assert answered.attrs["first_token_ms"] == pytest.approx(500)
    assert answered.end == pytest.approx(12.3)


@pytest.mark.parametrize(
    "function_name", ["send_message", "create_job", "update_job", "get_job", "unregistered_tool"]
)
async def test_tool_turn(hops: tuple[Hops, SessionTrace], function_name: str):
    h, trace = hops
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0)
    await h.metric(11.8, TTFBMetricsData(processor="llm", value=0.8))
    call = {"function_name": function_name, "tool_call_id": "call-1", "arguments": {"goal": "x"}}
    await h.push(12.0, FunctionCallInProgressFrame(**call), h.llm, h.tts)
    await h.push(
        12.0,
        FunctionCallInProgressFrame(**call),
        h.llm,
        h.memory,
        direction=FrameDirection.UPSTREAM,
    )
    await h.metric(12.0, ProcessingMetricsData(processor="llm", value=1.0))
    await h.push(12.3, FunctionCallResultFrame(**call, result={"status": "accepted"}), h.llm, h.tts)
    await h.context(12.3, role="tool", upstream=True)
    await h.generate(12.3, ttfb=0.7, total=1.0)
    await h.bot_speaks(13.2, 15.0)

    events = recorded(trace)
    first, rerun = requests(trace)
    assert (first.attrs["purpose"], first.attrs["outcome"]) == ("user", "completed")
    assert (rerun.attrs["purpose"], rerun.attrs["outcome"]) == ("tool_rerun", "completed")
    assert rerun.turn == first.turn == 1
    [call_event] = [e for e in events if e.kind == "function_call"]
    assert (call_event.start, call_event.end) == (12.0, 12.3)
    assert call_event.attrs == {
        "function": "other" if function_name == "unregistered_tool" else function_name,
        "cancelled": False,
    }
    # No text of the goal or the result in any event.
    assert "x" not in str([e.to_dict() for e in events])


async def test_a_rerun_after_a_filler_is_a_tool_rerun(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0)
    await h.generate(11.0, ttfb=0.3, total=0.5)
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1"}]}
    # The filler spoken with the call is committed after the call's result.
    messages = [
        {"role": "user", "content": "x"},
        call,
        {"role": "tool", "tool_call_id": "call-1", "content": "x"},
        {"role": "assistant", "content": "x"},
    ]
    await h.context(12.0, upstream=True, messages=messages)
    await h.generate(12.0, ttfb=0.2, total=0.4)

    first, rerun = requests(trace)
    assert (first.attrs["purpose"], rerun.attrs["purpose"]) == ("user", "tool_rerun")


async def test_announcement_opens_its_own_turn(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0)
    await h.generate(11.0, ttfb=0.5, total=0.8)
    await h.bot_speaks(12.0, 13.0)
    await h.context(
        20.0,
        messages=[
            {"role": "user", "content": "Earlier request"},
            {"role": "developer", "content": "Report a background update"},
        ],
    )
    await h.generate(20.0, ttfb=0.5, total=0.7)
    await h.bot_speaks(20.8, 22.0)

    events = recorded(trace)
    [announcement] = [e for e in events if e.kind == "announcement"]
    assert (announcement.turn, announcement.start) == (2, 20.0)
    reply = requests(trace)[-1]
    assert (reply.turn, reply.attrs["purpose"]) == (2, "announcement")
    assert trace.active_turn is None


@pytest.mark.parametrize("with_speculation", [False, True], ids=["ordinary", "withdrawn"])
async def test_user_request_with_a_standing_note_stays_in_the_user_turn(
    hops: tuple[Hops, SessionTrace], with_speculation: bool
) -> None:
    h, trace = hops
    await h.user_turn(10.0, text="What comes next?")
    if with_speculation:
        await h.context(10.9, speculation=True)
        await h.push(10.95, EagerEndOfTurnCancelFrame(), h.user_aggregator, h.memory)
    await h.turn_stopped(11.0)
    await h.push(
        11.0,
        LLMContextUserTurnFrame(text="What comes next?", timestamp=""),
        h.user_aggregator,
        h.memory,
    )
    await h.context(
        11.0,
        messages=[
            {"role": "user", "content": "What comes next?"},
            {"role": "developer", "content": "The current item is number four."},
        ],
    )
    await h.generate(11.0, ttfb=0.2, total=0.4)

    reply = requests(trace)[-1]
    assert (reply.turn, reply.attrs["purpose"]) == (1, "user")
    assert not any(event.kind == "announcement" for event in recorded(trace))


async def test_announcement_after_an_unanswered_turn_opens_its_own(
    hops: tuple[Hops, SessionTrace],
):
    h, trace = hops
    # A cough: the turn ends without a transcript, so no LLM request and no bot speech.
    await h.push(10.0, UserStartedSpeakingFrame(), h.user_aggregator, h.memory)
    await h.turn_stopped(15.0)
    await h.context(30.0, role="developer")
    await h.generate(30.0, ttfb=0.5, total=0.7)
    await h.bot_speaks(30.8, 32.0)

    events = recorded(trace)
    [announcement] = [e for e in events if e.kind == "announcement"]
    assert (announcement.turn, announcement.start) == (2, 30.0)
    [reply] = requests(trace)
    assert (reply.turn, reply.attrs["purpose"]) == (2, "announcement")
    assert trace.active_turn is None


async def test_missing_cache_count_stays_none(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0)
    usage = LLMTokenUsage(prompt_tokens=3100, completion_tokens=40, total_tokens=3140)
    await h.metric(11.5, LLMUsageMetricsData(processor="llm", value=usage))
    await h.metric(11.6, ProcessingMetricsData(processor="llm", value=0.6))

    [request] = requests(trace)
    assert request.attrs["cached_tokens"] is None
    assert request.attrs["prompt_tokens"] == 3100
    # No TTFB metric: the first token is unknown, not 0.
    assert request.attrs["first_token_ms"] is None


async def test_barge_in_interrupts_the_reply_in_flight(hops: tuple[Hops, SessionTrace]):
    h, trace = hops
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0)
    await h.metric(11.5, TTFBMetricsData(processor="llm", value=0.5))
    await h.push(11.8, BotStartedSpeakingFrame(), h.output, h.tts)
    await h.user_turn(12.0)
    await h.push(12.05, BotStoppedSpeakingFrame(), h.output, h.tts)

    [request] = requests(trace)
    assert (request.turn, request.attrs["outcome"]) == (1, "interrupted")
    assert request.end == 12.01
    # The user is still speaking: the new turn stays open after the bot stops.
    assert trace.active_turn == 2
    # The bot's speech, stopped by the barge-in, stays in the turn it started in.
    [stopped] = [e for e in recorded(trace) if e.kind == "bot_stopped"]
    assert stopped.turn == 1


async def test_recorded_transcripts_carry_their_text_off_the_page(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    clock = Clock()
    monkeypatch.setattr(trace_module, "time", clock)
    recording = SessionRecording(
        tmp_path, "client:1", None, user_sample_rate=16000, bot_sample_rate=24000
    )
    trace = SessionTrace(sink=recording.event)
    h = Hops(TraceObserver(trace), clock)
    await h.user_turn(10.0, text="今天天气怎么样")
    await recording.close()

    lines = [
        json.loads(line) for line in (recording.directory / "events.jsonl").read_text().splitlines()
    ]
    texts = {
        (e["kind"], e["content"]["text"]) for e in lines if e["track"] == "asr" and e["content"]
    }
    assert texts == {("interim", "今天"), ("final", "今天天气怎么样")}
    pushed = json.dumps([e.to_dict() for e in recorded(trace)], ensure_ascii=False)
    assert "今天" not in pushed and "content" not in pushed


SinkEvents = list[tuple[TraceEvent, dict[str, Any] | None]]


@pytest.fixture
def recorded_hops(monkeypatch: pytest.MonkeyPatch) -> tuple[Hops, SessionTrace, SinkEvents]:
    """Hops into a recorded trace, with a service that sends developer messages as user ones."""
    clock = Clock()
    monkeypatch.setattr(trace_module, "time", clock)
    received: SinkEvents = []
    trace = SessionTrace(sink=lambda event, content: received.append((event, content)))
    llm = DeepSeekLLMService(
        api_key="sk-secret",
        settings=DeepSeekLLMService.Settings(model="chat-model", system_instruction="你是语音助手"),
    )
    return Hops(TraceObserver(trace), clock, llm), trace, received


def request_contents(received: SinkEvents) -> list[tuple[str | None, dict[str, Any] | None]]:
    return [
        (cast(str | None, e.attrs["outcome"]), content)
        for e, content in received
        if (e.track, e.kind) == ("llm", "request")
    ]


async def test_a_recorded_request_carries_what_was_sent_and_the_reply(
    recorded_hops: tuple[Hops, SessionTrace, SinkEvents],
):
    h, trace, received = recorded_hops
    await h.user_turn(10.0, text="明天去哪玩")
    await h.turn_stopped(11.0)
    history = [
        {"role": "developer", "content": "后台消息：任务已完成"},
        {"role": "user", "content": "[记忆] 用户喜欢云南\n\n明天去哪玩"},
    ]
    await h.context(11.0, messages=history)
    await h.respond(11.5, "去云南吧，", "那里很暖和。", end=False)
    await h.generate(11.0, ttfb=0.5, total=0.9)
    await h.respond_end(11.9)

    [(outcome, content)] = request_contents(received)
    assert outcome == "completed"
    assert content is not None
    sent = content["request"]
    assert sent["model"] == "chat-model"
    assert [(m["role"], m["content"]) for m in sent["messages"]] == [
        ("system", "你是语音助手"),
        # The service has no developer role, so the background message went as the user's.
        ("user", "后台消息：任务已完成"),
        ("user", "[记忆] 用户喜欢云南\n\n明天去哪玩"),
    ]
    assert "sk-secret" not in json.dumps(content, ensure_ascii=False)
    assert content["response"] == {"text": "去云南吧，那里很暖和。", "function_calls": []}
    pushed = json.dumps([e.to_dict() for e in recorded(trace)], ensure_ascii=False)
    assert "云南" not in pushed and "明天" not in pushed


async def test_a_recorded_delegation_carries_the_tool_call_and_the_tools(
    recorded_hops: tuple[Hops, SessionTrace, SinkEvents],
):
    h, _, received = recorded_hops
    await h.user_turn(10.0, text="做一份幻灯片")
    await h.turn_stopped(11.0)
    context = LLMContext(
        messages=[cast(LLMContextMessage, {"role": "user", "content": "做一份幻灯片"})],
        tools=ToolsSchema(standard_tools=[SEND_TOOL]),
    )
    await h.push(11.0, LLMContextFrame(context=context), h.memory, h.llm, first_push=False)
    await h.respond(11.8, end=False)
    call = FunctionCallFromLLM(
        function_name="send_message",
        tool_call_id="call-1",
        arguments={"goal": "做一份关于云南的幻灯片"},
        context=context,
    )
    await h.push(11.9, FunctionCallsStartedFrame(function_calls=[call]), h.llm, h.tts)
    await h.generate(11.0, ttfb=0.8, total=1.0)
    await h.respond_end(12.0)
    await h.context(12.3, role="tool", upstream=True)
    await h.respond(12.6, "好的，已经开始做了。", end=False)
    await h.generate(12.3, ttfb=0.3, total=0.5)

    (_, first), (_, rerun) = request_contents(received)
    assert first is not None and rerun is not None
    assert [tool["function"]["name"] for tool in first["request"]["tools"]] == ["send_message"]
    assert first["response"] == {
        "text": "",
        "function_calls": [
            {
                "id": "call-1",
                "function": "send_message",
                "arguments": {"goal": "做一份关于云南的幻灯片"},
            }
        ],
    }
    assert rerun["response"]["text"] == "好的，已经开始做了。"


async def test_a_withdrawn_speculation_records_its_request_without_a_response(
    recorded_hops: tuple[Hops, SessionTrace, SinkEvents],
):
    h, _, received = recorded_hops
    await h.user_turn(10.0)
    await h.context(10.9, speculation=True, messages=[{"role": "user", "content": "今天天气"}])
    await h.metric(11.2, TTFBMetricsData(processor="llm", value=0.3))
    # The gate drops the withdrawn response, so none of it passes.
    await h.push(11.4, EagerEndOfTurnCancelFrame(), h.user_aggregator, h.memory)
    await h.turn_stopped(11.4)
    await h.context(11.4, messages=[{"role": "user", "content": "今天天气怎么样"}])
    await h.respond(11.9, "今天晴。", end=False)
    await h.generate(11.4, ttfb=0.5, total=0.9)

    (withdrawn, speculative), (completed, answered) = request_contents(received)
    assert (withdrawn, completed) == ("withdrawn", "completed")
    assert speculative is not None and answered is not None
    assert speculative["request"]["messages"][-1]["content"] == "今天天气"
    assert "response" not in speculative
    assert answered["request"]["messages"][-1]["content"] == "今天天气怎么样"
    assert answered["response"]["text"] == "今天晴。"


async def test_a_released_speculation_gets_the_response_the_gate_held(
    recorded_hops: tuple[Hops, SessionTrace, SinkEvents],
):
    h, _, received = recorded_hops
    await h.user_turn(10.0)
    await h.context(10.9, speculation=True)
    await h.generate(10.9, ttfb=0.3, total=0.8)
    await h.turn_stopped(12.1)
    await h.respond(12.1, "今天晴。")
    await h.context(20.0, role="developer")
    await h.respond(20.3, "幻灯片做好了。", end=False)
    await h.generate(20.0, ttfb=0.3, total=0.5)

    (released, speculative), (_, announcement) = request_contents(received)
    assert released == "released"
    assert speculative is not None and announcement is not None
    assert speculative["response"]["text"] == "今天晴。"
    assert announcement["response"]["text"] == "幻灯片做好了。"


async def test_an_interrupted_reply_keeps_the_text_that_passed(
    recorded_hops: tuple[Hops, SessionTrace, SinkEvents],
):
    h, _, received = recorded_hops
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0)
    await h.respond(11.5, "今天晴，", end=False)
    await h.user_turn(12.0)

    [(outcome, content)] = request_contents(received)
    assert outcome == "interrupted"
    assert content is not None and content["response"]["text"] == "今天晴，"


async def test_an_unrecorded_trace_never_builds_the_request(
    hops: tuple[Hops, SessionTrace], monkeypatch: pytest.MonkeyPatch
):
    h, trace = hops

    async def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the request is built only for a recording")

    monkeypatch.setattr(h.llm.get_llm_adapter(), "get_llm_invocation_params", fail)
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0)
    await h.respond(11.5, "今天晴。", end=False)
    await h.generate(11.0, ttfb=0.5, total=0.6)

    [request] = requests(trace)
    assert request.attrs["outcome"] == "completed"


async def test_recorded_requests_reach_the_events_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    clock = Clock()
    monkeypatch.setattr(trace_module, "time", clock)
    recording = SessionRecording(
        tmp_path, "client:1", None, user_sample_rate=16000, bot_sample_rate=24000
    )
    h = Hops(TraceObserver(SessionTrace(sink=recording.event)), clock)
    await h.user_turn(10.0)
    await h.turn_stopped(11.0)
    await h.context(11.0, messages=[{"role": "user", "content": "今天天气怎么样"}])
    await h.respond(11.5, "今天晴。", end=False)
    await h.generate(11.0, ttfb=0.5, total=0.6)
    await recording.close()

    lines = [
        json.loads(line) for line in (recording.directory / "events.jsonl").read_text().splitlines()
    ]
    [request] = [e for e in lines if e["track"] == "llm"]
    assert request["content"]["request"]["messages"][-1] == {
        "role": "user",
        "content": "今天天气怎么样",
    }
    assert request["content"]["response"]["text"] == "今天晴。"
