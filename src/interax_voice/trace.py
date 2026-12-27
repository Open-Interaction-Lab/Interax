"""Per-session trace of what each component did, for the latency panel and the recording."""

import copy
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from openai import NotGiven
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EagerEndOfTurnCancelFrame,
    FunctionCallCancelFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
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
from pipecat.observers.base_observer import BaseObserver, FramePushed
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.llm_service import LLMService
from pipecat.services.openai.base_llm import BaseOpenAILLMService
from pipecat.services.settings import LLMSettings
from pipecat.services.stt_service import STTService
from pipecat.transports.base_input import BaseInputTransport
from pipecat.utils.types import assert_given

from interax_voice.transport import AudioSink

# RTVI server message type of the latency panel's trace batches.
TURN_DEBUG = "turn-debug"
MAX_TURNS = 20
MAX_EVENTS = 5000
# Slack when matching an LLM metric's implied start to its request, which the observer sees
# a moment after the frame is pushed.
METRIC_START_SLACK_S = 0.05

# Tool calls traced by name; any other is traced as "other".
TRACED_FUNCTIONS = (
    "send_message",
    "get_task",
    "cancel_task",
    "create_job",
    "update_job",
    "get_job",
    "web_search",
)

Attr = int | float | bool | str | None
# A string attribute's allowed values; None: the attribute is a number, a bool or None.
AttrSpec = dict[str, frozenset[str] | None]


# Every kind each track records, with the attributes it may carry. String attributes take
# only the listed values, so no event can carry what the user or the bot said.
TRACK_KINDS: dict[str, dict[str, AttrSpec]] = {
    "turn": {
        "user_started": {},
        "user_stopped": {},
        "announcement": {},
        "eot": {
            "scheme": frozenset({"smartturn", "voxturn"}),
            "fallback": None,
            "verdict": frozenset({"complete", "incomplete"}),
            "probability": None,
            "decision": frozenset({"end", "end_on_recheck", "wait_cap", "question_end", "hold"}),
            "hold_s": None,
            "recheck_ms": None,
        },
        "barge_in": {
            "scheme": frozenset({"lexicon", "voxturn"}),
            "fallback": None,
            "decision": frozenset({"interrupt", "backchannel"}),
            "rule": frozenset(
                {"backchannel", "backchannel_prefix", "stop_word", "chars", "voxturn"}
            ),
            "state": frozenset({"interrupt", "wait"}),
            "p_interrupt": None,
            "num_calls": None,
            "after_ms": None,
        },
    },
    "asr": {
        "open": {},
        "interim": {"num_chars": None},
        "commit": {"vad_stop_secs": None},
        "final": {"num_chars": None},
    },
    "voxturn": {
        "eot": {"ok": None, "p_eot": None},
        "recheck": {"ok": None, "p_eot": None},
        "barge": {
            "ok": None,
            "p_interrupt": None,
            "state4": frozenset({"complete", "incomplete", "backchannel", "wait"}),
            "invalid": None,
            "interrupts": None,
        },
    },
    "intent": {
        "request": {},
        "compact": {},
        "decision": {},
        "submit": {},
        "report": {},
        "archive": {},
        "failed": {},
    },
    "memory": {
        "recall": {
            "route": frozenset({"backchannel", "shallow", "deep"}),
            "outcome": frozenset({"ok", "timeout", "failed"}),
            "num_facts": None,
            "num_notes": None,
        },
        "write_queue": {},
        "write": {"outcome": frozenset({"stored", "failed"}), "num_stored": None},
    },
    "llm": {
        "request": {
            "purpose": frozenset({"user", "speculative", "tool_rerun", "announcement"}),
            "outcome": frozenset({"completed", "released", "withdrawn", "interrupted"}),
            "first_token_ms": None,
            "prompt_tokens": None,
            "cached_tokens": None,
            "completion_tokens": None,
        },
        "function_call": {
            "function": frozenset((*TRACED_FUNCTIONS, "other")),
            "cancelled": None,
        },
    },
    "tts": {
        "sentence": {
            "outcome": frozenset({"completed", "interrupted", "failed"}),
            "num_chars": None,
            "first_audio_ms": None,
            "audio_s": None,
        },
    },
    "output": {"bot_started": {}, "bot_stopped": {}},
    "search": {
        "query": {
            "outcome": frozenset({"ok", "empty", "timeout", "failed", "cancelled"}),
            "num_results": None,
        },
    },
    "delegation": {
        "submit": {"outcome": frozenset({"accepted", "failed", "unconfirmed"})},
        "status": {
            "outcome": frozenset({"changed", "failed"}),
            "num_done_items": None,
            "finished": None,
            "num_polls": None,
            "fetch_ms": None,
            "num_bytes": None,
        },
        "progress": {"num_notes": None},
        "announce": {
            "milestone": frozenset({"first_page", "completed", "failed"}),
            "num_milestones": None,
        },
    },
    "browser": {
        "playback_started": {"wait_ms": None},
        "underrun": {"count": None, "gap_ms": None, "lead_ms": None},
    },
}


@dataclass(frozen=True)
class TraceEvent:
    """One thing a component did; ``end`` is None for an instant.

    ``start`` and ``end`` are server ``time.time()`` seconds; ``turn`` is None for background
    activity outside every turn.
    """

    id: int
    turn: int | None
    track: str
    kind: str
    start: float
    end: float | None
    attrs: dict[str, Attr]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Takes each recorded event with its free-form content, in id order.
TraceSink = Callable[[TraceEvent, dict[str, Any] | None], None]


class SessionTrace:
    """A voice session's trace events, kept for the last ``max_turns`` turns.

    ``record`` may be called from any thread. Events are kept whether or not the page asks for
    them; while it does (``subscribe(True)``), ``drain`` returns those it has not had yet.
    With ``sink`` (the session's recording), every event also goes there with its ``content``;
    the kept and drained events never carry content, and without a sink it is dropped.
    """

    def __init__(
        self,
        max_turns: int = MAX_TURNS,
        max_events: int = MAX_EVENTS,
        sink: TraceSink | None = None,
    ):
        self.max_turns = max_turns
        self.max_events = max_events
        self._sink = sink
        self._lock = threading.Lock()
        self._events: deque[TraceEvent] = deque()
        self._next_id = 1
        # Id of the first event recorded in each kept turn.
        self._turn_first_ids: dict[int, int] = {}
        self._turn: int | None = None
        self._active = False
        self._subscribed = False
        self._sent_id = 0

    @property
    def recorded(self) -> bool:
        """Whether ``content`` passed to :meth:`record` is kept, so worth building."""
        return self._sink is not None

    @property
    def turn(self) -> int | None:
        """The latest turn, which events go to by default; None before the first."""
        return self._turn

    @property
    def active_turn(self) -> int | None:
        """The turn in progress, or None between turns."""
        with self._lock:
            return self._turn if self._active else None

    def open_turn(self) -> int:
        """Start the next turn and drop the turns beyond ``max_turns``."""
        with self._lock:
            self._turn = 1 if self._turn is None else self._turn + 1
            self._active = True
            self._turn_first_ids[self._turn] = self._next_id
            oldest = self._turn - self.max_turns + 1
            if oldest - 1 in self._turn_first_ids:
                first_id = self._turn_first_ids[oldest]
                self._turn_first_ids = {
                    t: i for t, i in self._turn_first_ids.items() if t >= oldest
                }
                self._events = deque(
                    e
                    for e in self._events
                    if (e.turn is None and e.id >= first_id) or (e.turn or 0) >= oldest
                )
            return self._turn

    def end_turn(self) -> None:
        """Mark the latest turn finished; later background events belong to no turn."""
        with self._lock:
            self._active = False

    def record(
        self,
        track: str,
        kind: str,
        start: float | None = None,
        end: float | None = None,
        *,
        turn: int | None | Literal["current"] = "current",
        content: dict[str, Any] | None = None,
        **attrs: Attr,
    ) -> TraceEvent:
        """Record an event; ``start`` defaults to now, ``turn`` to the latest turn.

        Attributes outside :data:`TRACK_KINDS` fail an assert. ``content`` (what was said, a
        full LLM request) goes only to the sink.
        """
        assert kind in TRACK_KINDS.get(track, {}), f"{track}.{kind}"
        spec = TRACK_KINDS[track][kind]
        for key, value in attrs.items():
            assert key in spec, f"{track}.{kind}.{key}"
            allowed = spec[key]
            if isinstance(value, str):
                assert allowed is not None and value in allowed, f"{track}.{kind}.{key}={value!r}"
            else:
                assert value is None or isinstance(value, (int, float)), f"{track}.{kind}.{key}"
        with self._lock:
            event = TraceEvent(
                id=self._next_id,
                turn=self._turn if turn == "current" else turn,
                track=track,
                kind=kind,
                start=time.time() if start is None else start,
                end=end,
                attrs=attrs,
            )
            self._next_id += 1
            self._events.append(event)
            while len(self._events) > self.max_events:
                self._events.popleft()
            if self._sink is not None:
                self._sink(event, content)
            return event

    def subscribe(self, on: bool) -> None:
        """Start or stop handing events to the page; starting hands every kept event again."""
        with self._lock:
            self._subscribed = on
            self._sent_id = 0

    def drain(self) -> list[TraceEvent]:
        """Events not yet handed out while subscribed; always empty while not."""
        with self._lock:
            if not self._subscribed:
                return []
            events = [e for e in self._events if e.id > self._sent_id]
            if events:
                self._sent_id = events[-1].id
            return events


@dataclass(eq=False)
class LLMRequest:
    """An LLM request the observer follows until its outcome is known.

    With the trace recorded, ``sent`` holds the model, messages and tools as sent, and
    ``text`` and ``calls`` the response that passed the speculation gate.
    """

    start: float
    purpose: str
    turn: int | None
    first_token_ms: float | None = None
    usage: LLMTokenUsage | None = None
    end: float | None = None
    outcome: str | None = None
    sent: dict[str, Any] | None = None
    text: list[str] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)
    # Released while the gate still held its response; recorded once that has passed.
    settled: bool = False


OBSERVED_FRAMES = (
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    LLMContextFrame,
    LLMContextUserTurnFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    LLMFullResponseEndFrame,
    FunctionCallsStartedFrame,
    MetricsFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    EagerEndOfTurnCancelFrame,
    InterruptionFrame,
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    FunctionCallCancelFrame,
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
)


class TraceObserver(BaseObserver):
    """Record the trace events the pipeline's frames show, and number the turns.

    A frame passes many processors, so each is counted at one hop: ASR frames as the STT
    service pushes them on, an ``LLMContextFrame`` as it reaches the LLM service, the rest on
    their first push downstream. A user turn runs from ``UserStartedSpeakingFrame`` until the
    bot stops speaking after it. A developer message can start an announcement turn when
    there is no committed user message still waiting for a response.

    An LLM request ends when its processing metric arrives; a speculative one is then
    ``released`` if the user turn ends before a withdrawal, ``withdrawn`` otherwise. A
    speculative context that reaches the LLM only after its turn ended (memory recall delayed
    it) is not held by the speculation gate, so it is ``released`` from the start. Its
    first-token time comes from the TTFB metric, which the speculation gate does not hold.

    With the trace recorded, each request's event carries what was sent (``content.request``,
    as the service's adapter builds it) and the response text and function calls that passed
    the speculation gate (``content.response``, absent when none did, as for a withdrawn
    speculation). Responses pass in the order of their requests, so each one belongs to the
    oldest request whose response has not started. A released speculative request whose
    response the gate was still holding is recorded once that response has passed.

    With ``user_audio``, the microphone audio goes there as the input transport pushes it on.
    """

    def __init__(self, trace: SessionTrace, user_audio: AudioSink | None = None, **kwargs: Any):
        super().__init__(**kwargs)
        self._trace = trace
        self._user_audio = user_audio
        self._user_speaking = False
        # The user turn ended since it last started, as the speculation gate tracks it.
        self._turn_ended = False
        # The aggregator committed text from this turn to the context.
        self._has_user_message = False
        # The current user turn led to a committed LLM request or bot speech.
        self._answered = False
        # Oldest first; a request leaves once its processing metric arrives.
        self._generating: list[LLMRequest] = []
        # A speculative request that finished generating while its turn was still open.
        self._held: LLMRequest | None = None
        # tool_call_id -> (start, turn) of each function call in progress.
        self._calls: dict[str, tuple[float, int | None]] = {}
        # A call's result asked for another inference that has not started yet.
        self._rerun_owed = False
        # The turn the bot's current speech started in.
        self._bot_turn: int | None = None
        # Requests whose response has not passed the speculation gate yet, oldest first.
        self._unanswered: list[LLMRequest] = []
        # The request whose response is passing now.
        self._responding: LLMRequest | None = None

    async def on_push_frame(self, data: FramePushed):
        frame = data.frame
        if isinstance(frame, InputAudioRawFrame):
            if self._user_audio is not None and isinstance(data.source, BaseInputTransport):
                self._user_audio.write(frame.audio, time.time())
            return
        if not isinstance(frame, OBSERVED_FRAMES):
            return
        now = time.time()
        if isinstance(frame, LLMContextFrame):
            # A tool result's rerun reaches the LLM upstream, from the assistant aggregator.
            service = data.destination
            if isinstance(service, LLMService):
                request = self.start_request(frame, now)
                if self._trace.recorded and isinstance(service, BaseOpenAILLMService):
                    settings = service.settings
                    assert isinstance(settings, LLMSettings)
                    params = await service.get_llm_adapter().get_llm_invocation_params(
                        frame.context,
                        system_instruction=assert_given(settings.system_instruction),
                        convert_developer_to_user=not service.supports_developer_role,
                    )
                    # Copied now: the context's messages may change before the outcome.
                    request.sent = copy.deepcopy(
                        {
                            "model": settings.model,
                            **{k: v for k, v in params.items() if not isinstance(v, NotGiven)},
                        }
                    )
            return
        if data.direction != FrameDirection.DOWNSTREAM:
            return
        if isinstance(data.source, LLMService) and data.first_push:
            if isinstance(frame, LLMFullResponseStartFrame):
                self._responding = self._unanswered.pop(0) if self._unanswered else None
                return
            if isinstance(frame, LLMFullResponseEndFrame):
                request, self._responding = self._responding, None
                if request is not None and request.settled:
                    self.record_request(request, request.outcome or "released", now)
                return
            if isinstance(frame, LLMTextFrame):
                if self._responding is not None and self._trace.recorded:
                    self._responding.text.append(frame.text)
                return
            if isinstance(frame, FunctionCallsStartedFrame):
                if self._responding is not None and self._trace.recorded:
                    self._responding.calls.extend(
                        {
                            "id": call.tool_call_id,
                            "function": call.function_name,
                            "arguments": copy.deepcopy(dict(call.arguments)),
                        }
                        for call in frame.function_calls
                    )
                return
        if isinstance(data.source, STTService):
            if isinstance(frame, VADUserStartedSpeakingFrame):
                self._trace.record("asr", "open", now)
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                self._trace.record("asr", "commit", now, vad_stop_secs=frame.stop_secs)
            elif isinstance(frame, InterimTranscriptionFrame):
                text = {"text": frame.text}
                self._trace.record("asr", "interim", now, content=text, num_chars=len(frame.text))
            elif isinstance(frame, TranscriptionFrame):
                text = {"text": frame.text}
                self._trace.record("asr", "final", now, content=text, num_chars=len(frame.text))
            return
        if not data.first_push:
            return
        if isinstance(frame, MetricsFrame):
            if isinstance(data.source, LLMService):
                self.handle_metrics(frame, now)
        elif isinstance(frame, UserStartedSpeakingFrame):
            # The user's turn runs the inference a result may still be owed.
            self._rerun_owed = False
            self._user_speaking = True
            self._turn_ended = False
            self._has_user_message = False
            self._answered = False
            self._trace.open_turn()
            self._trace.record("turn", "user_started", now)
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            self._turn_ended = True
            self._trace.record("turn", "user_stopped", now)
            self.settle_speculation("released", now)
        elif isinstance(frame, LLMContextUserTurnFrame):
            self._has_user_message = True
        elif isinstance(frame, EagerEndOfTurnCancelFrame):
            self.settle_speculation("withdrawn", now)
        elif isinstance(frame, InterruptionFrame):
            for request in self._generating:
                self.finish(request, "interrupted", now)
            self._generating = []
            self.settle_speculation("interrupted", now)
            # A released response cut short by the barge-in.
            for request in [self._responding, *self._unanswered]:
                if request is not None and request.settled:
                    self.record_request(request, request.outcome or "released", now)
            self._unanswered = []
            self._responding = None
        elif isinstance(frame, FunctionCallInProgressFrame):
            self._calls[frame.tool_call_id] = (now, self._trace.turn)
        elif isinstance(frame, (FunctionCallResultFrame, FunctionCallCancelFrame)):
            call = self._calls.pop(frame.tool_call_id, None)
            if call is not None:
                start, turn = call
                # As the assistant aggregator decides; explicit run_llm wins.
                if isinstance(frame, FunctionCallCancelFrame):
                    rerun = frame.run_llm
                elif frame.properties is not None and frame.properties.run_llm is not None:
                    rerun = frame.properties.run_llm
                else:
                    rerun = bool(frame.result)
                self._rerun_owed = self._rerun_owed or rerun
                self._trace.record(
                    "llm",
                    "function_call",
                    start,
                    now,
                    turn=turn,
                    function=frame.function_name
                    if frame.function_name in TRACED_FUNCTIONS
                    else "other",
                    cancelled=isinstance(frame, FunctionCallCancelFrame),
                )
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._answered = True
            self._bot_turn = self._trace.turn
            self._trace.record("output", "bot_started", now)
        elif isinstance(frame, BotStoppedSpeakingFrame):
            # A barge-in stops the bot after the turn it opens has started.
            self._trace.record("output", "bot_stopped", now, turn=self._bot_turn)
            if not self._user_speaking:
                self._trace.end_turn()

    def start_request(self, frame: LLMContextFrame, now: float) -> LLMRequest:
        # Past the bot's spoken text: a tool call's filler is committed after its result. A
        # background note may also follow the result, so an owed rerun is told by the result.
        last = next(
            (
                m
                for m in reversed(frame.context.messages)
                if not (
                    isinstance(m, dict) and m.get("role") == "assistant" and not m.get("tool_calls")
                )
            ),
            None,
        )
        role = last.get("role") if isinstance(last, dict) else None
        unanswered_user = self._has_user_message and not self._answered
        if frame.speculation:
            purpose = "speculative"
        elif self._rerun_owed or role == "tool":
            purpose = "tool_rerun"
            self._rerun_owed = False
        elif role == "developer" and not unanswered_user:
            purpose = "announcement"
            # A user turn the bot never answered (a cough, an empty transcript) never ends.
            unanswered = self._turn_ended and not self._answered
            if self._trace.active_turn is None or unanswered:
                self._trace.open_turn()
                self._trace.record("turn", "announcement", now)
        else:
            purpose = "user"
        self._answered |= not frame.speculation or self._turn_ended
        request = LLMRequest(start=now, purpose=purpose, turn=self._trace.turn)
        if frame.speculation and self._turn_ended:
            request.outcome = "released"
        self._generating.append(request)
        self._unanswered.append(request)
        return request

    def handle_metrics(self, frame: MetricsFrame, now: float):
        for metric in frame.data:
            if isinstance(metric, LLMUsageMetricsData):
                if self._generating:
                    self._generating[0].usage = metric.value
            elif isinstance(metric, (TTFBMetricsData, ProcessingMetricsData)):
                # A metric a withdrawal or interruption cut short matches no request.
                started = now - metric.value + METRIC_START_SLACK_S
                request = next((r for r in self._generating if r.start <= started), None)
                if request is None:
                    continue
                if isinstance(metric, TTFBMetricsData):
                    request.first_token_ms = request.first_token_ms or metric.value * 1000
                    continue
                self._generating.remove(request)
                request.end = now
                if request.purpose == "speculative" and request.outcome is None:
                    self._held = request
                else:
                    self.finish(request, request.outcome or "completed", now)

    def settle_speculation(self, outcome: str, now: float):
        """Give the speculative request its outcome, recording it if it is done generating."""
        if self._held is not None:
            self._answered |= outcome == "released"
            self.finish(self._held, outcome, now)
            self._held = None
        for request in self._generating:
            if request.purpose == "speculative" and request.outcome is None:
                if outcome == "released":
                    self._answered = True
                    request.outcome = outcome
                else:
                    self._generating.remove(request)
                    self.finish(request, outcome, now)
                return

    def finish(self, request: LLMRequest, outcome: str, now: float):
        if outcome == "released" and request in self._unanswered:
            request.outcome, request.end, request.settled = outcome, request.end or now, True
            return
        self.record_request(request, outcome, now)

    def record_request(self, request: LLMRequest, outcome: str, now: float):
        content = None
        if request in self._unanswered:
            self._unanswered.remove(request)
            if self._trace.recorded:
                content = {"request": request.sent}
        elif self._trace.recorded:
            response = {"text": "".join(request.text), "function_calls": request.calls}
            content = {"request": request.sent, "response": response}
        usage = request.usage
        self._trace.record(
            "llm",
            "request",
            request.start,
            request.end or now,
            turn=request.turn,
            purpose=request.purpose,
            outcome=outcome,
            first_token_ms=request.first_token_ms,
            prompt_tokens=usage.prompt_tokens if usage else None,
            cached_tokens=usage.cache_read_input_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            content=content,
        )
