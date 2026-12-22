import asyncio
import math
from typing import Any, cast

import pytest

pytest.importorskip("pipecat")

from loguru import logger
from pipecat.audio.turn.base_turn_analyzer import (
    BaseTurnAnalyzer,
    BaseTurnParams,
    EndOfTurnState,
)
from pipecat.clocks.system_clock import SystemClock
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EagerEndOfTurnCancelFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    STTMetadataFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import MetricsData, TurnMetricsData
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMUserAggregator,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.turns.types import ProcessFrameResult
from pipecat.turns.user_stop import (
    SpeechTimeoutUserTurnStopStrategy,
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_stop.base_user_turn_stop_strategy import UserTurnStoppedParams
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.utils.asyncio.task_manager import TaskManager

from interax_voice.trace import SessionTrace, TraceEvent
from interax_voice.turn import (
    LEXICAL_COMPLETE_HOLD_S,
    LEXICAL_UNFINISHED_EXTRA_S,
    ChineseCharsUserTurnStartStrategy,
    ChineseTurnStopStrategy,
    ends_as_question,
    is_unfinished,
)
from interax_voice.voxturn import VoxTurnStopStrategy

SPEECH_TIMEOUT = 0.1


class TurnEvents:
    """Counts the turn starts and aggregation resets a strategy emits."""

    def __init__(self, strategy: ChineseCharsUserTurnStartStrategy):
        self.started = 0
        self.resets = 0

        @strategy.event_handler("on_user_turn_started")
        async def on_user_turn_started(strategy, params):
            self.started += 1

        @strategy.event_handler("on_reset_aggregation")
        async def on_reset_aggregation(strategy):
            self.resets += 1


def final(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text=text, user_id="user", timestamp="now", finalized=True)


def interim(text: str) -> InterimTranscriptionFrame:
    return InterimTranscriptionFrame(text=text, user_id="user", timestamp="now")


async def test_vad_start_while_bot_idle_starts_immediately():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    result = await strategy.process_frame(VADUserStartedSpeakingFrame())

    assert result == ProcessFrameResult.STOP
    assert events.started == 1


async def test_vad_start_while_bot_speaking_waits_for_transcript():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    result = await strategy.process_frame(VADUserStartedSpeakingFrame())

    assert result == ProcessFrameResult.CONTINUE
    assert events.started == 0


async def test_filler_while_bot_speaking_does_not_start():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(interim("嗯"))
    await strategy.process_frame(final("嗯。"))

    assert events.started == 0
    assert events.resets == 2


async def test_short_phrase_while_bot_speaking_starts():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    result = await strategy.process_frame(final("等一下"))

    assert result == ProcessFrameResult.STOP
    assert events.started == 1


async def test_interim_replacements_are_counted_individually():
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=3)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(interim("等"))
    await strategy.process_frame(interim("等一"))
    # A revision that drops characters does not accumulate earlier interims.
    await strategy.process_frame(interim("嗯"))
    assert events.started == 0

    await strategy.process_frame(interim("等一下"))
    assert events.started == 1


@pytest.mark.parametrize("frame_type", [interim, final])
@pytest.mark.parametrize(
    "text",
    [
        "嗯嗯",
        "啊哦，呃……",
        "  ！？",
        "对对对",
        "嗯，好好",
        "好的",
        "是的",
        "没错",
        "可以",
        "明白了",
        "知道了",
        "哦这样啊",
        "哦这样啊，明白了",
        "原来如此",
        "确实确实",
        "嗯嗯也是",
        "好吧好吧",
        "对对对没错",
        "不错不错",
        "可不是嘛",
        "没问题",
        "有道理",
        "你说得对",
        "那倒是",
        "我明白了",
    ],
)
async def test_backchannel_while_bot_speaking_does_not_start(frame_type, text: str):
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=2)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    result = await strategy.process_frame(frame_type(text))

    assert result == ProcessFrameResult.CONTINUE
    assert events.started == 0
    assert events.resets == 1


@pytest.mark.parametrize("min_chars", [2, 4])
@pytest.mark.parametrize(
    "text",
    "停 停。 不 等一下 等等 不对 不是 暂停 别说了 打住 换一个 安静 闭嘴".split(),
)
async def test_stop_word_while_bot_speaking_starts_at_once(min_chars: int, text: str):
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=min_chars)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    result = await strategy.process_frame(final(text))

    assert result == ProcessFrameResult.STOP
    assert events.started == 1


@pytest.mark.parametrize("text", ["停", "不行", "不对"])
async def test_interim_stop_word_starts_at_once(text: str):
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=4)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    result = await strategy.process_frame(interim(text))

    assert result == ProcessFrameResult.STOP
    assert events.started == 1


@pytest.mark.parametrize("text", ["不", "我不", "那不"])
async def test_interim_stop_word_that_may_become_a_backchannel_waits(text: str):
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=2)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    result = await strategy.process_frame(interim(text))

    assert result == ProcessFrameResult.CONTINUE
    assert events.started == 0


@pytest.mark.parametrize(
    ("text", "starts"),
    [("对" * 12, False), ("对" * 13, False), ("好的" * 20, False), ("对" * 30 + "红色", True)],
)
async def test_long_backchannel_while_bot_speaking_does_not_start(text: str, starts: bool):
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=2)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(final(text))

    assert (events.started == 1) is starts


@pytest.mark.parametrize(
    ("text", "min_chars", "starts"),
    [
        ("好的，那用蓝色吧", 2, True),
        ("对，但是我想问一下", 2, True),
        ("红色", 2, True),
        ("红色", 3, False),
        ("嗯红", 2, False),
        ("你先停一下我有个问题", 20, True),
        ("hello world", 2, True),
        ("OK", 2, False),
        ("停 stop", 2, True),
    ],
)
async def test_other_transcripts_while_bot_speaking_follow_the_char_gate(
    text: str, min_chars: int, starts: bool
):
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=min_chars)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(final(text))

    assert (events.started == 1) is starts
    assert events.resets == (0 if starts else 1)


@pytest.mark.parametrize(
    ("first", "then", "starts"),
    [
        ("原来", final("原来如此。"), False),
        ("原来", interim("原来你说的是上海"), True),
        ("不", final("不错。"), False),
        ("不", final("不。"), True),
        ("没问", final("没问题。"), False),
    ],
)
async def test_interim_backchannel_prefix_waits_for_the_next_transcript(
    first: str, then: TranscriptionFrame | InterimTranscriptionFrame, starts: bool
):
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=2)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(interim(first))
    assert events.started == 0

    await strategy.process_frame(then)
    assert (events.started == 1) is starts


async def test_final_backchannel_prefix_follows_the_char_gate():
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=2)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    result = await strategy.process_frame(final("原来。"))

    assert result == ProcessFrameResult.STOP
    assert events.started == 1


async def test_barge_in_rule_is_logged_at_debug():
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="DEBUG")
    try:
        strategy = ChineseCharsUserTurnStartStrategy(min_chars=2)
        await strategy.process_frame(BotStartedSpeakingFrame())
        for frame in [interim("原来"), final("好的。"), final("红。"), final("停。")]:
            await strategy.process_frame(frame)
    finally:
        logger.remove(sink)

    rules = [line.rsplit(": ", 1)[1].strip() for line in lines if "bot speaking" in line]
    assert rules == ["backchannel prefix", "backchannel", "chars 1 (min 2)", "stop word"]


async def test_barge_in_decision_is_logged_once_per_utterance_at_info():
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=4)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(interim("好的"))
        await strategy.process_frame(VADUserStoppedSpeakingFrame())
        await strategy.process_frame(final("好的。"))
        await strategy.process_frame(VADUserStartedSpeakingFrame())
        await strategy.process_frame(interim("等一下"))
    finally:
        logger.remove(sink)

    verdicts = [line for line in lines if "barge-in verdict" in line]
    assert len(verdicts) == 2
    assert "backchannel (lexicon, backchannel) after" in verdicts[0]
    assert "interrupt (lexicon, stop word) after" in verdicts[1]
    assert " ms" in verdicts[1]
    assert not any(text in line for line in verdicts for text in ("好的", "等一下"))


@pytest.mark.parametrize("frame_type", [interim, final])
@pytest.mark.parametrize("text", ["嗯", "好的", "原来"])
async def test_any_transcript_while_bot_idle_starts(frame_type, text: str):
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(BotStoppedSpeakingFrame())
    await strategy.process_frame(frame_type(text))

    assert events.started == 1
    assert events.resets == 0


async def test_no_gating_during_user_turn():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.handle_user_turn_started()
    await strategy.process_frame(final("嗯"))
    assert events.started == 0
    assert events.resets == 0

    await strategy.handle_user_turn_stopped()
    await strategy.process_frame(final("嗯"))
    assert events.resets == 1


async def test_backchannel_finalized_after_bot_stops_does_not_start():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(interim("对对"))
    await strategy.process_frame(BotStoppedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame())
    await asyncio.sleep(0.15)
    result = await strategy.process_frame(final("对对对。"))

    assert result == ProcessFrameResult.CONTINUE
    assert events.started == 0
    assert events.resets == 2
    # The latch is released: the next answer while the bot is idle starts a turn.
    await strategy.process_frame(final("好。"))
    assert events.started == 1


async def test_backchannel_phrase_finalized_after_bot_stops_does_not_start():
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=2)
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(interim("明白"))
    await strategy.process_frame(BotStoppedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame())
    result = await strategy.process_frame(final("明白了。"))

    assert result == ProcessFrameResult.CONTINUE
    assert events.started == 0
    await strategy.process_frame(final("好的。"))
    assert events.started == 1


async def test_answer_after_bot_stops_starts():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(BotStoppedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    assert events.started == 1


async def test_phrase_during_latch_starts_and_releases_it():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(BotStoppedSpeakingFrame())
    result = await strategy.process_frame(interim("等一下"))
    assert result == ProcessFrameResult.STOP
    assert events.started == 1

    # As the user turn controller does around the turn.
    await strategy.handle_user_turn_started()
    await strategy.handle_user_turn_stopped()
    await strategy.process_frame(interim("嗯"))
    assert events.started == 2


async def test_bot_speaking_again_releases_the_latch():
    strategy = ChineseCharsUserTurnStartStrategy()
    events = TurnEvents(strategy)

    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(BotStoppedSpeakingFrame())
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(BotStoppedSpeakingFrame())
    await strategy.process_frame(interim("嗯"))
    assert events.started == 1


@pytest.mark.parametrize(
    "word", ["Pause.", "stop", "skip!", "Repeat。", "resume", "continue", "next", "back"]
)
async def test_single_control_word_interrupts_while_speaking(word: str):
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=2)
    events = TurnEvents(strategy)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame())
    await strategy.process_frame(final(word))
    assert events.started == 1


def test_rejects_non_positive_min_chars():
    with pytest.raises(ValueError):
        ChineseCharsUserTurnStartStrategy(min_chars=0)


async def test_aggregator_drops_backchannel_and_interrupts_on_phrase():
    context = LLMContext()
    aggregator = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[ChineseCharsUserTurnStartStrategy(min_chars=2)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=SPEECH_TIMEOUT)],
            ),
        ),
    )
    turns: list[str] = []

    @aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        turns.append(message.content)

    # Sleeps keep system frames (VAD, bot speaking) ordered with transcripts and let the
    # interruption settle before the final transcript arrives.
    frames_to_send = [
        BotStartedSpeakingFrame(),
        VADUserStartedSpeakingFrame(),
        interim("嗯"),
        final("嗯。"),
        SleepFrame(),
        VADUserStoppedSpeakingFrame(),
        SleepFrame(sleep=SPEECH_TIMEOUT + 0.1),
        VADUserStartedSpeakingFrame(),
        interim("等"),
        interim("等一下"),
        SleepFrame(),
        final("等一下。"),
        SleepFrame(),
        VADUserStoppedSpeakingFrame(),
        BotStoppedSpeakingFrame(),
        SleepFrame(sleep=SPEECH_TIMEOUT + 0.1),
    ]
    down_frames, _ = await run_test(Pipeline([aggregator]), frames_to_send=frames_to_send)

    assert sum(isinstance(frame, InterruptionFrame) for frame in down_frames) == 1
    assert turns == ["等一下。"]


async def test_aggregator_keeps_a_backchannel_followed_by_a_request():
    context = LLMContext()
    aggregator = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[ChineseCharsUserTurnStartStrategy(min_chars=2)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=SPEECH_TIMEOUT)],
            ),
        ),
    )
    turns: list[str] = []

    @aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        turns.append(message.content)

    frames_to_send = [
        BotStartedSpeakingFrame(),
        VADUserStartedSpeakingFrame(),
        interim("好的"),
        final("好的。"),
        SleepFrame(),
        VADUserStoppedSpeakingFrame(),
        SleepFrame(sleep=SPEECH_TIMEOUT + 0.1),
        VADUserStartedSpeakingFrame(),
        interim("好的"),
        interim("好的那用"),
        SleepFrame(),
        final("好的，那用蓝色吧。"),
        SleepFrame(),
        VADUserStoppedSpeakingFrame(),
        BotStoppedSpeakingFrame(),
        SleepFrame(sleep=SPEECH_TIMEOUT + 0.1),
    ]
    down_frames, _ = await run_test(Pipeline([aggregator]), frames_to_send=frames_to_send)

    assert sum(isinstance(frame, InterruptionFrame) for frame in down_frames) == 1
    assert turns == ["好的，那用蓝色吧。"]


async def test_aggregator_ignores_backchannel_finalized_after_bot_stops():
    context = LLMContext()
    aggregator = LLMUserAggregator(
        context,
        params=LLMUserAggregatorParams(
            user_turn_strategies=UserTurnStrategies(
                start=[ChineseCharsUserTurnStartStrategy(min_chars=2)],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=SPEECH_TIMEOUT)],
            ),
        ),
    )
    turns: list[str] = []

    @aggregator.event_handler("on_user_turn_stopped")
    async def on_user_turn_stopped(aggregator, strategy, message):
        turns.append(message.content)

    frames_to_send = [
        BotStartedSpeakingFrame(),
        VADUserStartedSpeakingFrame(),
        interim("对对"),
        SleepFrame(),
        BotStoppedSpeakingFrame(),
        VADUserStoppedSpeakingFrame(),
        SleepFrame(sleep=0.15),
        final("对对对。"),
        SleepFrame(sleep=SPEECH_TIMEOUT + 0.2),
    ]
    down_frames, _ = await run_test(Pipeline([aggregator]), frames_to_send=frames_to_send)

    assert not any(isinstance(frame, InterruptionFrame) for frame in down_frames)
    assert turns == []


@pytest.mark.parametrize(
    "text",
    [
        "然后。",
        "但是",
        "我想",
        "因为这个",
        "帮我查一下明天的天气，然后。",
        "我觉得吧",
        "我想问一下",
        "我",
        "我也觉得",
        "那个",
        "嗯，那个",
        "订个闹钟。那个",
        "I think",
    ],
)
def test_unfinished_endings(text: str):
    assert is_unfinished(text)


@pytest.mark.parametrize(
    "text",
    [
        "今天天气怎么样。",
        "帮我做一个介绍北京的幻灯片",
        "好的",
        "嗯，可以",
        "然后呢？",
        "我不想",
        "这是我的梦想。",
        "你觉得",
        "",
        "。",
        # Short answers that end in a complement verb or a demonstrative.
        "要。",
        "需要。",
        "想。",
        "我想想。",
        "我也要。",
        "选这个。",
        "我要那个。",
        "就是这个。",
        "你怎么看这个",
        "I think so.",
    ],
)
def test_finished_endings(text: str):
    assert not is_unfinished(text)


# A step well inside every timer the stop strategy sets; on the virtual clock timers end
# exactly on time.
TICK = 0.01


@pytest.mark.parametrize(
    ("text", "question"),
    [
        ("你改好了吗。", True),
        ("今天几号？", True),
        ("是这个吧", True),
        ("你呢? ", True),
        ("我改好了。", False),
        ("帮我做一个幻灯片", False),
        ("吗啡是什么。", False),
    ],
)
def test_ends_as_question(text: str, question: bool):
    assert ends_as_question(text) is question


class FakeTurnAnalyzer(BaseTurnAnalyzer):
    """Turn analyzer with a set verdict; ``cap_reached`` ends the turn on the next audio.

    With ``probability`` it reports that probability of a complete turn, as SmartTurn does.
    """

    def __init__(self, complete: bool, probability: float | None = None, model: str | None = None):
        super().__init__()
        self.complete = complete
        self.probability = probability
        # The model the verdict's metrics name, as VoxTurnAnalyzer reports it.
        self.model = model
        self.cap_reached = False

    @property
    def speech_triggered(self) -> bool:
        return False

    @property
    def params(self) -> BaseTurnParams:
        return BaseTurnParams()

    def append_audio(self, buffer: bytes, is_speech: bool) -> EndOfTurnState:
        if self.cap_reached:
            self.cap_reached = False
            return EndOfTurnState.COMPLETE
        return EndOfTurnState.INCOMPLETE

    async def analyze_end_of_turn(self) -> tuple[EndOfTurnState, MetricsData | None]:
        state = EndOfTurnState.COMPLETE if self.complete else EndOfTurnState.INCOMPLETE
        if self.probability is None:
            return state, None
        return state, TurnMetricsData(
            processor="fake",
            model=self.model,
            is_complete=self.complete,
            probability=self.probability,
            e2e_processing_time_ms=1.0,
        )

    def clear(self):
        pass


def use_virtual_clock() -> None:
    """Make the running loop jump to its next timer instead of waiting for it.

    Sleeps and timeouts then take no real time and end exactly on schedule. The loop is the
    test's own, so the change ends with the test.
    """
    loop = asyncio.get_running_loop()
    now = loop.time()
    # No public hook exists: patch the loop's clock and its selector's wait.
    selector = cast(Any, loop)._selector
    select = selector.select

    def jump(timeout: float | None) -> list[Any]:
        nonlocal now
        if timeout is None:
            return select(None)
        events = select(0)
        if not events:
            # Advance beyond the deadline even when uptime exceeds clock precision.
            now = math.nextafter(now + timeout, math.inf)
        return events

    cast(Any, loop).time = lambda: now
    selector.select = jump


class StopEvents:
    """Records the stop strategy's events in order, and when and on what text the turn stopped.

    A stop resets the strategy for the next turn, as the user turn controller does.
    """

    def __init__(self, strategy: ChineseTurnStopStrategy):
        self.events: list[str] = []
        self.stopped_at: float | None = None
        self.stopped_text: str | None = None

        @strategy.event_handler("on_user_turn_inference_triggered")
        async def on_inference_triggered(strategy, speculation):
            self.events.append(f"speculate {speculation.text}" if speculation else "infer")

        @strategy.event_handler("on_user_turn_speculation_cancelled")
        async def on_speculation_cancelled(strategy):
            self.events.append("cancel")

        @strategy.event_handler("on_user_turn_stopped")
        async def on_user_turn_stopped(strategy, params: UserTurnStoppedParams):
            self.events.append("confirm" if params.confirms_speculation else "stop")
            self.stopped_at = asyncio.get_running_loop().time()
            self.stopped_text = strategy._turn_text
            await strategy.handle_user_turn_stopped()

    @property
    def num_stops(self) -> int:
        return sum(event in ("stop", "confirm") for event in self.events)


async def stop_strategy(
    complete: bool,
    probability: float | None = None,
    model: str | None = None,
    strategy_type: type[ChineseTurnStopStrategy] = ChineseTurnStopStrategy,
    **kwargs: Any,
) -> tuple[ChineseTurnStopStrategy, FakeTurnAnalyzer, StopEvents]:
    """A stop strategy set up inside an open user turn, on the virtual clock."""
    use_virtual_clock()
    analyzer = FakeTurnAnalyzer(complete, probability, model)
    strategy = strategy_type(turn_analyzer=analyzer, **kwargs)
    # The worker is only stored, never used by the strategy.
    await strategy.setup(
        FrameProcessorSetup(
            clock=SystemClock(), task_manager=TaskManager(), pipeline_worker=cast(Any, None)
        )
    )
    await strategy.handle_user_turn_started()
    return strategy, analyzer, StopEvents(strategy)


async def no_recheck() -> TurnMetricsData | None:
    return None


# A VoxTurn stop strategy that never rechecks.
VOXTURN: dict[str, Any] = {"strategy_type": VoxTurnStopStrategy, "recheck": no_recheck}


async def utter(strategy: ChineseTurnStopStrategy, text: str) -> float:
    """Speak, fall silent, then deliver the final transcript; returns when it arrived."""
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await strategy.process_frame(final(text))
    return asyncio.get_running_loop().time()


async def test_incomplete_verdict_on_complete_text_ends_after_hold():
    strategy, _, events = await stop_strategy(complete=False)
    final_at = await utter(strategy, "今天天气怎么样。")

    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S - TICK)
    assert events.num_stops == 0
    await asyncio.sleep(2 * TICK)
    assert events.events == ["infer", "stop"]
    assert events.stopped_at is not None
    assert events.stopped_at - final_at == pytest.approx(LEXICAL_COMPLETE_HOLD_S)


async def test_speech_during_hold_keeps_the_turn_open():
    strategy, _, events = await stop_strategy(complete=False)
    await utter(strategy, "今天天气怎么样。")

    await asyncio.sleep(0.4)
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S)
    assert events.num_stops == 0


async def test_incomplete_verdict_on_unfinished_text_waits_for_the_cap():
    strategy, analyzer, events = await stop_strategy(complete=False)
    await utter(strategy, "我想")

    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.num_stops == 0
    analyzer.cap_reached = True
    await strategy.process_frame(InputAudioRawFrame(bytes(640), 16000, 1))
    assert events.events == ["infer", "stop"]


async def test_complete_verdict_on_unfinished_text_waits_longer():
    strategy, _, events = await stop_strategy(complete=True)
    final_at = await utter(strategy, "帮我查一下明天的天气，然后。")

    await asyncio.sleep(LEXICAL_UNFINISHED_EXTRA_S - TICK)
    assert events.num_stops == 0
    await asyncio.sleep(2 * TICK)
    assert events.events == ["infer", "stop"]
    assert events.stopped_at is not None
    assert events.stopped_at - final_at == pytest.approx(LEXICAL_UNFINISHED_EXTRA_S)


async def test_continuing_after_unfinished_text_joins_one_turn():
    strategy, _, events = await stop_strategy(complete=True)
    await utter(strategy, "帮我查一下明天的天气，然后。")

    await asyncio.sleep(0.5)
    await utter(strategy, "再订个闹钟。")
    assert events.events == ["infer", "stop"]
    assert events.stopped_text == "帮我查一下明天的天气，然后。再订个闹钟。"
    await asyncio.sleep(LEXICAL_UNFINISHED_EXTRA_S)
    assert events.num_stops == 1


async def test_complete_verdict_on_complete_text_ends_at_once():
    strategy, _, events = await stop_strategy(complete=True)
    await utter(strategy, "今天天气怎么样。")
    assert events.events == ["infer", "stop"]


async def test_turn_without_final_transcript_ends_on_stt_timeout():
    strategy, _, events = await stop_strategy(complete=True)
    await strategy.process_frame(STTMetadataFrame(service_name="stt", ttfs_p99_latency=0.5))
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await strategy.process_frame(
        TranscriptionFrame(text="我想", user_id="user", timestamp="now", finalized=False)
    )

    await asyncio.sleep(0.1)
    assert events.num_stops == 0
    await asyncio.sleep(0.4)
    assert events.events == ["infer", "stop"]


async def test_incomplete_verdict_speculates_on_the_turn_text():
    strategy, _, events = await stop_strategy(complete=False, speculative_reply=True)
    await utter(strategy, "今天天气怎么样。")
    assert events.events == ["speculate 今天天气怎么样。"]


async def test_speaking_again_cancels_the_speculation():
    strategy, _, events = await stop_strategy(complete=False, speculative_reply=True)
    await utter(strategy, "今天天气怎么样。")
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    assert events.events == ["speculate 今天天气怎么样。", "cancel"]


async def test_unchanged_text_confirms_the_speculation():
    strategy, _, events = await stop_strategy(complete=False, speculative_reply=True)
    await utter(strategy, "今天天气怎么样。")
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.events == ["speculate 今天天气怎么样。", "confirm"]


async def test_changed_text_cancels_then_ends_normally():
    strategy, analyzer, events = await stop_strategy(complete=False, speculative_reply=True)
    await utter(strategy, "我想")
    # A late segment without a new VAD start changes the turn text.
    await strategy.process_frame(final("订个闹钟。"))
    analyzer.cap_reached = True
    await strategy.process_frame(InputAudioRawFrame(bytes(640), 16000, 1))
    assert events.events == ["speculate 我想", "cancel", "infer", "stop"]


async def test_tool_call_withdrawal_ends_the_turn_normally():
    strategy, _, events = await stop_strategy(complete=False, speculative_reply=True)
    await utter(strategy, "帮我做两页幻灯片。")
    # The LLM service withdrew the speculative reply because it wanted to call a tool.
    await strategy.process_frame(EagerEndOfTurnCancelFrame())
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.events == ["speculate 帮我做两页幻灯片。", "infer", "stop"]


async def test_withdrawn_speculation_is_not_restarted_on_the_same_text():
    strategy, _, events = await stop_strategy(complete=False, speculative_reply=True)
    await strategy.process_frame(STTMetadataFrame(service_name="stt", ttfs_p99_latency=0.3))
    await utter(strategy, "帮我订一个闹钟然后")
    await strategy.process_frame(EagerEndOfTurnCancelFrame())
    # The STT timeout re-checks the turn on the unchanged text.
    await asyncio.sleep(0.5)
    assert events.events == ["speculate 帮我订一个闹钟然后"]
    # New text may be speculated on again.
    await strategy.process_frame(final("再订个闹钟"))
    assert events.events == [
        "speculate 帮我订一个闹钟然后",
        "speculate 帮我订一个闹钟然后再订个闹钟",
    ]


async def test_no_speculation_when_disabled():
    strategy, _, events = await stop_strategy(complete=False, speculative_reply=False)
    await utter(strategy, "今天天气怎么样。")
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.events == ["infer", "stop"]


async def test_no_speculation_outside_a_user_turn():
    strategy, _, events = await stop_strategy(complete=False, speculative_reply=True)
    await strategy.handle_user_turn_stopped()
    await utter(strategy, "对对对。")
    assert "speculate" not in " ".join(events.events)


async def test_likely_question_ends_at_once():
    strategy, _, events = await stop_strategy(
        complete=False, probability=0.4, question_min_score=0.3, speculative_reply=True
    )
    await utter(strategy, "你改好了吗？")
    # Ended without speculating first.
    assert events.events == ["infer", "stop"]


async def test_unlikely_question_keeps_the_hold():
    strategy, _, events = await stop_strategy(
        complete=False, probability=0.2, question_min_score=0.3, speculative_reply=True
    )
    final_at = await utter(strategy, "你改好了吗？")
    assert events.events == ["speculate 你改好了吗？"]
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.events == ["speculate 你改好了吗？", "confirm"]
    assert events.stopped_at is not None
    assert events.stopped_at - final_at == pytest.approx(LEXICAL_COMPLETE_HOLD_S)


@pytest.mark.parametrize(
    ("text", "question_min_score"), [("我改好了。", 0.3), ("你改好了吗？", 1.1)]
)
async def test_question_rule_needs_a_question_and_a_floor(text: str, question_min_score: float):
    strategy, _, events = await stop_strategy(
        complete=False, probability=0.9, question_min_score=question_min_score
    )
    await utter(strategy, text)
    assert events.num_stops == 0
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.events == ["infer", "stop"]


async def test_unfinished_question_waits_for_the_cap():
    strategy, analyzer, events = await stop_strategy(
        complete=False, probability=0.9, question_min_score=0.3
    )
    await utter(strategy, "我想吧。")
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.num_stops == 0
    analyzer.cap_reached = True
    await strategy.process_frame(InputAudioRawFrame(bytes(640), 16000, 1))
    assert events.events == ["infer", "stop"]


async def test_question_verdict_is_dropped_when_speech_resumes():
    strategy, _, events = await stop_strategy(
        complete=False, probability=0.4, question_min_score=0.3
    )
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(final("你改好了吗？"))
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.num_stops == 0


async def test_unlikely_complete_text_waits_for_the_cap():
    strategy, analyzer, events = await stop_strategy(
        complete=False, probability=0.01, lexical_hold_min_score=0.05, speculative_reply=True
    )
    await utter(strategy, "帮我把那个。")
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.events == ["speculate 帮我把那个。"]
    analyzer.cap_reached = True
    await strategy.process_frame(InputAudioRawFrame(bytes(640), 16000, 1))
    assert events.events == ["speculate 帮我把那个。", "confirm"]


async def test_speech_after_an_unlikely_pause_joins_one_turn():
    strategy, analyzer, events = await stop_strategy(
        complete=False, probability=0.01, lexical_hold_min_score=0.05
    )
    await utter(strategy, "帮我把那个。")
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    analyzer.complete, analyzer.probability = True, 0.9
    await utter(strategy, "文件发过来。")
    assert events.events == ["infer", "stop"]
    assert events.stopped_text == "帮我把那个。文件发过来。"


@pytest.mark.parametrize(("probability", "lexical_hold_min_score"), [(0.2, 0.05), (0.01, 0.0)])
async def test_lexical_hold_without_the_floor(probability: float, lexical_hold_min_score: float):
    strategy, _, events = await stop_strategy(
        complete=False, probability=probability, lexical_hold_min_score=lexical_hold_min_score
    )
    final_at = await utter(strategy, "帮我把那个。")
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.events == ["infer", "stop"]
    assert events.stopped_at is not None
    assert events.stopped_at - final_at == pytest.approx(LEXICAL_COMPLETE_HOLD_S)


@pytest.mark.parametrize(
    ("complete", "probability", "question_min_score", "lexical_hold_min_score", "text", "decision"),
    [
        (False, 0.37, 1.1, 0.0, "你改好了吗？", "-> hold 0.7s"),
        (False, 0.37, 0.3, 0.0, "你改好了吗？", "-> question end"),
        (False, 0.01, 1.1, 0.05, "你改好了吗？", "-> wait cap"),
        (True, 0.83, 1.1, 0.0, "你改好了吗？", "-> end"),
        (True, 0.83, 1.1, 0.0, "我想吧。", "-> hold 1.2s"),
    ],
)
async def test_verdict_is_logged_once_without_the_text(
    complete: bool,
    probability: float,
    question_min_score: float,
    lexical_hold_min_score: float,
    text: str,
    decision: str,
):
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        strategy, _, _ = await stop_strategy(
            complete=complete,
            probability=probability,
            question_min_score=question_min_score,
            lexical_hold_min_score=lexical_hold_min_score,
        )
        await utter(strategy, text)
        # The parent's STT-timeout recheck decides again under the same verdict.
        await strategy._maybe_trigger_user_turn_stopped()
        strategy.cancel_hold()
    finally:
        logger.remove(sink)

    verdicts = [line for line in lines if "end of turn verdict" in line]
    assert len(verdicts) == 1
    verdict = "complete" if complete else "incomplete"
    assert f"verdict: {verdict} p={probability:.2f} {decision}" in verdicts[0]
    assert text[:2] not in verdicts[0]


async def test_parent_reports_the_prediction_probability():
    # Fails when a Pipecat upgrade stops passing the analyzer's prediction to the hook.
    assert "probability" in TurnMetricsData.model_fields
    strategy, _, _ = await stop_strategy(complete=False, probability=0.37)
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))
    assert strategy._probability == 0.37


def test_parent_internals_the_stop_strategy_relies_on():
    # Fails when a Pipecat upgrade renames what ChineseTurnStopStrategy overrides or reads.
    parent = TurnAnalyzerUserTurnStopStrategy(turn_analyzer=FakeTurnAnalyzer(complete=True))
    for name in ["_text", "_turn_complete", "_transcript_finalized"]:
        assert hasattr(parent, name), name
    for name in [
        "_reset",
        "_discard_pending_end_of_turn",
        "_handle_transcription",
        "_handle_vad_user_stopped_speaking",
        "_maybe_trigger_user_turn_stopped",
        "_handle_prediction_result",
    ]:
        assert callable(getattr(TurnAnalyzerUserTurnStopStrategy, name, None)), name


async def test_voxturn_incomplete_verdict_waits_for_the_cap_without_a_hold():
    strategy, analyzer, events = await stop_strategy(
        complete=False, probability=0.3, model="voxturn", **VOXTURN
    )
    await utter(strategy, "今天天气怎么样。")

    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.num_stops == 0
    analyzer.cap_reached = True
    await strategy.process_frame(InputAudioRawFrame(bytes(640), 16000, 1))
    assert events.events == ["infer", "stop"]


async def test_voxturn_complete_verdict_ends_unfinished_text_at_once():
    strategy, _, events = await stop_strategy(
        complete=True, probability=0.95, model="voxturn", **VOXTURN
    )
    await utter(strategy, "帮我查一下明天的天气，然后。")
    assert events.events == ["infer", "stop"]


async def test_voxturn_question_does_not_end_early():
    strategy, _, events = await stop_strategy(
        complete=False,
        probability=0.37,
        model="voxturn",
        **VOXTURN,
        question_min_score=0.3,
        speculative_reply=True,
    )
    await utter(strategy, "你改好了吗？")

    assert events.events == ["speculate 你改好了吗？"]
    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.num_stops == 0


async def test_voxturn_fallback_verdict_keeps_the_lexical_rules():
    strategy, _, events = await stop_strategy(
        complete=False, probability=0.3, model="smartturn", **VOXTURN
    )
    final_at = await utter(strategy, "今天天气怎么样。")

    await asyncio.sleep(LEXICAL_COMPLETE_HOLD_S + TICK)
    assert events.events == ["infer", "stop"]
    assert events.stopped_at is not None
    assert events.stopped_at - final_at == pytest.approx(LEXICAL_COMPLETE_HOLD_S)


@pytest.mark.parametrize(
    "model, voxturn, logged",
    [
        (None, False, "-> end (smartturn)"),
        ("voxturn", True, "-> end (voxturn)"),
        ("smartturn", True, "-> end (voxturn, fell back to smartturn)"),
    ],
)
async def test_verdict_log_names_the_scheme(model: str | None, voxturn: bool, logged: str):
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        strategy, _, _ = await stop_strategy(
            complete=True, probability=0.93, model=model, **(VOXTURN if voxturn else {})
        )
        await utter(strategy, "今天天气怎么样。")
    finally:
        logger.remove(sink)

    [verdict] = [line for line in lines if "end of turn verdict" in line]
    assert f"verdict: complete p=0.93 {logged}" in verdict


class Rechecks:
    """A recheck that answers each call with the next scripted P(eot); None ends the script."""

    def __init__(self, *probabilities: float | None, threshold: float = 0.6):
        self.answers = list(probabilities)
        self.threshold = threshold
        self.calls = 0

    async def __call__(self) -> TurnMetricsData | None:
        self.calls += 1
        p = self.answers.pop(0) if self.answers else self.answers_exhausted()
        if p is None:
            return None
        return TurnMetricsData(
            processor="fake",
            model="voxturn",
            is_complete=p >= self.threshold,
            probability=p,
            e2e_processing_time_ms=1.0,
        )

    def answers_exhausted(self) -> float:
        return 0.0


RECHECK_S = 0.05


async def voxturn_strategy(
    rechecks: Rechecks, **kwargs: Any
) -> tuple[ChineseTurnStopStrategy, FakeTurnAnalyzer, StopEvents]:
    return await stop_strategy(
        complete=False,
        probability=0.5,
        model="voxturn",
        strategy_type=VoxTurnStopStrategy,
        recheck=rechecks,
        recheck_s=RECHECK_S,
        **kwargs,
    )


async def test_recheck_ends_the_turn_once_voxturn_calls_it_complete():
    rechecks = Rechecks(0.4, 0.7)
    strategy, _, events = await voxturn_strategy(rechecks)
    final_at = await utter(strategy, "今天天气不错。")

    await asyncio.sleep(RECHECK_S * 2 + TICK)

    assert events.events == ["infer", "stop"]
    assert rechecks.calls == 2
    assert events.stopped_at is not None
    assert events.stopped_at - final_at == pytest.approx(2 * RECHECK_S)


async def test_speaking_again_stops_the_rechecks():
    rechecks = Rechecks(0.1, 0.1, 0.9)
    strategy, _, events = await voxturn_strategy(rechecks)
    await utter(strategy, "我想订一张")

    await asyncio.sleep(RECHECK_S * 1.5)
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    calls = rechecks.calls
    await asyncio.sleep(RECHECK_S * 4)

    assert rechecks.calls == calls
    assert events.num_stops == 0


async def test_a_fallback_recheck_stops_rechecking_and_leaves_the_cap():
    rechecks = Rechecks(None, 0.9)
    strategy, analyzer, events = await voxturn_strategy(rechecks)
    await utter(strategy, "今天天气不错。")

    await asyncio.sleep(RECHECK_S * 4)
    assert rechecks.calls == 1
    assert events.num_stops == 0
    analyzer.cap_reached = True
    await strategy.process_frame(InputAudioRawFrame(bytes(640), 16000, 1))
    assert events.events == ["infer", "stop"]


async def test_no_rechecks_when_disabled():
    rechecks = Rechecks(0.9)
    strategy, _, events = await stop_strategy(
        complete=False,
        probability=0.5,
        model="voxturn",
        strategy_type=VoxTurnStopStrategy,
        recheck=rechecks,
        recheck_s=0.0,
    )
    await utter(strategy, "今天天气不错。")

    await asyncio.sleep(RECHECK_S * 3)
    assert rechecks.calls == 0 and events.num_stops == 0


async def test_rechecks_start_once_the_final_transcript_is_in():
    rechecks = Rechecks(0.9)
    strategy, _, events = await voxturn_strategy(rechecks)
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(VADUserStoppedSpeakingFrame(stop_secs=0.2))

    await asyncio.sleep(RECHECK_S + TICK)
    assert rechecks.calls == 0 and events.num_stops == 0
    await strategy.process_frame(final("今天天气不错。"))
    await asyncio.sleep(RECHECK_S + TICK)
    assert events.events == ["infer", "stop"]
    assert events.stopped_text == "今天天气不错。"


async def test_recheck_verdict_is_logged():
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        strategy, _, _ = await voxturn_strategy(Rechecks(0.8))
        await utter(strategy, "今天天气不错。")
        await asyncio.sleep(RECHECK_S + TICK)
    finally:
        logger.remove(sink)

    verdicts = [line for line in lines if "end of turn verdict" in line]
    assert "incomplete p=0.50 -> wait cap (voxturn)" in verdicts[0]
    assert "complete p=0.80 -> end on recheck" in verdicts[1] and "ms (voxturn)" in verdicts[1]


async def test_a_recheck_that_returns_after_the_cap_is_ignored():
    class SlowRechecks(Rechecks):
        async def __call__(self) -> TurnMetricsData | None:
            await asyncio.sleep(RECHECK_S * 2)
            return await super().__call__()

    strategy, analyzer, events = await voxturn_strategy(SlowRechecks(0.9))
    await utter(strategy, "今天天气不错。")
    await asyncio.sleep(RECHECK_S * 1.5)
    # The cap fires while the recheck is in flight.
    strategy._turn_complete = True
    await asyncio.sleep(RECHECK_S * 2)

    assert isinstance(strategy, VoxTurnStopStrategy)
    assert strategy._rechecked_ms is None
    assert strategy._recheck_task is None


def traced_decisions(trace: SessionTrace) -> list[dict[str, Any]]:
    """The turn decisions in ``trace``, as the page receives them."""
    trace.subscribe(True)
    return [e.to_dict() for e in trace.drain() if e.track == "turn"]


async def test_verdicts_are_traced_without_the_text():
    received: list[tuple[TraceEvent, dict[str, Any] | None]] = []
    trace = SessionTrace(sink=lambda event, content: received.append((event, content)))
    strategy, _, _ = await voxturn_strategy(Rechecks(0.8), trace=trace)

    await utter(strategy, "今天天气不错。")
    await asyncio.sleep(RECHECK_S + TICK)

    events = traced_decisions(trace)
    assert events[0]["kind"] == "eot"
    assert events[0]["attrs"] == {
        "scheme": "voxturn",
        "fallback": False,
        "verdict": "incomplete",
        "probability": 0.5,
        "decision": "wait_cap",
        "hold_s": None,
        "recheck_ms": None,
    }
    assert events[1]["attrs"]["verdict"] == "complete"
    assert events[1]["attrs"]["decision"] == "end_on_recheck"
    assert events[1]["attrs"]["recheck_ms"] > 0
    assert not any("天气" in str(e) for e in events)
    # The text the decisions were made on goes to the recording only.
    assert [c for e, c in received if e.track == "turn"] == [{"text": "今天天气不错。"}] * 2


async def test_barge_in_decisions_are_traced():
    received: list[tuple[TraceEvent, dict[str, Any] | None]] = []
    trace = SessionTrace(sink=lambda event, content: received.append((event, content)))
    trace.open_turn()
    strategy = ChineseCharsUserTurnStartStrategy(min_chars=4, trace=trace)
    await strategy.process_frame(BotStartedSpeakingFrame())
    await strategy.process_frame(VADUserStartedSpeakingFrame())
    await strategy.process_frame(interim("等一下"))

    [event] = traced_decisions(trace)
    assert event["kind"] == "barge_in"
    attrs = event["attrs"]
    assert (attrs["decision"], attrs["scheme"], attrs["rule"]) == (
        "interrupt",
        "lexicon",
        "stop_word",
    )
    assert attrs["fallback"] is False
    assert attrs["after_ms"] >= 0
    # The interruption opens turn 2, where it is shown.
    assert event["turn"] == 2
    assert "等" not in str(event)
    assert [content for _, content in received] == [{"text": "等一下"}]
