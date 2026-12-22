import pytest

pytest.importorskip("pipecat")

import asyncio
import dataclasses
from collections.abc import Iterator
from typing import Any, cast

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    LLMContextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
)
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMContextAggregatorPair,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.tests.utils import SleepFrame, run_test

from interax_voice.trace import SessionTrace
from voice_mem.processor import MemoryRecallProcessor
from voice_mem.store import NO_MEMORY_NOTE, MemoryStore, Recall

TRIP = "我上次说想去哪儿旅游来着"
TRIP_RECALL = Recall(
    route="deep",
    context="factual memory CONTEXT you know about the user:\n- 用户想去云南旅游",
    left=[{"id": "m1", "text": "用户想去云南旅游", "date": "2026-10-01", "score": 0.91}],
    right=[{"content": "喜欢安静的地方（喜好与厌恶）", "slot": "喜好与厌恶"}],
    elapsed_ms=12.0,
)


class FakeStore:
    """MemoryStore stand-in with scripted recalls; records writes and flushes."""

    def __init__(self, recalls: dict[str, Recall], *, delay_s: float = 0.0):
        self.recalls = recalls
        self.delay_s = delay_s
        self.recalled: list[str] = []
        self.recalled_audio: list[bytes] = []
        self.writes: list[tuple[str, str, str]] = []
        self.write_turns: list[int | None] = []
        self.written_audio: list[bytes] = []
        # (emotion, voiceprint) of each recall and write.
        self.recall_flags: list[tuple[bool, bool]] = []
        self.write_flags: list[tuple[bool, bool]] = []
        self.flushes = 0

    async def recall(
        self, text: str, audio: bytes = b"", *, emotion: bool = False, voiceprint: bool = False
    ) -> Recall | None:
        self.recalled.append(text)
        self.recalled_audio.append(audio)
        self.recall_flags.append((emotion, voiceprint))
        await asyncio.sleep(self.delay_s)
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
        self.write_turns.append(turn)
        self.written_audio.append(audio)
        self.write_flags.append((emotion, voiceprint))

    def flush(self) -> None:
        self.flushes += 1


@pytest.fixture
def log_lines() -> Iterator[list[str]]:
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    yield lines
    logger.remove(sink)


def make_processor(
    store: FakeStore,
    timeout_s: float = 0.3,
    trace: SessionTrace | None = None,
    emotion: bool = False,
    voiceprint: bool = False,
) -> MemoryRecallProcessor:
    user, assistant = LLMContextAggregatorPair(LLMContext())
    return MemoryRecallProcessor(
        cast(MemoryStore, store),
        user,
        assistant,
        session="client:1",
        timeout_s=timeout_s,
        trace=trace,
        emotion=emotion,
        voiceprint=voiceprint,
    )


def recalls_traced(trace: SessionTrace) -> list[dict[str, Any]]:
    trace.subscribe(True)
    return [e.to_dict() for e in trace.drain() if e.kind == "recall"]


def context_of(*messages: dict[str, Any]) -> LLMContext:
    return LLMContext(messages=[cast(LLMContextMessage, m) for m in messages])


async def run(processor: MemoryRecallProcessor, *frames: Frame) -> tuple[list[Frame], list[Frame]]:
    down, up = await run_test(processor, frames_to_send=list(frames))
    return list(down), list(up)


def contexts(frames: list[Frame]) -> list[LLMContextFrame]:
    return [frame for frame in frames if isinstance(frame, LLMContextFrame)]


def last_content(frame: LLMContextFrame) -> str:
    return cast(dict[str, str], frame.context.messages[-1])["content"]


async def test_deep_turn_gets_memory_in_a_copy_of_the_context():
    store = FakeStore({TRIP: TRIP_RECALL})
    history = {"role": "assistant", "content": "你好。"}
    context = context_of(history, {"role": "user", "content": TRIP})
    down, _ = await run(make_processor(store), LLMContextFrame(context=context))

    [sent] = contexts(down)
    assert sent.context is not context
    assert sent.context.messages[0] == history
    assert sent.context.messages[-1] == {
        "role": "user",
        "content": f"{TRIP_RECALL.context}\n\n{TRIP}",
    }
    # The conversation's own context, and so the history, stays without memory.
    assert context.messages[-1] == {"role": "user", "content": TRIP}


@pytest.mark.parametrize(("text", "route"), [("讲个笑话", "shallow"), ("嗯嗯", "backchannel")])
async def test_shallow_and_backchannel_turns_pass_unchanged(text: str, route: str):
    store = FakeStore({text: Recall(route, "", [], [], 0.0)})
    frame = LLMContextFrame(context=context_of({"role": "user", "content": text}))
    down, _ = await run(make_processor(store), frame)

    assert contexts(down) == [frame]
    assert store.recalled == [text]


@pytest.mark.parametrize("role", ["developer", "tool"])
async def test_contexts_not_ending_with_the_user_recall_nothing(role: str):
    store = FakeStore({TRIP: TRIP_RECALL})
    last = {"role": role, "content": "后台进度：第一页已完成", "tool_call_id": "call-1"}
    if role == "developer":
        del last["tool_call_id"]
    frame = LLMContextFrame(context=context_of({"role": "user", "content": TRIP}, last))
    down, _ = await run(make_processor(store), frame)

    assert contexts(down) == [frame]
    assert store.recalled == []


async def test_slow_recall_is_dropped_with_a_warning(log_lines: list[str]):
    store = FakeStore({TRIP: TRIP_RECALL}, delay_s=0.5)
    frame = LLMContextFrame(context=context_of({"role": "user", "content": TRIP}))
    down, _ = await run(make_processor(store, timeout_s=0.05), frame)

    assert contexts(down) == [frame]
    assert any(
        "WARNING" in line and "Memory recall in session client:1 timed out after 50ms" in line
        for line in log_lines
    )


async def test_deep_turn_without_memory_tells_the_llm_not_to_invent():
    empty = Recall("deep", NO_MEMORY_NOTE, [], [], 3.0)
    question = "我跟你说过我养的猫叫什么吗"
    store = FakeStore({question: empty})
    frame = LLMContextFrame(context=context_of({"role": "user", "content": question}))
    down, _ = await run(make_processor(store), frame)

    [sent] = contexts(down)
    assert last_content(sent) == f"{NO_MEMORY_NOTE}\n\n{question}"


async def test_speculative_and_confirmed_inference_share_one_recall():
    store = FakeStore({TRIP: TRIP_RECALL})
    context = context_of({"role": "user", "content": TRIP})
    down, _ = await run(
        make_processor(store),
        LLMContextFrame(context=context, speculation=True),
        LLMContextFrame(context=context),
    )

    assert store.recalled == [TRIP]
    assert [frame.speculation for frame in contexts(down)] == [True, False]
    assert all(last_content(f).startswith(TRIP_RECALL.context) for f in contexts(down))


async def test_turns_with_the_same_words_each_recall():
    store = FakeStore({TRIP: TRIP_RECALL})
    context = context_of({"role": "user", "content": TRIP})
    await run(
        make_processor(store), LLMContextFrame(context=context), LLMContextFrame(context=context)
    )

    assert store.recalled == [TRIP, TRIP]


async def test_a_new_user_turn_drops_a_confirmed_speculation_recall():
    store = FakeStore({TRIP: TRIP_RECALL})
    processor = make_processor(store)
    user, _ = LLMContextAggregatorPair(LLMContext())
    context = context_of({"role": "user", "content": TRIP})
    speculative = LLMContextFrame(context=context, speculation=True)

    await processor.with_memory(speculative)
    await processor.on_user_turn_started(user, None)
    await processor.with_memory(speculative)

    assert store.recalled == [TRIP, TRIP]


async def test_an_announcement_does_not_carry_an_earlier_turns_hits():
    store = FakeStore({TRIP: TRIP_RECALL})
    speculative = LLMContextFrame(
        context=context_of({"role": "user", "content": TRIP}), speculation=True
    )
    note = {"role": "developer", "content": "后台进度：幻灯片已完成"}
    announcement = LLMContextFrame(context=context_of({"role": "user", "content": TRIP}, note))
    _, up = await run(
        make_processor(store), speculative, announcement, SleepFrame(0.1), BotStartedSpeakingFrame()
    )

    assert not [f for f in up if isinstance(f, RTVIServerMessageFrame)]


async def test_hits_reach_the_browser_once_the_bot_speaks(log_lines: list[str]):
    store = FakeStore({TRIP: TRIP_RECALL})
    frame = LLMContextFrame(context=context_of({"role": "user", "content": TRIP}))
    # The bot starts speaking well after the recall; system frames skip the queue.
    _, up = await run(make_processor(store), frame, SleepFrame(0.1), BotStartedSpeakingFrame())

    messages = [f.data for f in up if isinstance(f, RTVIServerMessageFrame)]
    assert messages == [
        {
            "type": "memory_hits",
            "route": "deep",
            "left": TRIP_RECALL.left,
            "right": TRIP_RECALL.right,
        }
    ]
    assert any(
        "Memory recall in session client:1: route deep, 1 facts, 1 profile notes, 12ms" in line
        for line in log_lines
    )


async def test_turns_without_hits_send_nothing_to_the_browser():
    store = FakeStore({})
    frame = LLMContextFrame(context=context_of({"role": "user", "content": "讲个笑话"}))
    _, up = await run(make_processor(store), frame, SleepFrame(0.1), BotStartedSpeakingFrame())

    assert not [f for f in up if isinstance(f, RTVIServerMessageFrame)]


def user_turn(content: str | None) -> UserTurnStoppedMessage:
    return UserTurnStoppedMessage(content=content, timestamp="")


def bot_turn(content: str, interrupted: bool = False) -> AssistantTurnStoppedMessage:
    return AssistantTurnStoppedMessage(content=content, interrupted=interrupted, timestamp="")


async def test_answered_turns_are_written_with_what_the_bot_said():
    store = FakeStore({})
    processor = make_processor(store)
    user, assistant = LLMContextAggregatorPair(LLMContext())

    await processor.on_user_turn_stopped(user, None, user_turn("我下周三要去上海出差"))
    await processor.on_assistant_turn_stopped(assistant, bot_turn("好的，记得带充电器。"))
    await processor.on_user_turn_stopped(user, None, user_turn("我女儿今年六岁"))
    await processor.on_assistant_turn_stopped(assistant, bot_turn("那她刚上", interrupted=True))

    assert store.writes == [
        ("我下周三要去上海出差", "好的，记得带充电器。", "client:1"),
        ("我女儿今年六岁", "那她刚上", "client:1"),
    ]


async def test_announcements_backchannels_and_empty_turns_are_not_written():
    store = FakeStore({})
    processor = make_processor(store)
    user, assistant = LLMContextAggregatorPair(LLMContext())

    # A background announcement: the bot speaks without a user turn before it.
    await processor.on_assistant_turn_stopped(assistant, bot_turn("幻灯片已经做好了。"))
    await processor.on_user_turn_stopped(user, None, user_turn("嗯嗯"))
    await processor.on_assistant_turn_stopped(assistant, bot_turn("好的。"))
    await processor.on_user_turn_stopped(user, None, user_turn("  "))
    await processor.on_assistant_turn_stopped(assistant, bot_turn("你说什么？"))

    assert store.writes == []


FILLER = "好的，我来搜一下。"


def call_started(tool: str = "web_search") -> FunctionCallsStartedFrame:
    call = FunctionCallFromLLM(
        function_name=tool, tool_call_id="call-1", arguments={}, context=None
    )
    return FunctionCallsStartedFrame(function_calls=[call])


def call_result(
    tool: str = "web_search", *, run_llm: bool | None = None
) -> FunctionCallResultFrame:
    properties = FunctionCallResultProperties(run_llm=run_llm) if run_llm is not None else None
    return FunctionCallResultFrame(
        function_name=tool,
        tool_call_id="call-1",
        arguments={},
        result="结果",
        properties=properties,
    )


@pytest.mark.parametrize("search_s", ["fast", "slow"])
async def test_a_search_turn_is_written_once_with_the_filler_and_the_answer(search_s: str):
    store = FakeStore({})
    processor = make_processor(store)
    user, assistant = LLMContextAggregatorPair(LLMContext())

    await processor.on_user_turn_stopped(user, None, user_turn("我对海鲜过敏，西岸附近有什么餐厅"))
    await processor.on_assistant_turn_started(assistant)
    await processor.track_tool_call(call_started())
    if search_s == "fast":
        # The result is back while the filler plays; it runs the LLM once the filler ends.
        await processor.track_tool_call(call_result())
        await processor.on_assistant_turn_stopped(assistant, bot_turn(FILLER))
    else:
        await processor.on_assistant_turn_stopped(assistant, bot_turn(FILLER))
        await processor.track_tool_call(call_result())
    assert store.writes == []
    await processor.on_assistant_turn_started(assistant)
    await processor.on_assistant_turn_stopped(assistant, bot_turn("可以去试试一家素食店。"))

    assert store.writes == [
        ("我对海鲜过敏，西岸附近有什么餐厅", FILLER + "可以去试试一家素食店。", "client:1")
    ]


@pytest.mark.parametrize("submit_s", ["fast", "slow"])
async def test_an_accepted_delegation_is_written_with_its_acknowledgement(submit_s: str):
    store = FakeStore({})
    processor = make_processor(store)
    user, assistant = LLMContextAggregatorPair(LLMContext())

    await processor.on_user_turn_stopped(user, None, user_turn("帮我做两页介绍太阳系的幻灯片"))
    await processor.on_assistant_turn_started(assistant)
    await processor.track_tool_call(call_started("delegate_task"))
    accepted = call_result("delegate_task", run_llm=False)
    if submit_s == "fast":
        await processor.track_tool_call(accepted)
        await processor.on_assistant_turn_stopped(assistant, bot_turn("好的，这就安排。"))
    else:
        await processor.on_assistant_turn_stopped(assistant, bot_turn("好的，这就安排。"))
        assert store.writes == []
        await processor.track_tool_call(accepted)
    # The completion announcement that follows has no user turn of its own.
    await processor.on_assistant_turn_started(assistant)
    await processor.on_assistant_turn_stopped(assistant, bot_turn("幻灯片做好了。"))

    assert store.writes == [("帮我做两页介绍太阳系的幻灯片", "好的，这就安排。", "client:1")]


async def test_an_interrupted_tool_turn_writes_what_was_heard():
    store = FakeStore({})
    processor = make_processor(store)
    user, assistant = LLMContextAggregatorPair(LLMContext())

    await processor.on_user_turn_stopped(user, None, user_turn("查一下上海天气"))
    await processor.on_assistant_turn_started(assistant)
    await processor.track_tool_call(call_started())
    await processor.on_assistant_turn_stopped(assistant, bot_turn("好的，我来", interrupted=True))
    await processor.track_tool_call(
        FunctionCallCancelFrame(function_name="web_search", tool_call_id="call-1")
    )
    await processor.on_user_turn_stopped(user, None, user_turn("算了"))
    await processor.on_assistant_turn_started(assistant)
    await processor.on_assistant_turn_stopped(assistant, bot_turn("好的，不查了。"))

    assert store.writes == [
        ("查一下上海天气", "好的，我来", "client:1"),
        ("算了", "好的，不查了。", "client:1"),
    ]


async def test_a_tool_turn_left_waiting_is_written_when_the_user_speaks_again():
    store = FakeStore({})
    processor = make_processor(store)
    user, assistant = LLMContextAggregatorPair(LLMContext())

    await processor.on_user_turn_stopped(user, None, user_turn("查一下上海天气"))
    await processor.on_assistant_turn_started(assistant)
    await processor.track_tool_call(call_started())
    await processor.on_assistant_turn_stopped(assistant, bot_turn(FILLER))
    await processor.on_user_turn_stopped(user, None, user_turn("怎么还没好"))

    assert store.writes == [("查一下上海天气", FILLER, "client:1")]


async def test_tool_call_frames_are_followed_on_their_way_upstream():
    processor = make_processor(FakeStore({}))
    await run_test(
        processor,
        frames_to_send=[call_started(), SleepFrame(sleep=0.05)],
        frames_to_send_direction=FrameDirection.UPSTREAM,
    )
    assert processor.tools_running == {"call-1"}


async def test_session_end_flushes_the_store():
    store = FakeStore({})
    await run(make_processor(store))
    assert store.flushes == 1


async def test_a_deep_recall_is_traced_as_counts_only():
    contents: list[dict[str, Any] | None] = []
    trace = SessionTrace(sink=lambda event, content: contents.append(content))
    store = FakeStore({TRIP: TRIP_RECALL}, delay_s=0.05)
    frame = LLMContextFrame(context=context_of({"role": "user", "content": TRIP}))
    await run(make_processor(store, trace=trace), frame)

    [event] = recalls_traced(trace)
    assert event["attrs"] == {"outcome": "ok", "route": "deep", "num_facts": 1, "num_notes": 1}
    assert event["end"] - event["start"] >= 0.05
    # Neither the user's words nor the recalled memory reach the trace.
    assert "云南" not in str(event) and "旅游" not in str(event)
    # The recording gets the hits and the block the LLM was given.
    assert contents == [
        {
            "query": TRIP,
            "facts": TRIP_RECALL.left,
            "notes": TRIP_RECALL.right,
            "speaker": None,
            "block": TRIP_RECALL.context,
        }
    ]


async def test_a_slow_recall_is_traced_as_a_timeout():
    trace = SessionTrace()
    store = FakeStore({TRIP: TRIP_RECALL}, delay_s=0.5)
    frame = LLMContextFrame(context=context_of({"role": "user", "content": TRIP}))
    await run(make_processor(store, timeout_s=0.05, trace=trace), frame)

    [event] = recalls_traced(trace)
    assert event["attrs"] == {"outcome": "timeout"}


async def test_writes_are_queued_with_the_turn_the_user_spoke_in():
    trace = SessionTrace()
    store = FakeStore({})
    processor = make_processor(store, trace=trace)
    user, assistant = LLMContextAggregatorPair(LLMContext())

    trace.open_turn()
    await processor.on_user_turn_stopped(user, None, user_turn("我下周三要去上海出差"))
    # The next turn starts before the reply to the first one ends.
    trace.open_turn()
    await processor.on_assistant_turn_stopped(assistant, bot_turn("好的。", interrupted=True))

    assert store.write_turns == [1]


def pcm(value: int, seconds: float) -> bytes:
    return value.to_bytes(2, "little") * round(16000 * seconds)


def heard(value: int, seconds: float) -> InputAudioRawFrame:
    return InputAudioRawFrame(audio=pcm(value, seconds), sample_rate=16000, num_channels=1)


async def test_the_audio_layer_recalls_and_writes_with_the_turns_speech():
    store = FakeStore({TRIP: dataclasses.replace(TRIP_RECALL, speaker="speaker_1")})
    processor = make_processor(store, emotion=True, voiceprint=True)
    user, assistant = LLMContextAggregatorPair(LLMContext())
    speculative = LLMContextFrame(
        context=context_of({"role": "user", "content": TRIP}), speculation=True
    )

    await processor.on_user_turn_started(user, None)
    _, up = await run(
        processor,
        heard(1, 2.0),
        VADUserStartedSpeakingFrame(),
        heard(2, 1.5),
        VADUserStoppedSpeakingFrame(),
        heard(3, 1.0),
        speculative,
        SleepFrame(0.1),
        BotStartedSpeakingFrame(),
    )
    await processor.on_user_turn_stopped(user, None, user_turn(TRIP))
    await processor.on_assistant_turn_stopped(assistant, bot_turn("你说过想去云南。"))

    speech = pcm(1, 0.5) + pcm(2, 1.5)
    assert store.recalled_audio == [speech]
    assert store.written_audio == [speech]
    assert store.recall_flags == store.write_flags == [(True, True)]
    [message] = [f.data for f in up if isinstance(f, RTVIServerMessageFrame)]
    assert message["speaker"] == "speaker_1"


async def test_a_backchannel_turns_speech_is_dropped_with_it():
    store = FakeStore({})
    processor = make_processor(store, emotion=True)
    user, assistant = LLMContextAggregatorPair(LLMContext())

    await processor.on_user_turn_started(user, None)
    await run(processor, VADUserStartedSpeakingFrame(), heard(1, 0.4))
    await processor.on_user_turn_stopped(user, None, user_turn("嗯嗯"))
    await processor.on_assistant_turn_stopped(assistant, bot_turn("好的。"))
    # A later turn whose speech never reached the processor is written without audio.
    await processor.on_user_turn_started(user, None)
    await processor.on_user_turn_stopped(user, None, user_turn("我想吃火锅"))
    await processor.on_assistant_turn_stopped(assistant, bot_turn("好呀。"))

    assert store.writes == [("我想吃火锅", "好呀。", "client:1")]
    assert store.written_audio == [b""]


async def test_without_the_audio_layer_no_speech_is_kept():
    store = FakeStore({TRIP: TRIP_RECALL})
    processor = make_processor(store)
    user, assistant = LLMContextAggregatorPair(LLMContext())
    frame = LLMContextFrame(context=context_of({"role": "user", "content": TRIP}))

    await processor.on_user_turn_started(user, None)
    _, up = await run(
        processor,
        VADUserStartedSpeakingFrame(),
        heard(2, 1.0),
        frame,
        SleepFrame(0.1),
        BotStartedSpeakingFrame(),
    )
    await processor.on_user_turn_stopped(user, None, user_turn(TRIP))
    await processor.on_assistant_turn_stopped(assistant, bot_turn("你说过想去云南。"))

    assert processor.turn_audio is None
    assert store.recalled_audio == [b""] and store.written_audio == [b""]
    assert store.recall_flags == store.write_flags == [(False, False)]
    [message] = [f.data for f in up if isinstance(f, RTVIServerMessageFrame)]
    assert "speaker" not in message


async def test_with_emotion_only_the_hits_name_no_speaker():
    store = FakeStore({TRIP: TRIP_RECALL})
    frame = LLMContextFrame(context=context_of({"role": "user", "content": TRIP}))
    processor = make_processor(store, emotion=True)
    _, up = await run(processor, frame, SleepFrame(0.1), BotStartedSpeakingFrame())

    assert processor.turn_audio is not None and store.recall_flags == [(True, False)]
    [message] = [f.data for f in up if isinstance(f, RTVIServerMessageFrame)]
    assert "speaker" not in message
