"""Streamed action tags reach the page without becoming synthesized speech."""

import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (
    FunctionCallFromLLM,
    FunctionCallsStartedFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame
from pipecat.tests.utils import SleepFrame, run_test

from interax_voice.harness.action_tags import NOT_DONE_LINE, ActionTagProcessor
from interax_voice.harness.prompt.total_prompt import ACTION_TAGS, SYSTEM_PROMPT


@pytest.mark.parametrize("tag", ACTION_TAGS)
async def test_fragmented_tag_is_displayed_before_speech(tag: str) -> None:
    frames, _ = await run_test(
        ActionTagProcessor(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            *(LLMTextFrame(char) for char in f"<{tag}>"),
            LLMTextFrame("Hello."),
            LLMFullResponseEndFrame(),
        ],
    )
    display = [
        frame
        for frame in frames
        if isinstance(frame, RTVIServerMessageFrame) and frame.data["type"] == "action_tag"
    ]
    speech = [frame.text for frame in frames if isinstance(frame, LLMTextFrame)]
    assert len(display) == 1 and display[0].data == {
        "type": "action_tag",
        "tag": f"<{tag}>",
        "sentence_id": 0,
    }
    assert speech == ["Hello."]
    assert frames.index(display[0]) < next(
        i for i, frame in enumerate(frames) if isinstance(frame, LLMTextFrame)
    )
    assert f"<{tag}>" in SYSTEM_PROMPT
    assert all(
        frame.data["type"] == "action_tag"
        for frame in frames
        if isinstance(frame, RTVIServerMessageFrame)
    )


@pytest.mark.parametrize("text", ["Hello.", "<unknown>Hello.", "<needs_", "2 < 3"])
async def test_non_tag_text_is_preserved(text: str) -> None:
    frames, _ = await run_test(
        ActionTagProcessor(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(text),
            LLMFullResponseEndFrame(),
        ],
    )
    assert "".join(frame.text for frame in frames if isinstance(frame, LLMTextFrame)) == text
    assert any(
        isinstance(frame, RTVIServerMessageFrame) and frame.data["type"] == "action_tag"
        for frame in frames
    )


@pytest.mark.parametrize("fragmented", [False, True])
async def test_closing_tag_is_neither_spoken_nor_displayed(fragmented: bool) -> None:
    text = "<answer>Hello.\n</answer>"
    chunks = list(text) if fragmented else [text]
    frames, _ = await run_test(
        ActionTagProcessor(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            *(LLMTextFrame(chunk) for chunk in chunks),
            LLMFullResponseEndFrame(),
        ],
    )
    speech = "".join(frame.text for frame in frames if isinstance(frame, LLMTextFrame))
    display = [frame for frame in frames if isinstance(frame, RTVIServerMessageFrame)]
    assert speech.strip() == "Hello."
    assert [frame.data["tag"] for frame in display] == ["<answer>"]


async def test_each_response_gets_its_own_tag() -> None:
    frames, _ = await run_test(
        ActionTagProcessor(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(" <answer>First."),
            LLMFullResponseEndFrame(),
            LLMFullResponseStartFrame(),
            LLMTextFrame("<needs_clarification>Second?"),
            LLMFullResponseEndFrame(),
        ],
    )
    assert [f.text for f in frames if isinstance(f, LLMTextFrame)] == ["First.", "Second?"]
    assert (
        len(
            [
                f
                for f in frames
                if isinstance(f, RTVIServerMessageFrame) and f.data["type"] == "action_tag"
            ]
        )
        == 2
    )


@pytest.mark.parametrize(
    "chunks",
    [
        ["<start_job>First.", "<needs_", "clarification>Second?", " Third."],
        ["<start_job>First.<needs_clarification>Second? Third."],
    ],
)
async def test_one_tag_per_reply_even_when_model_emits_sentence_tags(chunks: list[str]) -> None:
    frames, _ = await run_test(
        ActionTagProcessor(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            *(LLMTextFrame(text) for text in chunks),
            LLMFullResponseEndFrame(),
        ],
    )
    messages = [f.data for f in frames if isinstance(f, RTVIServerMessageFrame)]
    tags = [m for m in messages if m["type"] == "action_tag"]
    assert [m["tag"] for m in tags] == ["<start_job>"]
    assert [m["sentence_id"] for m in tags] == [0]
    assert "".join(f.text for f in frames if isinstance(f, LLMTextFrame)) == "First.Second? Third."


@pytest.mark.parametrize(
    "first, second",
    [
        ("start_job", "start_job"),
        ("create_pending_job", "create_pending_job"),
        ("create_pending_job", "start_job"),
        ("start_job", "create_pending_job"),
    ],
)
async def test_batch_initialization_tags_precede_any_tool_execution(first, second) -> None:
    processor = ActionTagProcessor()
    frames, _ = await run_test(
        processor,
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(f"<{first}>First.<{second}>Second.<needs_clarification>Done?"),
            LLMFullResponseEndFrame(),
        ],
    )
    tags = [
        f.data
        for f in frames
        if isinstance(f, RTVIServerMessageFrame) and f.data["type"] == "action_tag"
    ]
    assert len(tags) == 2
    assert [m["tag"] for m in tags] == [f"<{first}>", f"<{second}>"]
    assert "".join(f.text for f in frames if isinstance(f, LLMTextFrame)) == "First.Second.Done?"


@pytest.mark.parametrize(
    "marker",
    [
        "<delegate_task>",
        "<send_message>",
        "<get_task>",
        "<cancel_task>",
        "<create_job>",
        "<update_job>",
        "<get_job>",
        "<tool_call>",
        "<\uff5c\uff5cDSML\uff5c\uff5c invoke>",
        "</\uff5c\uff5cDSML\uff5c\uff5c calls>",
    ],
)
@pytest.mark.parametrize("fragmented", [True, False])
async def test_leaked_commands_and_arguments_never_reach_speech(marker, fragmented) -> None:
    suffix = marker + '\n{"goal":"private task details"}</tool_call>'
    chunks = list(suffix) if fragmented else [suffix]
    frames, _ = await run_test(
        ActionTagProcessor(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("<start_job>I will note that.\n"),
            *(LLMTextFrame(chunk) for chunk in chunks),
            LLMFullResponseEndFrame(),
            LLMFullResponseStartFrame(),
            LLMTextFrame("<answer>Next reply."),
            LLMFullResponseEndFrame(),
        ],
    )
    assert "".join(f.text for f in frames if isinstance(f, LLMTextFrame)) == (
        "I will note that.\nNext reply."
    )
    displayed = "".join(
        f.data.get("text", "") for f in frames if isinstance(f, RTVIServerMessageFrame)
    )
    assert "private task" not in displayed and marker not in displayed


LEAKED = [
    LLMFullResponseStartFrame(),
    LLMTextFrame("<start_job>好，马上开讲。\n"),
    LLMTextFrame('<send_message">\n<agent>lecture</agent>\n</send_message>'),
    LLMFullResponseEndFrame(),
]


@pytest.mark.parametrize(
    ("language", "expected"),
    [("en", "Sorry, I missed that. Could you say it again?"), ("zh", NOT_DONE_LINE)],
)
async def test_a_tool_call_written_as_text_is_asked_for_once_and_then_admitted(
    language: str, expected: str
) -> None:
    asked: list[int] = []

    async def recover() -> None:
        asked.append(1)

    frames, _ = await run_test(
        ActionTagProcessor(recover=recover, conversation_language=lambda: language),
        # The reply promised and only wrote the call; so did the reply to the reminder.
        frames_to_send=[*LEAKED, *LEAKED],
    )

    assert asked == [1]
    said = [frame.text for frame in frames if isinstance(frame, TTSSpeakFrame)]
    # Nothing was done twice running: the user hears that, instead of waiting in silence.
    assert said == [expected]
    assert "".join(f.text for f in frames if isinstance(f, LLMTextFrame)) == "好，马上开讲。\n" * 2


async def test_clarification_does_not_retry_a_tool_call_written_as_text() -> None:
    asked: list[bool] = []

    async def recover() -> None:
        asked.append(True)

    frames, _ = await run_test(
        ActionTagProcessor(recover=recover),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame("<needs_clarification>Who is it for?"),
            LLMTextFrame('<send_message>{"agent":"a"}</send_message>'),
            LLMFullResponseEndFrame(),
        ],
    )

    assert not asked
    assert [frame.text for frame in frames if isinstance(frame, LLMTextFrame)] == ["Who is it for?"]


@pytest.mark.parametrize("tool", ["cancel_task", "create_job"])
@pytest.mark.parametrize("question", ["Who is it for?", ""])
@pytest.mark.parametrize("has_recover", [True, False], ids=["recover", "default"])
async def test_clarification_recovers_an_allowed_tool_written_as_text(
    tool: str, question: str, has_recover: bool
) -> None:
    asked: list[bool] = []

    async def recover() -> None:
        asked.append(True)

    frames, upstream = await run_test(
        ActionTagProcessor(recover=recover) if has_recover else ActionTagProcessor(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            LLMTextFrame(f"<needs_clarification>{question}<{tool}>{{}}</{tool}>"),
            LLMFullResponseEndFrame(),
        ],
    )
    assert asked == ([True] if has_recover else [])
    reminders = [frame for frame in upstream if isinstance(frame, LLMMessagesAppendFrame)]
    if has_recover or question:
        assert not reminders
    else:
        [reminder] = reminders
        assert reminder.run_llm and "Say the question now" in str(reminder.messages)
    assert "".join(f.text for f in frames if isinstance(f, LLMTextFrame)) == question


@pytest.mark.parametrize("tool", ["send_message", "get_task"])
@pytest.mark.parametrize("question", ["你上几年级？", ""])
async def test_clarification_keeps_speech_after_blocked_markup(tool: str, question: str) -> None:
    text = f'<needs_clarification><{tool}>{{"secret":42}}</{tool}>{question}'
    frames, upstream = await run_test(
        ActionTagProcessor(),
        frames_to_send=[
            LLMFullResponseStartFrame(),
            *(LLMTextFrame(char) for char in text),
            LLMFullResponseEndFrame(),
        ],
    )
    recovery = [frame for frame in upstream if isinstance(frame, LLMMessagesAppendFrame)]
    if question:
        assert not recovery
    else:
        [request] = recovery
        assert request.run_llm
        assert "Say the question now" in str(request.messages)
    assert "".join(f.text for f in frames if isinstance(f, LLMTextFrame)) == question


async def test_each_user_turn_gets_its_own_reminder() -> None:
    asked: list[int] = []

    async def recover() -> None:
        asked.append(1)

    frames, _ = await run_test(
        ActionTagProcessor(recover=recover),
        # The pause lets the first reply through before the user's speech, a system frame.
        frames_to_send=[*LEAKED, SleepFrame(sleep=0.1), UserStartedSpeakingFrame(), *LEAKED],
    )

    assert asked == [1, 1]
    assert not [frame for frame in frames if isinstance(frame, TTSSpeakFrame)]


async def test_a_reply_that_also_made_the_call_needs_no_reminder() -> None:
    asked: list[int] = []

    async def recover() -> None:
        asked.append(1)

    call = FunctionCallFromLLM(
        function_name="send_message", tool_call_id="call-1", arguments={}, context=None
    )
    await run_test(
        ActionTagProcessor(recover=recover),
        frames_to_send=[
            *LEAKED[:3],
            FunctionCallsStartedFrame(function_calls=[call]),
            LEAKED[3],
        ],
    )

    assert asked == []
