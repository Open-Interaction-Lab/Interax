"""Render one reply tag, with intended multi-job initialization exceptions."""

from collections.abc import Awaitable, Callable

from loguru import logger
from pipecat.frames.frames import (
    EagerEndOfTurnCancelFrame,
    Frame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame

from interax_voice.harness.prompt.total_prompt import ACTION_TAGS

TAGS = tuple(f"<{tag}>" for tag in ACTION_TAGS)
# The prompt asks for an opening tag only, yet the model sometimes closes it XML-style.
CLOSING_TAGS = tuple(f"</{tag}>" for tag in ACTION_TAGS)
CLARIFICATION_TAG = "<needs_clarification>"
CLARIFICATION_BLOCKED_TOOLS = frozenset({"send_message", "get_task"})
INITIALIZATION_TAGS = {"<start_job>", "<create_pending_job>"}
# Control text occasionally leaks into provider content instead of native tool_calls.
CONTROL_PREFIXES = (
    "<delegate_task",
    *(f"<{tool}" for tool in sorted(CLARIFICATION_BLOCKED_TOOLS)),
    "<cancel_task",
    "<create_job",
    "<update_job",
    "<get_job",
    "<tool_call",
    "</tool_call",
    "<\uff5c",
    "</\uff5c",
)


# Said when the model wrote a tool call as text twice in one turn and nothing was done.
NOT_DONE_LINE = "抱歉，刚才没接上，请再说一遍。"


class ActionTagParser:
    """Parse speech and its effective action tags across streamed chunks."""

    def __init__(self, control_prefixes: tuple[str, ...] = ()) -> None:
        self._control_prefixes = (*CONTROL_PREFIXES, *control_prefixes)
        self._prefix = ""
        self.tag = "<answer>"
        self.first_tag: str | None = None
        self._needs_tag = True
        self._closing_tool = ""
        self.has_leaked_call = False
        self._discard_tail = False

    def _speech(self, text: str) -> list[tuple[str | None, str]]:
        if not self._needs_tag:
            return [(None, text)] if text else []
        if not text.strip():
            return []
        self.first_tag = self.first_tag or self.tag
        self._needs_tag = False
        return [(self.tag, text)]

    def feed(self, text: str) -> list[tuple[str | None, str]]:
        if self._discard_tail:
            return []
        self._prefix += text
        speech: list[tuple[str | None, str]] = []
        while self._prefix:
            if self._closing_tool:
                end = self._prefix.find(self._closing_tool)
                if end < 0:
                    self._prefix = self._prefix[-(len(self._closing_tool) - 1) :]
                    break
                self._prefix = self._prefix[end + len(self._closing_tool) :]
                self._closing_tool = ""
                continue
            if self._prefix.startswith("<"):
                control = next(
                    (
                        prefix
                        for prefix in self._control_prefixes
                        if self._prefix.startswith(prefix)
                    ),
                    None,
                )
                if control is not None:
                    tool = control[1:]
                    if self._prefix == control and self.tag == CLARIFICATION_TAG:
                        break
                    is_named_tool = tool.isidentifier() and self._prefix[len(control) :].startswith(
                        (">", " ", "\t", "\r", "\n")
                    )
                    is_blocked = (
                        self.tag == CLARIFICATION_TAG and tool in CLARIFICATION_BLOCKED_TOOLS
                    )
                    self.has_leaked_call |= not is_blocked
                    if self.tag == CLARIFICATION_TAG and is_named_tool:
                        self._closing_tool = f"</{tool}>"
                        continue
                    self._discard_tail = True
                    self._prefix = ""
                    break
                tag = next((tag for tag in TAGS if self._prefix.startswith(tag)), None)
                if tag is not None:
                    if self.first_tag is None or (
                        self.first_tag in INITIALIZATION_TAGS and tag in INITIALIZATION_TAGS
                    ):
                        self.tag = tag
                        self._needs_tag = True
                    self._prefix = self._prefix[len(tag) :]
                    continue
                closing = next((tag for tag in CLOSING_TAGS if self._prefix.startswith(tag)), None)
                if closing is not None:
                    self._prefix = self._prefix[len(closing) :]
                    continue
                if any(
                    tag.startswith(self._prefix)
                    for tag in (*TAGS, *CLOSING_TAGS, *self._control_prefixes)
                ):
                    break
            boundary = self._prefix.find("<", 1)
            boundary = len(self._prefix) if boundary == -1 else boundary
            part, self._prefix = self._prefix[:boundary], self._prefix[boundary:]
            speech.extend(self._speech(part))
        return speech

    def finish(self) -> list[tuple[str | None, str]]:
        text, self._prefix = self._prefix, ""
        if self._closing_tool:
            return []
        if text in self._control_prefixes:
            self.has_leaked_call |= (
                self.tag != CLARIFICATION_TAG or text[1:] not in CLARIFICATION_BLOCKED_TOOLS
            )
            return []
        return self._speech(text)


class ActionTagProcessor(FrameProcessor):
    """Render action tags and keep textual tool calls out of speech."""

    def __init__(
        self,
        recover: Callable[[], Awaitable[None]] | None = None,
        control_prefixes: tuple[str, ...] = (),
        conversation_language: Callable[[], str] = lambda: "en",
    ) -> None:
        super().__init__()
        self._control_prefixes = control_prefixes
        self._conversation_language = conversation_language
        self._recover = recover
        self._recovered = False
        self._called = False
        self._reset()

    def _reset(self) -> None:
        self._parser = ActionTagParser(self._control_prefixes)
        self._sentence = -1

    async def _emit_text(self, speech: list[tuple[str | None, str]]) -> None:
        for tag, text in speech:
            if tag is not None:
                self._sentence += 1
                await self.push_frame(
                    RTVIServerMessageFrame(
                        data={"type": "action_tag", "tag": tag, "sentence_id": self._sentence}
                    )
                )
            await self.push_frame(LLMTextFrame(text))

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(
            frame, (UserStartedSpeakingFrame, InterruptionFrame, EagerEndOfTurnCancelFrame)
        ):
            if isinstance(frame, UserStartedSpeakingFrame):
                self._recovered = False
            self._called = False
            self._reset()
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._reset()
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._called = True
        elif isinstance(frame, LLMTextFrame):
            await self._emit_text(self._parser.feed(frame.text))
            return
        elif isinstance(frame, LLMFullResponseEndFrame):
            parser = self._parser
            await self._emit_text(parser.finish())
            await self.push_frame(frame, direction)
            # A call's start is a system frame and may overtake the reply's own frames.
            called, self._called = self._called, False
            needs_question = (
                parser.tag == CLARIFICATION_TAG
                and parser.first_tag is None
                and (not parser.has_leaked_call or self._recover is None)
            )
            if needs_question or (parser.has_leaked_call and not called and self._recover):
                await self._recover_reply(needs_question=needs_question)
            return
        await self.push_frame(frame, direction)

    async def _recover_reply(self, *, needs_question: bool) -> None:
        if self._recovered:
            logger.warning("The model wrote a tool call as text again; telling the user")
            line = (
                "Sorry, I missed that. Could you say it again?"
                if self._conversation_language().startswith("en")
                else NOT_DONE_LINE
            )
            await self.push_frame(TTSSpeakFrame(line))
            return
        self._recovered = True
        if needs_question:
            await self.push_frame(
                LLMMessagesAppendFrame(
                    messages=[
                        {
                            "role": "developer",
                            "content": (
                                "Your clarifying question was missing. Say the question now, "
                                "starting with <needs_clarification>. Wait for the user's answer."
                            ),
                        }
                    ],
                    run_llm=True,
                ),
                FrameDirection.UPSTREAM,
            )
        else:
            assert self._recover is not None
            await self._recover()
