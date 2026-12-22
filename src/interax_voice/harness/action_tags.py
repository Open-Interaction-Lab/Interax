"""Render one reply tag, with intended multi-job initialization exceptions."""

from collections.abc import Awaitable, Callable

from loguru import logger
from pipecat.frames.frames import (
    Frame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIServerMessageFrame

from .prompt.total_prompt import ACTION_TAGS

TAGS = tuple(f"<{tag}>" for tag in ACTION_TAGS)
# The prompt asks for an opening tag only, yet the model sometimes closes it XML-style.
CLOSING_TAGS = tuple(f"</{tag}>" for tag in ACTION_TAGS)
INITIALIZATION_TAGS = {"<start_job>", "<create_pending_job>"}
# Control text occasionally leaks into provider content instead of native tool_calls.
CONTROL_PREFIXES = (
    "<delegate_task",
    "<send_message",
    "<get_task",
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


class ActionTagProcessor(FrameProcessor):
    """Render intent tags before commands; only batch initialization may repeat a tag.

    A reply that wrote a tool call as text did nothing: the text is suppressed and no tool ran.
    With ``recover`` the model is asked once per user turn to make the call properly; when it
    writes text again, the user is told to ask again instead of being left waiting.
    """

    def __init__(
        self,
        recover: Callable[[], Awaitable[None]] | None = None,
        control_prefixes: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self._control_prefixes = (*CONTROL_PREFIXES, *control_prefixes)
        self._recover = recover
        self._recovered = False
        self._called = False
        self._reset()

    def _reset(self) -> None:
        self._prefix = ""
        self._tag = "<answer>"
        self._sentence = -1
        self._needs_tag = True
        self._first_tag: str | None = None
        self._command_text = False

    async def _emit_text(self, text: str) -> None:
        if not text.strip() and self._needs_tag:
            return
        if self._needs_tag:
            self._sentence += 1
            self._first_tag = self._first_tag or self._tag
            await self.push_frame(
                RTVIServerMessageFrame(
                    data={
                        "type": "action_tag",
                        "tag": self._tag,
                        "sentence_id": self._sentence,
                    }
                )
            )
            self._needs_tag = False
        await self.push_frame(LLMTextFrame(text))

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, (UserStartedSpeakingFrame, InterruptionFrame)):
            if isinstance(frame, UserStartedSpeakingFrame):
                self._recovered = False
            self._reset()
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._reset()
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._called = True
        elif isinstance(frame, LLMTextFrame):
            if self._command_text:
                return
            self._prefix += frame.text
            while self._prefix:
                if self._prefix.startswith("<"):
                    if any(self._prefix.startswith(prefix) for prefix in self._control_prefixes):
                        self._command_text = True
                        self._prefix = ""
                        logger.warning("Suppressed leaked tool markup in model speech content")
                        return
                    tag = next((tag for tag in TAGS if self._prefix.startswith(tag)), None)
                    if tag:
                        if self._sentence < 0 or (
                            self._first_tag in INITIALIZATION_TAGS and tag in INITIALIZATION_TAGS
                        ):
                            self._tag = tag
                            self._needs_tag = True
                        self._prefix = self._prefix[len(tag) :]
                        continue
                    closing = next(
                        (tag for tag in CLOSING_TAGS if self._prefix.startswith(tag)), None
                    )
                    if closing:
                        self._prefix = self._prefix[len(closing) :]
                        continue
                    if any(
                        tag.startswith(self._prefix)
                        for tag in (*TAGS, *CLOSING_TAGS, *self._control_prefixes)
                    ):
                        return
                boundary = self._prefix.find("<", 1)
                boundary = len(self._prefix) if boundary == -1 else boundary
                part, self._prefix = self._prefix[:boundary], self._prefix[boundary:]
                await self._emit_text(part)
            return
        elif isinstance(frame, LLMFullResponseEndFrame):
            if self._prefix:
                await self._emit_text(self._prefix)
                self._prefix = ""
            await self.push_frame(frame, direction)
            # A call's start is a system frame and may overtake the reply's own frames, so it
            # is counted up to the reply's end rather than from its start.
            called, self._called = self._called, False
            if self._command_text and not called and self._recover is not None:
                await self._make_the_call()
            return
        await self.push_frame(frame, direction)

    async def _make_the_call(self) -> None:
        """The reply's tool call was only text. Ask for it once; after that, say so."""
        if self._recovered:
            logger.warning("The model wrote a tool call as text again; telling the user")
            await self.push_frame(TTSSpeakFrame(NOT_DONE_LINE))
            return
        self._recovered = True
        assert self._recover is not None
        await self._recover()
