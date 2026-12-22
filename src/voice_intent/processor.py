"""Observe committed dialogue and append persistent preparation reports."""

from openai.types.chat import ChatCompletionUserMessageParam
from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import UserTurnMessageAddedMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

from interax_voice.live import OpenAILiveLLMService
from voice_intent.engine import VoiceIntent


class IntentContextProcessor(FrameProcessor):
    """Read finalized user text and deliver reports through the model's context interface."""

    def __init__(
        self,
        intent: VoiceIntent,
        *,
        user_aggregator: FrameProcessor,
        context: LLMContext,
        live: OpenAILiveLLMService | None = None,
    ):
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.intent, self.context, self.live = intent, context, live
        self.user_aggregator = user_aggregator
        self._delivered: set[str] = set()
        user_aggregator.add_event_handler(  # pyright: ignore[reportUnknownMemberType]
            "on_user_turn_message_added", self.on_user_message
        )
        intent.set_reporter(self.report)

    async def on_user_message(
        self,
        aggregator: FrameProcessor,
        message: UserTurnMessageAddedMessage,
    ) -> None:
        self.intent.turn("user", message.content)

    async def report(self, identity: str, message: ChatCompletionUserMessageParam) -> None:
        if identity in self._delivered:
            return
        frame = LLMMessagesAppendFrame(messages=[message], run_llm=False)
        if self.live is not None:
            # Live holds its own remote conversation; also retain the local trace history.
            await self.live.append_context(frame)
            self.context.add_messages([message])
        else:
            await self.user_aggregator.queue_frame(frame)
        self._delivered.add(identity)

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)


class IntentOutputProcessor(FrameProcessor):
    """Observe released model text before speech playback finishes."""

    def __init__(self, intent: VoiceIntent):
        super().__init__()  # pyright: ignore[reportUnknownMemberType]
        self.intent = intent
        self._text = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, (LLMFullResponseStartFrame, InterruptionFrame)):
                self._text = ""
            elif isinstance(frame, LLMTextFrame):
                self._text = (self._text + frame.text)[: self.intent.config.max_input_chars // 4]
            elif isinstance(frame, LLMFullResponseEndFrame):
                self.intent.generated_response(self._text)
                self._text = ""
        await self.push_frame(frame, direction)
