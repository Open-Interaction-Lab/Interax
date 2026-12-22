"""Pipecat side of the voice memory: recall into each user turn, write each finished turn back."""

from __future__ import annotations

import asyncio
import time
from typing import Any, cast

from loguru import logger
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    LLMContextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from voicemem import gate

from voice_mem.audio import TurnAudio
from voice_mem.config import NoTrace, Trace
from voice_mem.store import MemoryStore, Recall


class MemoryRecallProcessor(FrameProcessor):
    """Sits between the user aggregator and the LLM.

    For a context whose last message is the user's, it recalls memory and passes the LLM a
    copy of the context with the memory block in front of that message, so memory never
    enters the conversation history. Once the bot starts speaking it sends the turn's hits
    to the browser. Through the aggregators' events it also writes every answered turn, with
    all the bot said in it: a reply that called a tool is written once the tool has returned
    and the reply its result asked for has ended, so a tool turn's filler and answer go in
    one write.
    Recalls and writes are recorded in ``trace`` as counts and times; a recall's hits and
    memory block go in its ``content``, for the session recording only.
    With ``emotion`` or ``voiceprint`` (the session uses the memory's audio layer) it keeps
    each turn's user speech for the recall's speaker match and the write; the store uses it
    once the layer is loaded. With ``voiceprint`` the hits name the speaker.
    """

    def __init__(
        self,
        store: MemoryStore,
        user_aggregator: FrameProcessor,
        assistant_aggregator: FrameProcessor,
        *,
        session: str,
        timeout_s: float,
        trace: Trace | None = None,
        emotion: bool = False,
        voiceprint: bool = False,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.store = store
        self.session = session
        self.timeout_s = timeout_s
        self.trace: Trace = trace or NoTrace()
        # A speculative inference's recall, reused by the turn's confirmed inference.
        self.speculative_recall: tuple[str, Recall] | None = None
        self.hits_to_send: Recall | None = None
        # Each user turn is paired with the reply the user heard, then written as part of its
        # trace turn.
        self.user_text: str | None = None
        self.user_turn: int | None = None
        # What the bot has said in reply to the user turn, and why its write waits: tool calls
        # still running, a result that asked for another reply, or neither (nothing ended yet).
        self.reply: list[str] = []
        self.tools_running: set[str] = set()
        self.rerun_owed = False
        self.reply_ended = False
        self.turn_audio = TurnAudio() if emotion or voiceprint else None
        self.emotion = emotion
        self.voiceprint = voiceprint
        user_aggregator.add_event_handler("on_user_turn_started", self.on_user_turn_started)
        user_aggregator.add_event_handler("on_user_turn_stopped", self.on_user_turn_stopped)
        assistant_aggregator.add_event_handler(
            "on_assistant_turn_started", self.on_assistant_turn_started
        )
        assistant_aggregator.add_event_handler(
            "on_assistant_turn_stopped", self.on_assistant_turn_stopped
        )

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if self.turn_audio is not None:
            self.turn_audio.process(frame)
        # The LLM broadcasts its tool call frames; their upstream copies pass here.
        if direction == FrameDirection.UPSTREAM:
            await self.track_tool_call(frame)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            frame = await self.with_memory(frame)
        await self.push_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame) and self.hits_to_send is not None:
            recall, self.hits_to_send = self.hits_to_send, None
            # Upstream keeps the message off the LLM and TTS; RTVIObserver sends it either way.
            data = {
                "type": "memory_hits",
                "route": recall.route,
                "left": recall.left,
                "right": recall.right,
                **({"speaker": recall.speaker} if self.voiceprint else {}),
            }
            await self.push_frame(RTVIServerMessageFrame(data=data), FrameDirection.UPSTREAM)

    async def with_memory(self, frame: LLMContextFrame) -> LLMContextFrame:
        """Return ``frame`` with the recalled memory, or unchanged when there is none."""
        messages = frame.context.messages
        last = messages[-1] if messages else None
        role = last.get("role") if isinstance(last, dict) else None
        # A tool rerun continues its turn; any other context starts a new reply.
        if role != "tool":
            self.hits_to_send = None
        # Tool reruns and background notes (developer messages) recall nothing.
        if not isinstance(last, dict) or role != "user":
            return frame
        text = last.get("content")
        if not isinstance(text, str) or not text.strip():
            return frame
        # Only a speculation's confirmed inference may reuse its recall: a later turn with
        # the same words must see deletions, clears and new writes.
        cached, self.speculative_recall = self.speculative_recall, None
        if cached is not None and cached[0] == text:
            recall = cached[1]
        else:
            recall = await self.recall(text)
            if recall is None:
                return frame
        if frame.speculation:
            self.speculative_recall = (text, recall)
        self.hits_to_send = recall if recall.left or recall.right else None
        if not recall.context:
            return frame
        content = f"{recall.context}\n\n{text}"
        message = cast(LLMContextMessage, {"role": "user", "content": content})
        context = LLMContext(
            messages=[*messages[:-1], message],
            tools=frame.context.tools,
            tool_choice=frame.context.tool_choice,
        )
        return LLMContextFrame(context=context, speculation=frame.speculation)

    async def recall(self, text: str) -> Recall | None:
        """Recall within the timeout; a slow or failed recall answers the turn without memory."""
        started = time.time()
        try:
            audio = self.turn_audio.current() if self.turn_audio is not None else b""
            recall = await asyncio.wait_for(
                self.store.recall(text, audio, emotion=self.emotion, voiceprint=self.voiceprint),
                self.timeout_s,
            )
        except TimeoutError:
            logger.warning(
                f"Memory recall in session {self.session} timed out after "
                f"{self.timeout_s * 1000:.0f}ms; replying without memory"
            )
            self.trace.record("memory", "recall", started, time.time(), outcome="timeout")
            return None
        # Any recall failure must leave the turn intact.
        except Exception as error:
            logger.warning(
                f"Memory recall in session {self.session} failed: {error!r}; "
                "replying without memory"
            )
            self.trace.record("memory", "recall", started, time.time(), outcome="failed")
            return None
        if recall is not None:
            self.trace.record(
                "memory",
                "recall",
                started,
                time.time(),
                content={
                    "query": text,
                    "facts": recall.left,
                    "notes": recall.right,
                    "speaker": recall.speaker,
                    "block": recall.context,
                },
                outcome="ok",
                route=recall.route,
                num_facts=len(recall.left),
                num_notes=len(recall.right),
            )
            logger.info(
                f"Memory recall in session {self.session}: route {recall.route}, "
                f"{len(recall.left)} facts, {len(recall.right)} profile notes, "
                f"{recall.elapsed_ms:.0f}ms"
            )
        return recall

    async def track_tool_call(self, frame: Frame) -> None:
        """Follow the reply's tool calls, and write the turn once the last one settles it."""
        if isinstance(frame, FunctionCallsStartedFrame):
            self.tools_running.update(call.tool_call_id for call in frame.function_calls)
        elif isinstance(frame, FunctionCallResultFrame):
            if frame.properties is not None and not frame.properties.is_final:
                return
            self.tools_running.discard(frame.tool_call_id)
            # As the assistant aggregator decides whether the result runs the LLM again.
            if frame.properties is not None and frame.properties.run_llm is not None:
                rerun = frame.properties.run_llm
            else:
                rerun = frame.run_llm if frame.run_llm is not None else True
            self.rerun_owed = self.rerun_owed or (bool(frame.result) and rerun)
            await self.write_when_settled()
        elif isinstance(frame, FunctionCallCancelFrame):
            self.tools_running.discard(frame.tool_call_id)
            # Only a call's own timeout runs the LLM after it.
            self.rerun_owed = self.rerun_owed or frame.run_llm
            await self.write_when_settled()

    async def write_when_settled(self) -> None:
        if self.reply_ended and not self.tools_running and not self.rerun_owed:
            await self.write_turn()

    async def on_user_turn_started(self, aggregator: FrameProcessor, strategy: Any) -> None:
        # A confirmed speculation sends no second inference, so its recall is dropped here.
        self.speculative_recall = None
        if self.turn_audio is not None:
            self.turn_audio.start_turn()

    async def on_user_turn_stopped(
        self, aggregator: FrameProcessor, strategy: Any, message: UserTurnStoppedMessage
    ) -> None:
        # A tool turn still waiting for its answer keeps what was said so far.
        if self.reply_ended:
            await self.write_turn()
        self.user_text = (message.content or "").strip() or None
        self.user_turn = self.trace.turn
        if self.turn_audio is not None:
            self.turn_audio.stop_turn()

    async def on_assistant_turn_started(self, aggregator: FrameProcessor) -> None:
        # A result reaches the assistant aggregator, and runs the LLM, only after the reply
        # that called the tool has ended, so the next reply to start is the one it owes.
        self.rerun_owed = False

    async def on_assistant_turn_stopped(
        self, aggregator: FrameProcessor, message: AssistantTurnStoppedMessage
    ) -> None:
        self.reply.append(message.content)
        if not message.interrupted and (self.tools_running or self.rerun_owed):
            self.reply_ended = True
            return
        await self.write_turn()

    async def write_turn(self) -> None:
        """Write the user turn with the bot's reply to it, then start over."""
        user_text, self.user_text = self.user_text, None
        reply = "".join(self.reply)
        self.reply, self.tools_running, self.rerun_owed, self.reply_ended = [], set(), False, False
        audio = self.turn_audio.take() if self.turn_audio is not None else b""
        # A reply with no user turn before it is a background announcement: not written.
        if user_text is None or gate.is_backchannel(user_text):
            return
        self.store.write(
            user_text,
            reply,
            self.session,
            self.trace,
            self.user_turn,
            audio,
            emotion=self.emotion,
            voiceprint=self.voiceprint,
        )

    async def cleanup(self):
        await super().cleanup()
        self.store.flush()
