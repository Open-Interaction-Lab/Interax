"""OpenAI GPT-Live service over the Live API WebSocket transport."""

from __future__ import annotations

import asyncio
import base64
import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from loguru import logger
from openai import AsyncOpenAI, OpenAIError
from openai.resources.live.live import AsyncLiveConnection, AsyncLiveConnectionManager
from openai.types.live.commentary_append_event_param import CommentaryAppendEventParam
from openai.types.live.error_event import ErrorEvent
from openai.types.live.function_tool_param import FunctionToolParam
from openai.types.live.initial_item_param import InitialItemParam
from openai.types.live.input_transcript_delta_event import InputTranscriptDeltaEvent
from openai.types.live.output_audio_delta_event import OutputAudioDeltaEvent
from openai.types.live.output_transcript_delta_event import OutputTranscriptDeltaEvent
from openai.types.live.response_event import ResponseEvent
from openai.types.live.session_closed_event import SessionClosedEvent
from openai.types.live.session_start_event_param import SessionStartEventParam
from openai.types.live.session_started_event import SessionStartedEvent
from openai.types.live.session_updated_event import SessionUpdatedEvent
from openai.types.live.thinking_append_event_param import ThinkingAppendEventParam
from pipecat.audio.utils import create_stream_resampler, is_silence
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    ControlFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMServiceMetadataFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    ProposedUserStartedSpeakingFrame,
    ProposedUserStoppedSpeakingFrame,
    StartFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import (
    LLMContext,
    LLMContextMessage,
    LLMSpecificMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor, FrameProcessorSetup
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings
from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies
from pipecat.utils.time import time_now_iso8601
from websockets.exceptions import ConnectionClosed

from interax_voice.harness.action_tags import CLARIFICATION_TAG, ActionTagParser

OPENAI_SAMPLE_RATE = 24000
TRANSCRIPT_IDLE_SECONDS = 1.2
RESPONSE_IDLE_SECONDS = 2.0
# The Live speech stream can remain silent after a user turn without sending a terminal event.
FIRST_OUTPUT_TIMEOUT_SECONDS = 10.0
LIVE_DELEGATION_INSTRUCTIONS = (
    "Handle spoken conversation naturally. Delegate all requested artifact creation, changes, "
    "and task operations to the Responses backend. Ask for essential missing information before "
    "execution. Let the user finish specifying the task. Never claim work started or completed "
    "without a confirmed tool result. Read back the actual backend status accurately."
)
RESPONSES_INSTRUCTIONS = (
    "You coordinate InteraX A2A tools. Use the conversation to resolve references, but send only "
    "a concise, self-contained task request in send_message.message. Never forward a transcript, "
    "chat log, greetings, or assistant claims as the task. Retain all user constraints, including "
    "topic, page count, audience, and purpose. If an essential detail is unresolved, ask the user "
    "before starting work. Do not interpret pauses or unfinished phrases as authorization. "
    "Select the agent and skill from Registered A2A agent capabilities. For new work explicitly "
    "select the advertised skill that matches the requested artifact. For presentations retain "
    "the requested number of separate slides/pages. Never invent an agent, skill, or ID. "
    "Use returned context_id/task_id for follow-up information or modifications to the same "
    "work, omitting skill when continuing. Avoid starting duplicate tasks. Use get_task or "
    "cancel_task for status or cancellation. Tool results are authoritative. Once send_message "
    "is accepted, updates arrive automatically, so do not poll get_task. Assistant speech "
    "is not evidence of execution. Ask a brief clarification when needed and report actual "
    "tool status accurately. Keep spoken responses brief."
)


@dataclass
class LLMResponsePendingFrame(ControlFrame):
    """A model-managed turn is awaiting its first output or has stopped waiting."""

    pending: bool


@dataclass(kw_only=True, eq=False)
class LiveResponseWait:
    turn_id: int
    timer: asyncio.Task[None] | None = None


@dataclass(kw_only=True)
class LiveDelegatedResponse:
    turn_id: int
    delegation_id: str | None
    pending_calls: set[str] = field(default_factory=set)
    has_tools: bool = False
    is_completed: bool = False
    should_reply: bool = False
    is_interrupted: bool = False


class OpenAILiveLLMService(LLMService[Any]):
    """Stream voice and execute structured Responses tools through the session A2A interface."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        voice: str,
        backend_agent: str,
        system_instruction: str,
        backend_skill: str | None = None,
        use_external_asr: bool = False,
        delegation_model: str = "gpt-6-luna",
    ) -> None:
        super().__init__(
            settings=LLMSettings(
                model=model,
                system_instruction=system_instruction,
                temperature=None,
                max_tokens=None,
                top_p=None,
                top_k=None,
                frequency_penalty=None,
                presence_penalty=None,
                seed=None,
                filter_incomplete_user_turns=None,
                user_turn_completion_config=None,
            )
        )
        self.api_key = api_key
        self.base_url = base_url
        self.backend_agent = backend_agent
        self.backend_skill = backend_skill
        self.use_external_asr = use_external_asr
        self.delegation_model = delegation_model
        self._tool_schemas: list[FunctionToolParam] = []
        self._delegation_turns: dict[str, int] = {}
        self._active_responses: dict[str | None, str] = {}
        self._responses: dict[str, LiveDelegatedResponse] = {}
        self._pending_calls: dict[str, str] = {}
        self._sending_calls: set[str] = set()
        self._model = model
        self._voice = voice
        self._client: AsyncOpenAI | None = None
        self._manager: AsyncLiveConnectionManager | None = None
        self._connection: AsyncLiveConnection | None = None
        self._receiver: asyncio.Task[None] | None = None
        self._session_started = asyncio.Event()
        self._startup_error = ""
        self._context = LLMContext()
        self._initial_history: list[InitialItemParam] = []
        self._sent_context: set[tuple[str, str]] = set()
        self._resampler = create_stream_resampler()
        self._input_transcript = ""
        # Complete transcript prefixes Live itself has heard or said, by role.
        self._live_words: dict[str, deque[str]] = {
            "user": deque(maxlen=128),
            "assistant": deque(maxlen=128),
        }
        self._output_text = ""
        self._output_tags = ActionTagParser()
        self._delegations: deque[str] = deque(maxlen=128)
        # Keep transcript assembly independent of the base class's speaking flags.
        self._input_turn_active = False
        self._assistant_speaking = False
        self._turn_id = 0
        self._received_output_for_input = False
        self._pending_response: LiveResponseWait | None = None
        self._response_retry_count = 0
        self._response_end_task: asyncio.Task[None] | None = None
        self._transcript_end_task: asyncio.Task[None] | None = None

    async def setup(self, setup: FrameProcessorSetup) -> None:
        await super().setup(setup)
        self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        self._manager = self._client.live.connect(max_retries=0)
        self._connection = await self._manager.__aenter__()
        self._receiver = self.create_task(self.receive_events(), "openai_live_events")
        event: SessionStartEventParam = {
            "type": "session.start",
            "session": {
                "model": self._model,
                "instructions": "\n\n".join(
                    part
                    for part in (
                        self._settings.system_instruction or "",
                        LIVE_DELEGATION_INSTRUCTIONS,
                    )
                    if part
                ),
                "delegation": {
                    "type": "responses",
                    "responses": {
                        "model": self.delegation_model,
                        "instructions": self.delegation_instructions(),
                        "parallel_tool_calls": False,
                        "tools": self._tool_schemas,
                    },
                },
                "audio": {
                    "format": {"type": "audio/pcm", "rate": OPENAI_SAMPLE_RATE},
                    "output": {"voice": self._voice},
                },
                "input": self._initial_history,
            },
        }
        await self._connection.send(event)
        await asyncio.wait_for(self._session_started.wait(), timeout=20)
        if self._startup_error:
            raise RuntimeError(f"OpenAI Live session failed: {self._startup_error}")

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        for direction in (FrameDirection.DOWNSTREAM, FrameDirection.UPSTREAM):
            await self.push_frame(self.service_metadata_frame(), direction)

    def service_metadata_frame(self) -> LLMServiceMetadataFrame:
        return LLMServiceMetadataFrame(
            service_name=self.name,
            is_realtime_service=True,
            user_turn_strategies=ExternalUserTurnStrategies(
                enable_interruptions=not self.use_external_asr
            ),
        )

    def set_initial_history(self, messages: Sequence[LLMContextMessage]) -> None:
        self._initial_history = []
        for message in messages:
            if isinstance(message, LLMSpecificMessage):
                continue
            role, content = message.get("role"), message.get("content")
            if not isinstance(content, str) or not content.strip():
                continue
            if role == "assistant":
                self._initial_history.append(
                    {
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content}],
                    }
                )
            elif role == "developer":
                self._initial_history.append(
                    {
                        "role": "developer",
                        "content": [{"type": "input_text", "text": content}],
                    }
                )
            elif role == "user":
                self._initial_history.append(
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": content}],
                    }
                )
            else:
                continue
            self._sent_context.add((str(role), content))

    def set_context(self, context: LLMContext) -> None:
        self._context = context
        self._tool_schemas = (
            [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": {
                        "type": "object",
                        "properties": tool.properties,
                        "required": tool.required,
                    },
                }
                for tool in context.tools.standard_tools
            ]
            if context.tools
            else []
        )

    async def run_inference(
        self,
        context: LLMContext,
        max_tokens: int | None = None,
        system_instruction: str | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> str | None:
        raise RuntimeError("GPT-Live sessions generate responses from streaming audio input")

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InterruptionFrame):
            await self.finish_response()
            await self.push_frame(frame, direction)
            return
        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, LLMContextFrame):
            connection = self._connection
            assert connection is not None
            previous_schemas = self._tool_schemas
            self.set_context(frame.context)
            if previous_schemas != self._tool_schemas:
                await connection.send(
                    {
                        "type": "session.update",
                        "session": {
                            "delegation": {
                                "type": "responses",
                                "responses": {
                                    "tools": self._tool_schemas,
                                },
                            }
                        },
                    }
                )
            await self.append_new_context(frame.context.messages)
        elif isinstance(frame, InputAudioRawFrame):
            await self.send_audio(frame)
        elif isinstance(frame, LLMMessagesAppendFrame):
            await self.append_context(frame)
        elif isinstance(frame, VADUserStartedSpeakingFrame) and self.use_external_asr:
            await self.start_user_turn()
            await self.finish_user_turn_now()
            await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, VADUserStoppedSpeakingFrame) and self.use_external_asr:
            await self.expect_pending_response()
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)
            await self.push_frame(frame, direction)
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self.close_live_session()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def push_frame(self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM):
        if (
            isinstance(frame, LLMTextFrame)
            or isinstance(frame, LLMFullResponseStartFrame)
            or isinstance(frame, LLMFullResponseEndFrame)
        ):
            frame.skip_tts = True
        if isinstance(frame, FunctionCallResultFrame):
            await self.send_delegation_result(frame)
        elif isinstance(frame, FunctionCallCancelFrame):
            response_id = self._pending_calls.get(frame.tool_call_id)
            if response_id is not None and frame.tool_call_id not in self._sending_calls:
                if not frame.run_llm:
                    self._responses[response_id].is_interrupted = True
                await self.send_delegation_result(
                    FunctionCallResultFrame(
                        function_name=frame.function_name,
                        tool_call_id=frame.tool_call_id,
                        arguments={},
                        result={"status": "cancelled", "error": "Tool call cancelled or timed out"},
                    )
                )
        await super().push_frame(frame, direction)

    async def cleanup(self) -> None:
        await self.close_live_session()
        await super().cleanup()

    async def receive_events(self) -> None:
        connection = self._connection
        assert connection is not None
        events = aiter(connection)
        while True:
            try:
                event = await anext(events)
            except StopAsyncIteration:
                break
            except (OpenAIError, ConnectionClosed, OSError, TimeoutError, ValueError) as error:
                await self.finish_live_turns()
                self._startup_error = type(error).__name__
                self._session_started.set()
                await self.push_error(
                    "OpenAI Live connection failed", exception=error, force_treat_as_permanent=True
                )
                return
            if isinstance(event, SessionStartedEvent):
                self._session_started.set()
            elif isinstance(event, SessionUpdatedEvent):
                continue
            elif isinstance(event, InputTranscriptDeltaEvent):
                await self.process_input_transcript_delta(event.delta)
            elif isinstance(event, OutputTranscriptDeltaEvent):
                await self.process_output_transcript_delta(event.delta)
            elif isinstance(event, OutputAudioDeltaEvent):
                await self.process_output_audio_delta(event.delta)
            elif isinstance(event, ResponseEvent):
                await self.process_response_event(event)
            elif isinstance(event, SessionClosedEvent):
                break
            elif isinstance(event, ErrorEvent):
                await self.finish_live_turns()
                self._startup_error = event.error.message.strip() or (
                    f"OpenAI Live error: {event.error.code}"
                    if event.error.code.strip()
                    else "OpenAI Live session failed"
                )
                self._session_started.set()
                await self.push_error(self._startup_error, force_treat_as_permanent=True)
                return
        await self.finish_live_turns()
        self._startup_error = "OpenAI Live connection closed unexpectedly"
        self._session_started.set()
        await self.push_error(self._startup_error, force_treat_as_permanent=True)

    async def send_audio(self, frame: InputAudioRawFrame) -> None:
        connection = self._connection
        resampler = self._resampler
        assert connection is not None and resampler is not None
        if frame.num_channels != 1:
            raise ValueError("OpenAI Live requires mono audio input")
        audio = await resampler.resample(frame.audio, frame.sample_rate, OPENAI_SAMPLE_RATE)
        if not audio:
            return
        await connection.send(
            {"type": "session.input_audio.append", "audio": base64.b64encode(audio).decode("ascii")}
        )

    async def append_live_context(
        self, content: str, *, should_speak: bool, delegation_id: str | None
    ) -> None:
        connection = self._connection
        assert connection is not None
        # Live limits each append to 500 tokens. UTF-8 bytes bound
        # byte-level token counts conservatively, including CJK and emoji.
        max_chunk_bytes = 500
        encoded = content.encode("utf-8")
        offset = 0
        while True:
            chunk = encoded[offset : offset + max_chunk_bytes].decode("utf-8", errors="ignore")
            offset += len(chunk.encode("utf-8"))
            # Only request speech after the complete update is available.
            event: CommentaryAppendEventParam | ThinkingAppendEventParam
            if should_speak and offset == len(encoded):
                event = {
                    "type": "session.commentary.append",
                    "content": chunk,
                    "delegation_id": delegation_id,
                }
            else:
                event = {
                    "type": "session.thinking.append",
                    "content": chunk,
                    "delegation_id": delegation_id,
                }
            await connection.send(event)
            if offset == len(encoded):
                return

    async def append_context(self, frame: LLMMessagesAppendFrame) -> None:
        message = "\n".join(
            f"{entry.get('role', 'user')}: {entry.get('content', '')}"
            for entry in frame.messages
            if not isinstance(entry, LLMSpecificMessage)
        )
        if not message.strip():
            return
        await self.append_live_context(
            message, should_speak=bool(frame.run_llm), delegation_id=None
        )
        connection = self._connection
        assert connection is not None
        await connection.send(
            {
                "type": "response.item.create",
                "item": {
                    "type": "message",
                    "role": "developer",
                    "content": message,
                },
            }
        )
        self._sent_context.update(
            (str(entry.get("role", "user")), str(entry.get("content", "")))
            for entry in frame.messages
            if not isinstance(entry, LLMSpecificMessage)
        )

    def without_live_words(self, role: str, content: str) -> str:
        """Drop what Live itself heard or said, keeping a note added before it, such as memory.

        Repeating the conversation to Live in the middle of a reply can make it promise work
        without delegating it.
        """
        known = self._live_words.get(role, ())
        note, separator, words = content.rpartition("\n\n")
        if "".join(content.split()) in known:
            return ""
        return note if separator and note and "".join(words.split()) in known else content

    def remember_live_words(self, role: str, content: str) -> None:
        normalized = "".join(content.split())
        if normalized:
            self._live_words[role].append(normalized)

    async def append_new_context(self, messages: Sequence[LLMContextMessage]) -> None:
        for message in messages:
            if isinstance(message, LLMSpecificMessage):
                continue
            role = message.get("role", "user")
            content = message.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                continue
            content = self.without_live_words(role, content)
            signature = (role, content)
            if not content or signature in self._sent_context:
                continue
            await self.append_live_context(
                f"{role}: {content}", should_speak=False, delegation_id=None
            )
            connection = self._connection
            assert connection is not None
            await connection.send(
                {
                    "type": "response.item.create",
                    "item": {
                        "type": "message",
                        "role": "developer",
                        "content": f"Framework context ({role}): {content}",
                    },
                }
            )
            self._sent_context.add(signature)

    async def process_input_transcript_delta(self, delta: str) -> None:
        if not self._input_turn_active:
            if not delta.strip():
                return
            self._input_turn_active = True
            if not self.use_external_asr:
                await self.start_user_turn()
                await self.broadcast_frame(ProposedUserStartedSpeakingFrame)
        self._input_transcript += delta
        self.remember_live_words("user", self._input_transcript)
        if not self.use_external_asr:
            self._received_output_for_input = False
            await self.push_frame(
                InterimTranscriptionFrame(
                    self._input_transcript,
                    "openai-live",
                    time_now_iso8601(),
                    language=None,
                )
            )
        await self.cancel_transcript_timer()
        self._transcript_end_task = self.create_task(self.finish_user_turn_after_silence())

    async def cancel_transcript_timer(self) -> None:
        task = self._transcript_end_task
        if task is not None and task is not asyncio.current_task():
            self._transcript_end_task = None
            await self.cancel_task(task)

    async def finish_user_turn_after_silence(self) -> None:
        try:
            await asyncio.sleep(TRANSCRIPT_IDLE_SECONDS)
            await self.finish_user_turn_now()
        finally:
            if self._transcript_end_task is asyncio.current_task():
                self._transcript_end_task = None

    async def process_output_transcript_delta(self, delta: str) -> None:
        await self.begin_assistant_response()
        self._output_text += delta
        self.remember_live_words("assistant", self._output_text)
        self._output_tags.feed(delta)
        if (
            self._input_turn_active
            and not self.use_external_asr
            and self._output_tags.first_tag == CLARIFICATION_TAG
        ):
            # A question starts a new exchange even while the input silence timer is open.
            await self.finish_user_turn_now()
        llm_text = LLMTextFrame(delta)
        llm_text.includes_inter_frame_spaces = True
        llm_text.skip_tts = True
        await self.push_frame(llm_text)
        await self.schedule_response_end()

    async def process_output_audio_delta(self, encoded: str) -> None:
        audio = base64.b64decode(encoded)
        # Live streams silence between answers, so only audible audio counts as speech.
        audible = not is_silence(audio)
        if audible:
            await self.begin_assistant_response()
        await self.push_frame(OutputAudioRawFrame(audio, OPENAI_SAMPLE_RATE, 1))
        if audible:
            await self.schedule_response_end()

    def has_pending_tools(self, turn_id: int) -> bool:
        # Each tool response needs both its final outputs and response.completed.
        return any(
            response.turn_id == turn_id and response.has_tools
            for response in self._responses.values()
        )

    async def expect_pending_response(
        self, *, tool_continuation: bool = False
    ) -> LiveResponseWait | None:
        previous_wait = self._pending_response
        if not tool_continuation and (previous_wait is not None or self._received_output_for_input):
            return previous_wait
        wait = LiveResponseWait(turn_id=self._turn_id)
        self._pending_response = wait
        if not tool_continuation:
            self.start_response_timer(wait)
        if previous_wait is None:
            await self.push_frame(LLMResponsePendingFrame(pending=True))
        elif previous_wait.timer is not None and previous_wait.timer is not asyncio.current_task():
            await self.cancel_task(previous_wait.timer)
        return wait

    def start_response_timer(self, wait: LiveResponseWait | None) -> None:
        if (
            wait is not None
            and wait is self._pending_response
            and not self.has_pending_tools(wait.turn_id)
        ):
            wait.timer = self.create_task(self.expire_pending_response(wait))

    async def expire_pending_response(self, wait: LiveResponseWait) -> None:
        while True:
            await asyncio.sleep(FIRST_OUTPUT_TIMEOUT_SECONDS)
            if wait is not self._pending_response or wait.turn_id != self._turn_id:
                return
            if self.has_pending_tools(wait.turn_id):
                # Keep the pending frame set until the protocol can continue this response.
                wait.timer = None
                return
            connection = self._connection
            if (
                self._response_retry_count
                or connection is None
                or any(
                    response.turn_id == wait.turn_id and not response.is_completed
                    for response in self._responses.values()
                )
            ):
                logger.warning("OpenAI Live response timed out before producing output")
                break
            self._response_retry_count += 1
            logger.warning("OpenAI Live produced no response; requesting one retry")
            try:
                await connection.send({"type": "response.create"})
            except (OpenAIError, ConnectionClosed, OSError, TimeoutError, ValueError) as error:
                logger.warning("OpenAI Live response retry failed: {}", type(error).__name__)
                if wait is self._pending_response and wait.turn_id == self._turn_id:
                    await self.finish_pending_response(wait)
                    await self.push_error("OpenAI Live response retry failed", exception=error)
                return
        message = (
            "OpenAI Live response timed out after retry"
            if self._response_retry_count
            else "OpenAI Live response timed out before producing output"
        )
        await self.finish_pending_response(wait)
        if wait.turn_id == self._turn_id:
            await self.push_error(message)

    async def finish_pending_response(self, wait: LiveResponseWait | None) -> None:
        if wait is None or wait is not self._pending_response:
            return
        self._pending_response = None
        if wait.timer is not None and wait.timer is not asyncio.current_task():
            await self.cancel_task(wait.timer)
        if self._pending_response is None:
            await self.push_frame(LLMResponsePendingFrame(pending=False))

    async def begin_assistant_response(self) -> None:
        wait = self._pending_response
        self._received_output_for_input = True
        if not self._assistant_speaking:
            self._assistant_speaking = True
            self._output_text = ""
            self._output_tags = ActionTagParser()
            await self.push_frame(LLMFullResponseStartFrame())
            await self.push_frame(BotStartedSpeakingFrame())
        await self.finish_pending_response(wait)

    async def start_user_turn(self) -> None:
        self._turn_id += 1
        self._response_retry_count = 0
        self._received_output_for_input = False
        await self.finish_response()

    async def finish_user_turn_now(self) -> None:
        if not self._input_turn_active:
            return
        turn_id = self._turn_id
        text = self._input_transcript
        self._input_transcript = ""
        self._input_turn_active = False
        await self.cancel_transcript_timer()
        if not self.use_external_asr:
            if turn_id == self._turn_id:
                await self.expect_pending_response()
            # The upstream aggregator commits user history; downstream consumers show captions.
            for direction in (FrameDirection.UPSTREAM, FrameDirection.DOWNSTREAM):
                await self.push_frame(
                    TranscriptionFrame(
                        text,
                        "openai-live",
                        time_now_iso8601(),
                        language=None,
                        finalized=True,
                    ),
                    direction,
                )
            await self.broadcast_frame(ProposedUserStoppedSpeakingFrame)

    async def schedule_response_end(self) -> None:
        if self._response_end_task is not None:
            await self.cancel_task(self._response_end_task)
        self._response_end_task = self.create_task(self.finish_response_after_silence())

    async def finish_response_after_silence(self) -> None:
        await asyncio.sleep(RESPONSE_IDLE_SECONDS)
        await self.finish_response(release_pending=False)

    async def finish_response(self, *, release_pending: bool = True) -> None:
        if release_pending:
            await self.finish_pending_response(self._pending_response)
        if (
            self._response_end_task is not None
            and self._response_end_task is not asyncio.current_task()
        ):
            await self.cancel_task(self._response_end_task)
        self._response_end_task = None
        if self._assistant_speaking:
            self._assistant_speaking = False
            await self.push_frame(LLMFullResponseEndFrame())
            await self.push_frame(BotStoppedSpeakingFrame())

    def delegation_instructions(self) -> str:
        instructions = f"{self._settings.system_instruction or ''}\n{RESPONSES_INSTRUCTIONS}"
        if self.backend_agent:
            instructions += f" Preferred agent: {self.backend_agent}."
        if self.backend_skill is not None:
            instructions += f" Use skill {self.backend_skill} for new work in this deployment."
        return instructions

    async def process_response_event(self, event: ResponseEvent) -> None:
        payload = event.event
        event_type = payload.get("type")
        delegation_id = event.delegation_id
        if event_type == "session.delegation.created":
            if delegation_id is not None:
                self._delegation_turns.setdefault(delegation_id, self._turn_id)
            logger.info("OpenAI Live delegation created: {}", delegation_id)
            return
        if event_type in {
            "response.created",
            "response.completed",
            "response.failed",
            "response.incomplete",
        }:
            snapshot = payload.get("response")
            if not isinstance(snapshot, dict) or not isinstance(snapshot.get("id"), str):
                return
            response_id = snapshot["id"]
            response = self._responses.get(response_id)
            if event_type == "response.created":
                if response is None:
                    turn_id = (
                        self._delegation_turns.setdefault(delegation_id, self._turn_id)
                        if delegation_id is not None
                        else self._turn_id
                    )
                    self._active_responses[delegation_id] = response_id
                    self._responses[response_id] = LiveDelegatedResponse(
                        turn_id=turn_id, delegation_id=delegation_id
                    )
                return
            if response is None:
                if event_type != "response.completed":
                    await self.push_error("OpenAI Live delegated response failed")
                return
            if event_type == "response.completed" and response.has_tools:
                if self._active_responses.get(response.delegation_id) == response_id:
                    self._active_responses.pop(response.delegation_id)
                response.is_completed = True
                await self.continue_response(response_id)
                return
            failed = event_type != "response.completed"
            await self.retire_response(response_id, failed=failed)
            if failed:
                await self.push_error("OpenAI Live delegated response failed")
            return
        if event_type != "response.output_item.done":
            return
        item = payload.get("item")
        if not isinstance(item, dict) or item.get("type") != "function_call":
            return
        call_id, name, arguments = item.get("call_id"), item.get("name"), item.get("arguments")
        if isinstance(call_id, str) and call_id in self._delegations:
            return
        response_id = payload.get("response_id", self._active_responses.get(delegation_id))
        if (
            not isinstance(call_id, str)
            or not isinstance(name, str)
            or not isinstance(arguments, str)
            or not isinstance(response_id, str)
            or response_id not in self._responses
        ):
            raise ValueError(
                "Live function call requires a response and string call_id, name and arguments"
            )
        self._delegations.append(call_id)
        self._pending_calls[call_id] = response_id
        response = self._responses[response_id]
        response.has_tools = True
        response.pending_calls.add(call_id)
        try:
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                raise ValueError("Tool arguments must be a JSON object")
        except (json.JSONDecodeError, ValueError) as error:
            await self.send_delegation_result(
                FunctionCallResultFrame(
                    function_name=name,
                    tool_call_id=call_id,
                    arguments={},
                    result={"error": str(error)},
                )
            )
            return
        await self.run_function_calls(
            [
                FunctionCallFromLLM(
                    function_name=name,
                    tool_call_id=call_id,
                    arguments=parsed,
                    context=self._context,
                ),
            ]
        )

    async def retire_response(self, response_id: str, *, failed: bool) -> None:
        response = self._responses.pop(response_id, None)
        if response is None:
            return
        delegation_id = response.delegation_id
        if self._active_responses.get(delegation_id) == response_id:
            self._active_responses.pop(delegation_id)
        if delegation_id is not None and delegation_id not in self._active_responses:
            self._delegation_turns.pop(delegation_id, None)
        for call_id in response.pending_calls:
            self._pending_calls.pop(call_id, None)
        if (
            failed
            and response.turn_id == self._turn_id
            and not self.has_pending_tools(response.turn_id)
        ):
            await self.finish_pending_response(self._pending_response)

    async def send_delegation_result(self, frame: FunctionCallResultFrame) -> None:
        connection = self._connection
        call_id = frame.tool_call_id
        response_id = self._pending_calls.get(call_id)
        if connection is None or response_id is None or call_id in self._sending_calls:
            return
        if frame.properties is not None and not frame.properties.is_final:
            return
        self._sending_calls.add(call_id)
        try:
            await connection.send(
                {
                    "type": "response.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps(frame.result, ensure_ascii=False),
                    },
                }
            )
        except (
            asyncio.CancelledError,
            OpenAIError,
            ConnectionClosed,
            OSError,
            TypeError,
            ValueError,
        ) as error:
            # A missing output prevents this response from ever reaching continuation.
            response = self._responses.get(response_id)
            await self.retire_response(response_id, failed=True)
            if (
                response is not None
                and response.turn_id == self._turn_id
                and not isinstance(error, asyncio.CancelledError)
            ):
                await self.push_error("OpenAI Live response continuation failed", exception=error)
            raise
        finally:
            self._sending_calls.remove(call_id)
        if self._pending_calls.pop(call_id, None) is None:
            return
        response = self._responses[response_id]
        if frame.properties is None or frame.properties.run_llm is not False:
            response.should_reply = True
        response.pending_calls.remove(call_id)
        await self.continue_response(response_id)

    async def continue_response(self, response_id: str) -> None:
        response = self._responses[response_id]
        if not response.is_completed or response.pending_calls:
            return
        connection = self._connection
        assert connection is not None
        self._responses.pop(response_id)
        wait = None
        if response.turn_id == self._turn_id:
            if response.should_reply and not response.is_interrupted:
                wait = await self.expect_pending_response(tool_continuation=True)
            elif not self.has_pending_tools(response.turn_id):
                await self.finish_pending_response(self._pending_response)
        # Live delegates no further request until this one is continued, even without a reply.
        try:
            await connection.send({"type": "response.create"})
        except (OpenAIError, ConnectionClosed, OSError, TimeoutError, ValueError) as error:
            await self.finish_pending_response(wait)
            if response.turn_id == self._turn_id:
                await self.push_error("OpenAI Live response continuation failed", exception=error)
            raise
        self.start_response_timer(wait)

    async def finish_live_turns(self) -> None:
        self._input_turn_active = False
        self._input_transcript = ""
        self._delegation_turns.clear()
        self._active_responses.clear()
        self._responses.clear()
        self._pending_calls.clear()
        await self.cancel_transcript_timer()
        await self.finish_response()

    async def close_live_session(self) -> None:
        receiver, self._receiver = self._receiver, None
        if receiver is not None and receiver is not asyncio.current_task():
            await self.cancel_task(receiver)
        await self.finish_live_turns()
        connection, self._connection = self._connection, None
        manager, self._manager = self._manager, None
        client, self._client = self._client, None
        if connection is not None:
            try:
                await connection.send({"type": "session.close"})
            except (OpenAIError, ConnectionClosed, OSError) as error:
                logger.debug(f"OpenAI Live close request failed: {type(error).__name__}")
        if manager is not None:
            await manager.__aexit__(None, None, None)
        if client is not None:
            await client.close()


class LiveTranscriptionBridge(FrameProcessor):
    """Forward independent ASR captions while keeping audio on the fast branch."""

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, InputAudioRawFrame):
            return
        await self.push_frame(frame, direction)
