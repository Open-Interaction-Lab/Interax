"""Application contributions to a voice session's prompt, tools and processor chain."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pydantic import JsonValue

from interax_voice.backend.interface import BackendInterface
from interax_voice.conversations import ConversationRecorder


class SessionDelegate(Protocol):
    async def __call__(
        self, params: FunctionCallParams, *, metadata: Mapping[str, Any] | None = None
    ) -> None:
        """Run a backend tool with optional application-supplied message metadata."""


class TargetedAttachment(Protocol):
    def __call__(self, *, context_id: str = "", task_id: str = "") -> str | None: ...


DelegationAttachment = Callable[[], str | None] | TargetedAttachment


def _ignore_session_event(*_args: str | None) -> None:
    pass


@dataclass(frozen=True)
class VoiceSession:
    backend: BackendInterface
    llm: LLMService
    tts: FrameProcessor
    user_aggregator: FrameProcessor
    assistant_aggregator: FrameProcessor
    recorder: ConversationRecorder | None
    emit: Callable[[dict[str, JsonValue]], Awaitable[None]]
    delegate: SessionDelegate
    context_of: Callable[[tuple[str, str]], str | None]
    observe_output: Callable[[str], None] = _ignore_session_event
    set_session_context: Callable[[str, str | None], None] = _ignore_session_event
    notify_context_state: Callable[[str, str], None] = _ignore_session_event
    conversation_language: str = "en"


@dataclass
class SessionExtension:
    before_llm: tuple[FrameProcessor, ...] = ()
    after_output: tuple[FrameProcessor, ...] = ()
    artifact_reference: Callable[[dict[str, JsonValue]], list[JsonValue] | None] | None = None
    task_is_spoken: Callable[[tuple[str, str]], bool] | None = None
    completion_ready: Callable[[tuple[str, str]], bool] | None = None
    attachment: DelegationAttachment | None = None
    recover: Callable[[], Awaitable[None]] | None = None
    start: Callable[[], Awaitable[None]] | None = None
    close: Callable[[], Awaitable[None]] | None = None
    context_busy: Callable[[str, str], bool] | None = None
    # Drain task observers before evaluating task_is_spoken on get_task.
    flush_task_events: Callable[[], Awaitable[None]] | None = None
    application_attachment: DelegationAttachment | None = None
    on_task_call: Callable[[str, str], None] | None = None
    on_task_result: Callable[[str, str, Mapping[str, Any]], Awaitable[None]] | None = None


@dataclass
class VoiceApplication:
    """Construct fresh application state for each client connection."""

    create_session: Callable[[VoiceSession], SessionExtension]
    prompt: str = ""
    tools: list[FunctionSchema] = field(default_factory=list)
    extensions: tuple[str, ...] = ()
    character_prompt: str | None = None
    intent_preparation_guidance: tuple[Path, ...] = ()
    intent_handoff_guidance: tuple[Path, ...] = ()
    prompt_en: str | None = None
    character_prompt_en: str | None = None
