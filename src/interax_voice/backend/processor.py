"""Pipecat model tools, reference context and backend-task response scheduling."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from inspect import signature
from typing import Any, Literal, cast

from a2a.utils.errors import (
    ContentTypeNotSupportedError,
    InvalidParamsError,
    TaskNotCancelableError,
    TaskNotFoundError,
    UnsupportedOperationError,
)
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EagerEndOfTurnCancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMContextAssistantTurnFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    ProposedUserStartedSpeakingFrame,
    StartFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext, LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import AssistantTurnStoppedMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams

from a2a_adapters import METADATA_LANGUAGE
from interax_voice.application import DelegationAttachment, TargetedAttachment
from interax_voice.backend.events import Subscription
from interax_voice.backend.interface import BackendEvent, BackendInterface, TaskUpdated
from interax_voice.backend.protocol import operation_error, task_result
from interax_voice.backend.renderable_html import RenderableHtml
from interax_voice.backend.state import REQUIRES_PROCESSING, TERMINAL, TaskView, state_name
from interax_voice.backend.timeline import NotificationTimeline, TimelineUpdated
from interax_voice.harness.action_tags import (
    CLARIFICATION_BLOCKED_TOOLS,
    CLARIFICATION_TAG,
    ActionTagParser,
)
from interax_voice.harness.prompt.backend import PROCESS_PROMPT, PROCESS_PROMPT_EN
from interax_voice.model_work import LocalWork
from interax_voice.trace import SessionTrace

QUIET_S = 3.0
ANNOUNCE_GAP_S = 20.0
RESPONSE_WAIT_S = 10.0
_DEFINITE_REJECTIONS = (
    ValueError,
    InvalidParamsError,
    UnsupportedOperationError,
    TaskNotFoundError,
    TaskNotCancelableError,
    ContentTypeNotSupportedError,
)
_SILENT_TOOLS = CLARIFICATION_BLOCKED_TOOLS
BLOCKED_BY_CLARIFICATION = "blocked_by_clarification"

SEND_TOOL = FunctionSchema(
    name="send_message",
    description=(
        "Continue existing backend work or start authorized new work with a registered agent. "
        "Use this tool for presentations, slides, pages, code, and other requested artifacts. "
        "Speaking an intention does not start work. Speak briefly, then call this tool with the "
        "user's goal and constraints. When preparation reports or tool results contain suitable "
        "existing artifacts, pass their context_id and request edits or delivery. "
        "Omit IDs only for independent new work, pass context_id to continue "
        "existing work, or task_id to address an active Task. Acceptance is not completion. "
        "Updates arrive automatically. Never invent IDs."
    ),
    properties={
        "agent": {
            "type": "string",
            "description": "Registered agent name from the capability list.",
        },
        "message": {
            "type": "string",
            "description": (
                "The complete request or additional information, including the artifact language "
                "and the language for user-facing progress and results. "
                "Preserve these on follow-ups."
            ),
        },
        "context_id": {"type": "string", "description": "Existing A2A Context to continue."},
        "task_id": {"type": "string", "description": "Existing active Task to address."},
        "skill": {
            "type": "string",
            "description": (
                "Optional skill id from that agent's capability list, for new work only. "
                "Omit when continuing a Context or Task, or when no skill clearly fits."
            ),
        },
    },
    required=["agent", "message"],
)
GET_TOOL = FunctionSchema(
    name="get_task",
    description="Read a known Task's current state and results; updates then arrive automatically.",
    properties={
        "agent": {"type": "string"},
        "task_id": {"type": "string"},
        "context_id": {"type": "string", "description": "Expected Context of this Task, if known."},
    },
    required=["agent", "task_id"],
)
CANCEL_TOOL = FunctionSchema(
    name="cancel_task",
    description=(
        "Request cancellation of a known Task when the user asks to stop that work. "
        "Check the returned state."
    ),
    properties={
        "agent": {"type": "string"},
        "task_id": {"type": "string"},
        "context_id": {"type": "string", "description": "Expected Context of this Task, if known."},
    },
    required=["agent", "task_id"],
)
TOOLS = [SEND_TOOL, GET_TOOL, CANCEL_TOOL]


@dataclass
class _CallGroup:
    needs_reply: bool = False
    blocks_delegation: bool = False
    remaining_calls: set[str] = field(default_factory=set)
    owes_reply: bool = False


class BackendTaskProcessor(FrameProcessor):
    """Own voice-facing A2A state, tool callbacks and scheduling; pass pipeline frames on.

    The user aggregator is the injection point for LLM context frames. The processor's
    position after output lets it observe speech and committed assistant turns in both
    directions. Shared backend access and UI delivery have independent lifecycles.
    Each processor owns an optional context scope within the shared backend's scope.
    """

    def __init__(
        self,
        *,
        backend: BackendInterface,
        conversation_language: Literal["en", "zh"] = "en",
        contexts: Iterable[tuple[str, str]] | None = None,
        timeline: NotificationTimeline | None = None,
        html: RenderableHtml | None = None,
        artifact_reference: Callable[[dict[str, Any]], list[Any] | None] | None = None,
        task_is_spoken: Callable[[tuple[str, str]], bool] | None = None,
        completion_ready: Callable[[tuple[str, str]], bool] | None = None,
        user_aggregator: FrameProcessor,
        context: LLMContext,
        trace: SessionTrace | None = None,
        control_prefixes: tuple[str, ...] = (),
        user_start_frame: type[UserStartedSpeakingFrame]
        | type[ProposedUserStartedSpeakingFrame] = (UserStartedSpeakingFrame),
        local_work: Callable[[], LocalWork] | None = None,
        acknowledge_local: Callable[[list[str]], Awaitable[None]] | None = None,
        attachment: DelegationAttachment | None = None,
        flush_task_events: Callable[[], Awaitable[None]] | None = None,
        application_attachment: DelegationAttachment | None = None,
        on_task_call: Callable[[str, str], None] | None = None,
        on_task_result: Callable[[str, str, Mapping[str, Any]], Awaitable[None]] | None = None,
        **kwargs,
    ):
        """``attachment`` gives what is to follow the words of the next delegation, if anything:
        it reaches the backend with them, and stays out of everything shown or recorded here."""
        super().__init__(**kwargs)
        self._conversation_language = conversation_language
        self._attachment = attachment
        self._application_attachment = application_attachment or attachment
        self._on_task_call, self._on_task_result = on_task_call, on_task_result
        self._flush_task_events = flush_task_events
        self._context, self._user_aggregator = context, user_aggregator
        self._trace = trace or SessionTrace()
        self.backend, self.timeline, self.html = backend, timeline, html
        self._contexts = None if contexts is None else set(contexts)
        if self._contexts is not None:
            for agent, context_id in self._contexts:
                self.backend.track_context(agent, context_id)
        self._artifact_reference = artifact_reference
        self._task_is_spoken = task_is_spoken or (lambda task_key: False)
        self._completion_ready = completion_ready or (lambda task_key: True)
        self._local_work = local_work
        self._acknowledge_local = acknowledge_local
        self._local_reference: LLMContextMessage | None = None
        self._local_inflight: list[str] = []
        self._acknowledging_local = False
        self._subscription: Subscription[BackendEvent] | Subscription[TimelineUpdated] | None = None
        self.views: dict[tuple[str, str], TaskView] = {}
        self._dirty: set[tuple[str, str]] = set()
        self._info: list[dict[str, Any]] = []
        self._references: dict[tuple[str, str], LLMContextMessage] = {}
        self._groups: dict[str, _CallGroup] = {}
        self._control_prefixes = control_prefixes
        self._user_start_frame = user_start_frame
        self._response_tags: ActionTagParser | None = None
        self._awaiting_clarification = False
        self._operations: set[asyncio.Task] = set()
        self._tick: asyncio.Task | None = None
        self._closing = False
        self._draining = False
        self._bot_speaking = self._user_speaking = False
        self._response_deadline = self._last_activity = 0.0
        self._last_announcement = -ANNOUNCE_GAP_S
        self._inflight: list[tuple[tuple[str, str], str]] = []
        self._interrupted_inflight: list[tuple[tuple[str, str], str]] = []
        self._instruction: LLMContextMessage | None = None
        self._obligation_message: LLMContextMessage | None = None
        self._run_started = False
        self._llm_running = False
        self._register_event_handler("on_a2a_message")
        self._register_event_handler("on_ready", sync=True)
        self._register_event_handler("on_closed", sync=True)

    @property
    def contexts(self) -> frozenset[tuple[str, str]] | None:
        """This consumer's scope; None consumes everything retained by the backend."""
        return None if self._contexts is None else frozenset(self._contexts)

    def tracks_context(self, agent: str, context_id: str) -> bool:
        """Check both backend availability and this consumer's context membership."""
        return self.backend.tracks_context(agent, context_id) and (
            self._contexts is None or (agent, context_id) in self._contexts
        )

    async def track_context(self, agent: str, context_id: str) -> None:
        """Enroll explicitly and replay retained Tasks, without discovering remote Tasks.

        Call from orchestration or tools, not from this consumer's event callback.
        New work submitted by this processor enrolls automatically; queries do not.
        """
        self.backend.track_context(agent, context_id)
        # Drain older queued updates before replaying the latest retained revision.
        await self.flush()
        if self._contexts is not None:
            self._contexts.add((agent, context_id))
        if self.timeline is not None:
            for event in self.timeline.context_updates(agent, context_id):
                await self._on_timeline(event)
        else:
            for event in self.backend.context_updates(agent, context_id):
                await self._on_backend(event)

    async def start(self) -> None:
        """Subscribe to injected capabilities; their lifecycle belongs to the caller."""
        if self._subscription is None:
            if self.timeline is not None:
                self._subscription = self.timeline.subscribe(self._on_timeline)
            else:
                self._subscription = self.backend.subscribe(self._on_backend)

    async def _on_backend(self, event: BackendEvent) -> None:
        if isinstance(event, TaskUpdated):
            await self.update_task(event.agent, event.task)

    async def _on_timeline(self, event: TimelineUpdated) -> None:
        await self.update_task(
            event.update.agent, event.update.task, event.records, event.timeline_id
        )

    async def flush(self) -> None:
        """Catch up this model consumer before returning a tool's reference data."""
        if self.timeline is not None:
            await self.timeline.flush()
        if self._subscription is not None:
            await self._subscription.flush()

    async def update_task(
        self,
        agent: str,
        task: dict[str, Any],
        records: list[dict[str, Any]] | None = None,
        timeline_id: str | None = None,
    ) -> None:
        if not self.tracks_context(agent, task["contextId"]):
            return
        key = (agent, task["id"])
        view = self.views.setdefault(key, TaskView())
        if view.task and view.task["contextId"] != task["contextId"]:
            raise ValueError("A2A Task context changed")
        if view.task == task:
            return
        added = view.update(task, records, timeline_id)
        if self.html is not None:
            for artifact in task.get("artifacts", []):
                reference = self.html.reference(artifact)
                if reference is not None:
                    view.reference["artifacts"][artifact["artifactId"]] = reference
        if self._artifact_reference is not None:
            for artifact in task.get("artifacts", []):
                reference = self._artifact_reference(artifact)
                if reference is not None:
                    view.reference["artifacts"][artifact["artifactId"]] = reference
        self._dirty.add(key)
        is_spoken = self._task_is_spoken(key)
        if is_spoken:
            for obligation in view.pending.values():
                if obligation.reason in {"completed", "respond"}:
                    obligation.claimed_for_playback = True
        else:
            # Applications that speak task progress already own its presentation.
            self._info.extend(
                {"agent": agent, "taskId": task["id"], "notification": n}
                for n in added
                if n.get("level") != "respond"
            )
        self._trace.record(
            "delegation",
            "status",
            turn=self._trace.active_turn,
            content={"agent": agent, "task": task},
            outcome="changed",
            finished=state_name(task) in TERMINAL,
        )

    async def reject_clarification_tool(self, params: FunctionCallParams) -> bool:
        """Settle a blocked call before the main model can claim or submit backend work."""
        group = self._groups.get(params.tool_call_id)
        if (
            params.function_name not in CLARIFICATION_BLOCKED_TOOLS
            or group is None
            or not group.blocks_delegation
        ):
            return False
        await params.result_callback(
            {
                "status": BLOCKED_BY_CLARIFICATION,
                "message": "Wait for the user's answer before requesting backend work.",
            },
            properties=FunctionCallResultProperties(run_llm=False),
        )
        return True

    async def handle_tool(
        self,
        params: FunctionCallParams,
        *,
        metadata: Mapping[str, Any] | None = None,
        application_origin: bool = False,
    ) -> None:
        """Keep a submitted operation alive across speech interruption, retaining its result."""
        method = params.function_name

        async def execute() -> dict[str, Any]:
            if self._on_task_call is not None and not application_origin:
                self._on_task_call(method, params.tool_call_id)
            result = await self._execute(
                params,
                metadata=metadata,
                attachment=self._application_attachment if application_origin else self._attachment,
            )
            if self._on_task_result is not None and not application_origin:
                await self._on_task_result(method, params.tool_call_id, result)
            return result

        operation = asyncio.create_task(execute())
        self._operations.add(operation)
        operation.add_done_callback(self._operations.discard)
        try:
            result = await asyncio.shield(operation)
        except asyncio.CancelledError:
            # The operation still updates tracking and conversation references.
            raise
        group = self._groups.get(params.tool_call_id, _CallGroup(needs_reply=method != "get_task"))
        status, task_id = result.get("status"), result.get("task_id")
        if method == "get_task":
            is_spoken = False
            if (
                status == "result"
                and task_id
                and result["task_state"] not in REQUIRES_PROCESSING - {"completed"}
            ):
                if self._flush_task_events is not None:
                    await self._flush_task_events()
                is_spoken = self._task_is_spoken((result["agent"], task_id))
            group.needs_reply |= not is_spoken
        else:
            group.needs_reply |= status != "accepted" or "job_warning" in result
        properties = FunctionCallResultProperties(
            run_llm=False if method in _SILENT_TOOLS and not group.needs_reply else None
        )
        await params.result_callback(result, properties=properties)

    async def _execute(
        self,
        params: FunctionCallParams,
        *,
        metadata: Mapping[str, Any] | None = None,
        attachment: DelegationAttachment | None = None,
    ) -> dict[str, Any]:
        args, method = params.arguments, params.function_name
        started, turn = time.time(), self._trace.turn
        try:
            allowed = (
                {"agent", "message", "context_id", "task_id", "skill"}
                if method == "send_message"
                else {"agent", "task_id", "context_id"}
            )
            if set(args) - allowed or method not in {t.name for t in TOOLS}:
                raise ValueError("Unknown tool or arguments")
            required = ["agent", "message"] if method == "send_message" else ["agent", "task_id"]
            if any(not isinstance(args.get(k), str) or not args[k].strip() for k in required):
                raise ValueError("Required tool arguments must be nonempty strings")
            if any(not isinstance(v, str) for v in args.values()):
                raise ValueError("Tool arguments must be strings")
            if self._closing or self._draining:
                raise ValueError("The voice connection is closing")
            operation = {
                "send_message": self.backend.send_message,
                "get_task": self.backend.get_task,
                "cancel_task": self.backend.cancel_task,
            }[method]
            sent = dict(args)
            if method == "send_message":
                if attachment is not None:
                    target = {
                        "context_id": sent.get("context_id", ""),
                        "task_id": sent.get("task_id", ""),
                    }
                    try:
                        signature(attachment).bind(**target)
                    except (TypeError, ValueError):
                        suffix = attachment()
                    else:
                        suffix = cast(TargetedAttachment, attachment)(**target)
                    sent["message"] += suffix or ""
                sent["metadata"] = {
                    **(metadata or {}),
                    METADATA_LANGUAGE: self._conversation_language,
                }
            reply = await operation(**sent, operation_id=params.tool_call_id)
            data = reply[reply["kind"]]
            if method == "send_message" and not args.get("context_id") and not args.get("task_id"):
                if data.get("contextId"):
                    await self.track_context(args["agent"], data["contextId"])
            await self.flush()
            if not self.tracks_context(args["agent"], data.get("contextId", "")):
                result = {
                    "status": "outside_context",
                    "agent": args["agent"],
                    "message": (
                        "The operation returned a result outside this frontend's tracked "
                        "contexts. Its content is not available to this conversation."
                    ),
                }
            elif reply["kind"] == "message":
                result = {"status": "result", "agent": args["agent"], "message": reply["message"]}
            else:
                task = reply["task"]
                result = task_result(args["agent"], task, submission=method == "send_message")
                if method != "send_message":
                    view = self.views[(args["agent"], task["id"])]
                    result["result"] = view.reference
                    result["notifications"] = list(view.notifications.values())
                    result["processing"] = [
                        {
                            "identity": o.identity,
                            "reason": o.reason,
                            "text": o.text,
                            "artifacts": o.artifacts,
                        }
                        for o in view.pending.values()
                    ]

            if method == "send_message" and result["status"] != "outside_context":
                await self._call_event_handler("on_a2a_message", dict(args), dict(result))
        except Exception as error:
            logger.warning("A2A {} failed: {}", method, type(error).__name__)
            result = operation_error(args.get("agent"), args, error)
            if isinstance(error, _DEFINITE_REJECTIONS):
                reason = str(error).strip() or type(error).__name__
                result["message"] = (
                    f"The A2A request was rejected ({type(error).__name__}): {reason}"
                )
        outcome = "accepted"
        if result["status"] == "error":
            outcome = result.get("acceptance", "failed")
        self._trace.record(
            "delegation",
            "submit",
            started,
            time.time(),
            turn=turn,
            content={"method": method, "arguments": args, "result": result},
            outcome=outcome,
        )
        return result

    def _clear_run(self) -> None:
        removed = (self._instruction, self._obligation_message)
        self._context.set_messages(
            [m for m in self._context.messages if all(m is not r for r in removed)]
        )
        self._instruction = self._obligation_message = None
        self._inflight = []
        self._local_inflight = []
        self._run_started = False

    async def schedule(self) -> None:
        """Update reference context when idle; retain all obligations until a completed turn."""
        now = time.monotonic()
        for key, view in self.views.items():
            if not view.pending or not self._task_is_spoken(key):
                continue
            for identity, obligation in list(view.pending.items()):
                if obligation.reason == "respond":
                    del view.pending[identity]
                elif obligation.reason == "completed":
                    obligation.claimed_for_playback = True
        if (
            self._closing
            or self._draining
            or self._acknowledging_local
            or self._llm_running
            or self._bot_speaking
            or self._user_speaking
            or now < self._response_deadline
        ):
            return
        if self._inflight or self._local_inflight:
            # A timeout/empty interrupted generation is not acknowledgment.
            self._clear_run()
        local = self._local_work() if self._local_work is not None else LocalWork()
        previous_text = (
            self._local_reference.get("content") if isinstance(self._local_reference, dict) else ""
        )
        if previous_text != local.reference:
            previous_local = self._local_reference
            self._context.set_messages(
                [m for m in self._context.messages if m is not previous_local]
            )
            self._local_reference = None
            if local.reference:
                self._local_reference = {"role": "user", "content": local.reference}
                await self._user_aggregator.queue_frame(
                    LLMMessagesAppendFrame(messages=[self._local_reference])
                )
        for key in list(self._dirty):
            self._dirty.remove(key)
            previous = self._references.get(key)
            if previous is not None:
                self._context.set_messages([m for m in self._context.messages if m is not previous])
            # Reference data has a replaceable context slot; the complete snapshot remains
            # available locally. Pending respond text and references are never truncated.
            data = {"agent": key[0], "taskId": key[1], **self.views[key].reference}
            text = json.dumps(data, ensure_ascii=False)
            if len(text) > 16000:
                text = json.dumps(
                    {"agent": key[0], "taskId": key[1], "preview": text[:16000], "truncated": True},
                    ensure_ascii=False,
                )
            message: LLMContextMessage = {"role": "user", "content": "A2A reference data: " + text}
            self._references[key] = message
            await self._user_aggregator.queue_frame(LLMMessagesAppendFrame(messages=[message]))
        if self._info:
            info, self._info = self._info, []
            await self._user_aggregator.queue_frame(
                LLMMessagesAppendFrame(
                    messages=[
                        {
                            "role": "user",
                            "content": "A2A notifications (reference data): "
                            + json.dumps(info, ensure_ascii=False),
                        }
                    ]
                )
            )
        pending = []
        for key, view in self.views.items():
            if not view.pending:
                continue
            is_spoken = self._task_is_spoken(key)
            for identity, obligation in list(view.pending.items()):
                if obligation.reason == "respond" and (
                    is_spoken or obligation.claimed_for_playback
                ):
                    del view.pending[identity]
                elif obligation.reason == "completed" and (
                    is_spoken or obligation.claimed_for_playback
                ):
                    # Once playback takes a completion, cutting playback also settles it.
                    if self._completion_ready(key):
                        del view.pending[identity]
                    else:
                        obligation.claimed_for_playback = True
                else:
                    pending.append((key, obligation))
        if (not pending and not local.notices) or now - self._last_activity < QUIET_S:
            return
        if (
            not local.notices
            and all(o.reason == "respond" for _, o in pending)
            and now - self._last_announcement < ANNOUNCE_GAP_S
        ):
            return
        self._inflight = [(key, o.identity) for key, o in pending]
        self._local_inflight = [notice.identity for notice in local.notices]
        payload = [
            {
                "agent": key[0],
                "taskId": key[1],
                "reason": o.reason,
                "text": o.text,
                "artifacts": o.artifacts,
            }
            for key, o in pending
        ]
        payload.extend(notice.data for notice in local.notices)
        self._obligation_message = {
            "role": "user",
            "content": "A2A pending data: " + json.dumps(payload, ensure_ascii=False),
        }
        self._instruction = {
            "role": "developer",
            "content": PROCESS_PROMPT_EN if self._conversation_language == "en" else PROCESS_PROMPT,
        }
        self._last_announcement = now
        self._response_deadline = now + RESPONSE_WAIT_S
        self._trace.record(
            "delegation",
            "announce",
            turn=self._trace.active_turn,
            content={"obligations": payload},
            num_milestones=len(payload),
        )
        await self._user_aggregator.queue_frame(
            LLMMessagesAppendFrame(
                messages=[self._obligation_message, self._instruction], run_llm=True
            )
        )

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(0.25)
            await self.schedule()

    async def on_assistant_turn_stopped(
        self, aggregator: FrameProcessor, message: AssistantTurnStoppedMessage
    ) -> None:
        """Acknowledge completed model handling, including a deliberate silent response."""
        local_handled = []
        if message.interrupted and message.content.strip():
            # A user who has heard a completion announcement may move on mid-sentence.
            # Do not resume that routine announcement after their next conversation.
            # Other obligations (errors, questions, first results) remain pending.
            handled = self._inflight if self._run_started else self._interrupted_inflight
            for key, identity in handled:
                obligation = self.views[key].pending.get(identity)
                if obligation is not None and obligation.reason == "completed":
                    self.views[key].pending.pop(identity)
        self._interrupted_inflight = []
        if self._run_started and not message.interrupted:
            local_handled = list(self._local_inflight)
            for key, identity in self._inflight:
                self.views[key].pending.pop(identity, None)
        if self._run_started or message.interrupted:
            self._clear_run()
        self._last_activity = time.monotonic()
        if not self._inflight and not self._local_inflight:
            self._response_deadline = 0.0
        if local_handled and self._acknowledge_local is not None:
            # Detach this completed batch before persistence yields to another turn.
            self._acknowledging_local = True
            try:
                await self._acknowledge_local(local_handled)
            except Exception as error:
                logger.warning(
                    "Local notice acknowledgment could not be saved: {}", type(error).__name__
                )
            finally:
                self._acknowledging_local = False

    async def _close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._tick is not None:
            await self.cancel_task(self._tick)
        await asyncio.gather(*self._operations, return_exceptions=True)
        if self._subscription is not None:
            await self._subscription.close()
        await self._call_event_handler("on_closed")

    async def cleanup(self) -> None:
        await self._close()
        await super().cleanup()

    async def on_llm_frame(self, _service: FrameProcessor, frame: Frame) -> None:
        """Track committed speech and settle group continuation before results are queued."""
        if isinstance(frame, self._user_start_frame):
            self._awaiting_clarification = False
            self._response_tags = None
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._response_tags = ActionTagParser(self._control_prefixes)
        elif isinstance(frame, (InterruptionFrame, EagerEndOfTurnCancelFrame)):
            self._response_tags = None
        elif isinstance(frame, LLMTextFrame) and self._response_tags is not None:
            self._response_tags.feed(frame.text)
            if self._response_tags.first_tag == CLARIFICATION_TAG:
                self._awaiting_clarification = True
        elif isinstance(frame, (LLMFullResponseEndFrame, FunctionCallsStartedFrame)):
            if self._response_tags is not None:
                tags = self._response_tags
                self._awaiting_clarification |= (tags.first_tag or tags.tag) == CLARIFICATION_TAG
            if isinstance(frame, LLMFullResponseEndFrame):
                self._response_tags = None
                return
            calls = frame.function_calls
            if any(call.tool_call_id in self._groups for call in calls):
                return
            group = _CallGroup(
                needs_reply=any(call.function_name not in _SILENT_TOOLS for call in calls),
                blocks_delegation=self._awaiting_clarification,
            )
            if group.blocks_delegation and any(
                call.function_name in CLARIFICATION_BLOCKED_TOOLS for call in calls
            ):
                group.remaining_calls.update(call.tool_call_id for call in calls)
            for call in calls:
                if group.remaining_calls or call.function_name in _SILENT_TOOLS:
                    self._groups[call.tool_call_id] = group
        elif isinstance(frame, (FunctionCallResultFrame, FunctionCallCancelFrame)):
            self._settle_call(frame)

    def _settle_call(self, frame: FunctionCallResultFrame | FunctionCallCancelFrame) -> None:
        # Pipecat broadcasts a pair of frames with shared properties. Set the
        # downstream result only, where the assistant aggregator runs inference.
        if frame.broadcast_sibling_id is not None and frame.id > frame.broadcast_sibling_id:
            return
        group = self._groups.get(frame.tool_call_id)
        if group is None:
            return
        if isinstance(frame, FunctionCallCancelFrame):
            self._groups.pop(frame.tool_call_id)
            if group.remaining_calls:
                group.remaining_calls.discard(frame.tool_call_id)
                # A barge-in cancellation has run_llm=False and must stay silent.
                group.owes_reply |= frame.run_llm
                frame.run_llm = frame.run_llm and not group.remaining_calls
            return

        properties = frame.properties or FunctionCallResultProperties()
        if not properties.is_final:
            return
        self._groups.pop(frame.tool_call_id)
        if not group.remaining_calls:
            return
        group.remaining_calls.discard(frame.tool_call_id)
        # The aggregator's default uses the last result in the group. Keep each
        # tool's actual preference until all the final results have arrived.
        should_run = properties.run_llm if properties.run_llm is not None else frame.run_llm
        group.owes_reply |= bool(frame.result) and should_run is not False
        frame.properties = replace(
            properties, run_llm=group.owes_reply and not group.remaining_calls
        )

    async def on_pipeline_frame(self, pipeline: FrameProcessor, frame: Frame) -> None:
        """Stop injecting context as soon as shutdown enters the pipeline."""
        if isinstance(frame, (EndFrame, CancelFrame)):
            self._draining = True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, StartFrame):
            await self._call_event_handler("on_ready")
            await self.start()
            agents = await self.backend.describe()
            self._context.add_messages(
                [
                    {
                        "role": "user",
                        "content": "Registered A2A agent capabilities: "
                        + json.dumps(agents, ensure_ascii=False),
                    }
                ]
            )
            if self._local_work is not None:
                local = self._local_work()
                if local.reference:
                    self._local_reference = {"role": "user", "content": local.reference}
                    self._context.add_messages([self._local_reference])
            self._tick = self.create_task(self._loop(), "backend_task_schedule")
        elif isinstance(frame, FunctionCallResultFrame) and direction == FrameDirection.DOWNSTREAM:
            result = frame.result if isinstance(frame.result, dict) else {}
            if (
                frame.function_name in {"get_task", "cancel_task"}
                and result.get("status") == "result"
            ):
                key = (result["agent"], result["task_id"])
                self._inflight.extend(
                    (key, identity)
                    for identity in [o["identity"] for o in result.get("processing", [])]
                    if identity in self.views[key].pending and (key, identity) not in self._inflight
                )
                self._response_deadline = time.monotonic() + RESPONSE_WAIT_S
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._close()
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._last_activity = time.monotonic()
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
            self._last_activity = time.monotonic()
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            self._last_activity = time.monotonic()
            self._response_deadline = self._last_activity + RESPONSE_WAIT_S
        elif isinstance(frame, InterruptionFrame):
            self._llm_running = False
            if self._run_started:
                self._interrupted_inflight = list(self._inflight)
            self._clear_run()
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._llm_running = True
            self._response_deadline = time.monotonic() + RESPONSE_WAIT_S
            self._run_started = bool(self._inflight or self._local_inflight)
        elif isinstance(frame, LLMFullResponseEndFrame):
            self._llm_running = False
        elif isinstance(frame, LLMContextAssistantTurnFrame):
            self._last_activity = time.monotonic()
            self._response_deadline = 0.0
        await self.push_frame(frame, direction)
