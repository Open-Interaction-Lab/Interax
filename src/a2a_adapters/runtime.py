"""Task ownership, Interax steering and durable publication independent of HTTP."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import AsyncGenerator, Coroutine
from contextlib import ExitStack, aclosing, asynccontextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast
from uuid import uuid4
from weakref import WeakValueDictionary

from a2a.server.events import Event
from a2a.types import (
    Artifact,
    Message,
    Part,
    Role,
    SendMessageRequest,
    Task,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatusUpdateEvent,
)
from a2a.utils.errors import (
    ContentTypeNotSupportedError,
    InternalError,
    InvalidParamsError,
    PushNotificationNotSupportedError,
    TaskNotCancelableError,
    TaskNotFoundError,
    UnsupportedOperationError,
)
from a2a.utils.proto_utils import validate_proto_required_fields
from a2a.utils.task import validate_history_length
from google.protobuf.json_format import MessageToDict, Parse, ParseDict

from a2a_adapters import METADATA_LANGUAGE
from interax_work.harness.service import SessionService
from interax_work.status import file_lock
from interax_work.status_view import StatusSnapshot

from .artifacts import (
    HTML_EXTENSION,
    ContentProjection,
    PagePublication,
    content_projection,
    html_artifact,
    page_changes,
    plan_changes,
    plan_projection,
)
from .extensions import (
    ArtifactPublisher,
    ExistingContentPublisher,
    FollowupArtifactPublisher,
    PublicationContext,
    initialize_publication,
)
from .inputs import QueryInput, parse_input
from .notifications import MEDIA_TYPE, append_notification, timeline
from .source import read_snapshot
from .store import AdapterStore, ArtifactWrite, TaskWrite

logger = logging.getLogger(__name__)
T = TypeVar("T")
TERMINAL_TASK_STATES = {
    TaskState.TASK_STATE_COMPLETED,
    TaskState.TASK_STATE_FAILED,
    TaskState.TASK_STATE_CANCELED,
    TaskState.TASK_STATE_REJECTED,
}


@dataclass
class SubmissionLock:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


@dataclass
class ActiveRun:
    task: Task
    session_id: str
    baseline: dict[str, bytes]
    modes: set[str]
    conversation_language: str | None = None
    requests: set[str] = field(default_factory=set[str])
    # The same requests in the order they were accepted: a later one is a follow-up.
    order: list[str] = field(default_factory=list[str])
    latest: str = ""
    progress: tuple[str, str] | None = None
    observed_pages: dict[tuple[str, str], PagePublication] = field(
        default_factory=dict[tuple[str, str], PagePublication]
    )
    initial_pages: dict[tuple[str, str], PagePublication] = field(
        default_factory=dict[tuple[str, str], PagePublication]
    )
    observed_plan: dict[str, str] = field(default_factory=dict[str, str])
    announced_first_page: bool = False
    unconfirmed: bool = False
    pending_followup: PublicationContext | None = None
    initializing: asyncio.Condition | None = None
    extensions: frozenset[str] = frozenset()
    publication_state: dict[str, object] = field(default_factory=dict[str, object])
    subscribers: set[asyncio.Queue[Event | None]] = field(
        default_factory=set[asyncio.Queue[Event | None]]
    )

    @property
    def english(self) -> bool:
        return self.conversation_language == "en"


def interrupted_message(task: Task) -> str:
    for message in task.history:
        if message.role == Role.ROLE_USER:
            language = MessageToDict(message.metadata).get(METADATA_LANGUAGE)
            if isinstance(language, str) and language.partition("-")[0].lower() == "en":
                return "Service interrupted. The task was not retried automatically."
            break
    return "服务中断，任务未自动重试。"


def fingerprint(artifact: Artifact) -> bytes:
    return artifact.SerializeToString(deterministic=True)


class AdapterRuntime:
    """A single process owns each database and its Interax workspaces."""

    def __init__(
        self,
        service: SessionService,
        store: AdapterStore,
        *,
        public_url: str,
        application: str | None = None,
        allow_quick_answer: bool = True,
        poll_interval: float = 0.2,
        artifact_publishers: tuple[ArtifactPublisher, ...] = (),
    ) -> None:
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self.artifact_publishers = artifact_publishers
        self.service = service
        self.store = store
        self.public_url = public_url.rstrip("/")
        self.application = application
        self.allow_quick_answer = allow_quick_answer
        self.submission_locks: dict[str, SubmissionLock] = {}
        self.poll_interval = poll_interval
        # Only live holders and waiters retain a Context lock. All indexes are loop-owned.
        self.context_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self.lock = asyncio.Lock()
        self.runs: dict[str, ActiveRun] = {}
        self.active_contexts: dict[str, str] = {}
        self.background: set[asyncio.Task[Any]] = set()
        self.quick_jobs: set[asyncio.Task[Message]] = set()
        self.leases = ExitStack()
        self.closing = False

    async def start(self) -> None:
        try:
            self.leases.enter_context(
                file_lock(self.store.path.with_suffix(".lock"), blocking=False)
            )
            await self.store.initialize()
            await self.store.interrupt_quick()
            for task in await self.store.all_tasks():
                if task.status.state not in TERMINAL_TASK_STATES:
                    self._set_status(task, TaskState.TASK_STATE_FAILED, interrupted_message(task))
                    await self.store.tasks.save(task, self.store.context)
        except BaseException:
            await self.store.close()
            self.leases.close()
            raise

    async def durable(self, operation: Coroutine[Any, Any, T]) -> T:
        """Client cancellation detaches the waiter, never the accepted operation."""
        task = asyncio.create_task(operation)
        self.background.add(task)

        def finished(done: asyncio.Task[T]) -> None:
            self.background.discard(done)
            if not done.cancelled():
                done.exception()  # Also retrieve errors when the HTTP waiter has disconnected.

        task.add_done_callback(finished)
        return await asyncio.shield(task)

    async def get(self, task_id: str) -> Task:
        run = self.runs.get(task_id)
        if run is not None and run.unconfirmed:
            raise InternalError("Task status is unconfirmed because persistence failed")
        task = await self.store.tasks.get(task_id, self.store.context)
        if task is None:
            raise TaskNotFoundError("Task does not exist")
        return task

    def _validate(self, params: SendMessageRequest) -> tuple[QueryInput, set[str]]:
        validate_proto_required_fields(params)
        validate_history_length(params.configuration)
        message = params.message
        if message.role != Role.ROLE_USER:
            raise InvalidParamsError("Input message role must be ROLE_USER")
        query = parse_input(message)
        if query.skill_hint == "quick-answer" and not self.allow_quick_answer:
            raise InvalidParamsError("quick-answer is disabled for this deployment")
        if params.configuration.HasField("task_push_notification_config"):
            raise PushNotificationNotSupportedError()
        modes = set(params.configuration.accepted_output_modes) or {
            "text/plain",
            "application/json",
            MEDIA_TYPE,
        }
        modes &= {"text/plain", "application/json", MEDIA_TYPE}
        if not modes:
            raise ContentTypeNotSupportedError(
                "Outputs support text/plain, application/json and application/x-ndjson"
            )
        return query, modes

    async def submit(self, params: SendMessageRequest) -> Task:
        """Task-only entry point retained for embedded integrations."""
        query, _ = self._validate(params)
        if query.skill_hint == "quick-answer":
            raise InvalidParamsError("Use send() for QuickAgent Message responses")
        result = await self.send(params)
        assert isinstance(result, Task)
        return result

    async def send(
        self, params: SendMessageRequest, extensions: frozenset[str] = frozenset()
    ) -> Task | Message:
        query, modes = self._validate(params)
        message = params.message
        digest = hashlib.sha256(message.SerializeToString(deterministic=True)).hexdigest()
        active = self.runs.get(message.task_id)
        context_id = active.task.context_id if active else message.context_id or uuid4().hex
        # Preserve arrival order before asynchronous receipt lookups can reorder follow-ups.
        async with self._submission_lock(message.message_id), self._context_lock(context_id):
            if self.closing:
                raise UnsupportedOperationError("Server is shutting down")
            receipt = await self.store.receipt(message.message_id)
            if receipt:
                if receipt[0] != digest:
                    raise InvalidParamsError("messageId was already used for a different message")
                return await self.get(receipt[1])
            quick = await self.store.quick_receipt(message.message_id)
            if quick:
                if quick[0] != digest:
                    raise InvalidParamsError("messageId was already used for a different message")
                if quick[1] == "completed" and quick[2] is not None:
                    return Parse(quick[2], Message())
                raise InternalError(
                    "QuickAgent request failed or was interrupted; it was not retried"
                )
            if query.skill_hint == "quick-answer":
                if message.context_id or message.task_id or message.reference_task_ids:
                    raise InvalidParamsError(
                        "quick-answer is standalone; omit Context and Task IDs"
                    )
                if "text/plain" not in modes:
                    raise ContentTypeNotSupportedError("quick-answer requires text/plain output")
                async with self.lock:
                    if self.closing:
                        raise UnsupportedOperationError("Server is shutting down")
                    await self.store.begin_quick(message.message_id, digest)
                    job = asyncio.create_task(self._quick(message.message_id, query))
                    self.quick_jobs.add(job)
                try:
                    return await job
                finally:
                    self.quick_jobs.discard(job)
            active = self.runs.get(self.active_contexts.get(context_id, ""))
            if active is not None and active.initializing is not None:
                await active.initializing.wait_for(lambda: active.initializing is None)
            task = await self._submit(params, extensions, context_id)
            run = self.runs.get(task.id)
            if run is None or run.pending_followup is None:
                return task
            request_id = run.latest
            followup = run.pending_followup
        try:
            snapshot = await read_snapshot(self.service, run.session_id)
            await self.publish_application_artifacts(
                run, snapshot, request_id=request_id, complete=False, followup=followup
            )
        except Exception:
            async with self._context_lock(context_id):
                if self._is_current(run, request_id):
                    logger.exception("Could not refresh follow-up artifacts")
                    await self._fail(
                        run, "Could not sync task status." if run.english else "后台状态同步失败。"
                    )
        finally:
            async with self._context_lock(context_id):
                if self._is_current(run, request_id):
                    run.pending_followup = None
        return await self.get(task.id)

    @asynccontextmanager
    async def _submission_lock(self, message_id: str) -> AsyncGenerator[None]:
        entry = self.submission_locks.setdefault(message_id, SubmissionLock())
        entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.users -= 1
            if entry.users == 0:
                del self.submission_locks[message_id]

    async def _quick(self, message_id: str, query: QueryInput) -> Message:
        try:
            output: str | None = None
            async with aclosing(
                cast(
                    AsyncGenerator[dict[str, Any], None],
                    self.service.quick_session(
                        query.query,
                        application=self.application,
                        conversation_language=query.conversation_language,
                    ),
                )
            ) as events:
                async for event in events:
                    if event.get("type") == "completed":
                        output = str(event["output"])
            if output is None:
                raise RuntimeError("QuickAgent did not produce a final result")
            response = Message(
                message_id=uuid4().hex,
                role=Role.ROLE_AGENT,
                parts=[Part(text=output, media_type="text/plain")],
            )
            await self.store.finish_quick(message_id, response)
            return response
        except asyncio.CancelledError:
            await self.store.finish_quick(message_id, None)
            raise
        except Exception as exc:
            logger.exception("QuickAgent execution failed")
            await self.store.finish_quick(message_id, None)
            raise InternalError("QuickAgent execution failed; the request was not retried") from exc

    def _context_lock(self, context_id: str) -> asyncio.Lock:
        return self.context_locks.setdefault(context_id, asyncio.Lock())

    async def _submit(
        self, params: SendMessageRequest, extensions: frozenset[str], context_id: str
    ) -> Task:
        query, modes = self._validate(params)
        language = (query.conversation_language or "").partition("-")[0].lower() or None
        english = language == "en"
        message = params.message
        metadata = MessageToDict(message.metadata)
        is_preparation = metadata.get("preparation") is True
        digest = hashlib.sha256(message.SerializeToString(deterministic=True)).hexdigest()
        explicit = await self.get(message.task_id) if message.task_id else None
        if explicit is not None:
            if message.context_id and message.context_id != explicit.context_id:
                raise InvalidParamsError("contextId does not match taskId")
            if explicit.status.state in TERMINAL_TASK_STATES:
                raise UnsupportedOperationError("A terminal Task cannot accept new messages")
        new_context = not (message.context_id or message.task_id)
        if self.closing:
            raise UnsupportedOperationError("Server is shutting down")
        for reference in message.reference_task_ids:
            await self.get(reference)
        if not new_context:
            session_id = await self.store.session(context_id)
            if session_id is None:
                raise InvalidParamsError("Unknown contextId; omit it to create a context")
            if await self.store.needs_cleanup(session_id):
                await self.service.close_session(session_id, cancel_pending=True)
                await self.store.set_cleanup_pending(session_id, False)
            application = await self.store.application(context_id)
            if application is None:
                snapshot = await read_snapshot(self.service, session_id)
                application = snapshot.session.application or "default"
            if query.skill_hint is not None and query.skill_hint != application:
                raise InvalidParamsError(
                    f"Context uses {application}; start a new Context to change skill_hint"
                )
        else:
            application = self.application or query.skill_hint or "default"
            if self.application and query.skill_hint not in {None, self.application}:
                raise InvalidParamsError("skill_hint conflicts with the deployed Application")
            if application not in self.service.applications.names():
                raise InvalidParamsError(f"Unknown skill_hint: {application}")
            descriptor = await self.service.create_session(application=application)
            session_id = descriptor.session_id
            await self.store.add_context(context_id, session_id, application)
        active_id = self.active_contexts.get(context_id)
        if explicit is not None and explicit.id != active_id:
            raise UnsupportedOperationError("Task is not active")
        publication = PublicationContext(
            metadata=metadata,
            had_non_preparation=await self.store.had_non_preparation(context_id),
        )
        if active_id:
            run = self.runs[active_id]
            if run.unconfirmed:
                raise InternalError("Task status is unconfirmed because persistence failed")
            english = run.english
            if params.configuration.accepted_output_modes and modes != run.modes:
                raise InvalidParamsError("Output modes cannot change during a Task")
        else:
            task = Task(id=uuid4().hex, context_id=context_id)
            self._set_status(
                task,
                TaskState.TASK_STATE_SUBMITTED,
                "Request received." if english else "请求已接收。",
            )
            run = ActiveRun(
                task,
                session_id,
                {},
                modes,
                conversation_language=language,
                extensions=extensions,
            )
        incoming = Message()
        incoming.CopyFrom(message)
        incoming.context_id = context_id
        incoming.task_id = run.task.id
        updated = Task()
        updated.CopyFrom(run.task)
        updated.history.append(incoming)
        updated.status.timestamp.GetCurrentTime()
        try:
            await self._save_transition(run, updated)
            await self.store.remember(message.message_id, digest, run.task.id)
        except Exception as error:
            logger.exception("Could not persist receipt for task %s", run.task.id)
            await self._fail(
                run, "Could not save the request." if english else "后台未能保存请求。"
            )
            raise InternalError("Submission is unconfirmed because persistence failed") from error
        try:
            if not active_id:
                self.runs[run.task.id] = run
                self.active_contexts[context_id] = run.task.id
                # Let cancellation through while keeping later submissions in order.
                ready = asyncio.Condition(self._context_lock(context_id))
                run.initializing = ready
                setup = asyncio.create_task(self._initialize_run(run, publication, ready))
                try:
                    await ready.wait_for(setup.done)
                    if not self._is_current(run, ""):
                        await asyncio.gather(setup, return_exceptions=True)
                        return await self.get(run.task.id)
                    await setup
                finally:
                    run.initializing = None
                    ready.notify_all()
            request_id = await self.service.delegate(
                session_id,
                query.query,
                conversation_language=run.conversation_language
                if active_id
                else query.conversation_language,
            )
            await self.store.link(
                run.task.id, request_id, context_id, is_preparation=is_preparation
            )
            run.requests.add(request_id)
            run.order.append(request_id)
            run.latest = request_id
            if active_id:
                if (
                    not is_preparation
                    and not publication.had_non_preparation
                    and any(
                        publisher.uri in run.extensions
                        and isinstance(publisher, FollowupArtifactPublisher)
                        for publisher in self.artifact_publishers
                    )
                ):
                    # Refresh the baseline before the monitor projects the new request.
                    run.pending_followup = publication
                update = (
                    "Follow-up received. Adjusting the plan."
                    if english
                    else "已接收补充要求，正在调整执行。"
                )
                await self._status(run, run.task.status.state, update)
                await self._notify(run, "info", update)
            else:
                await self._notify(
                    run,
                    "info",
                    "Request received. Starting work." if english else "请求已接收，后台开始执行。",
                )
                monitor = asyncio.create_task(self._monitor(run))
                self.background.add(monitor)
                monitor.add_done_callback(self.background.discard)
        except Exception:
            logger.exception("Interax submission failed")
            await self._fail(
                run, "Request could not be accepted." if english else "后台未能接纳请求。"
            )
        return await self.get(run.task.id)

    async def _initialize_run(
        self, run: ActiveRun, publication: PublicationContext, ready: asyncio.Condition
    ) -> None:
        try:
            # Baseline reads and publisher setup can fail before Work receives the request.
            snapshot = await read_snapshot(self.service, run.session_id)
            baseline = content_projection(
                snapshot, self._files_url(run.task.context_id), english=run.english
            )
            publishers = [p for p in self.artifact_publishers if p.uri in run.extensions]
            existing_content = {
                identity
                for publisher in publishers
                if isinstance(publisher, ExistingContentPublisher)
                for identity in await asyncio.to_thread(publisher.existing_content, publication)
            }
            include_existing = {
                page.artifact_id
                for page in baseline.pages.values()
                if page.ready_content is not None and page.artifact_id in existing_content
            }
            run.baseline = {
                identity: fingerprint(artifact)
                for identity, artifact in baseline.artifacts.items()
                if identity not in include_existing
            }
            run.observed_pages = dict(baseline.pages)
            run.initial_pages = dict(baseline.pages)
            run.publication_state = {
                publisher.uri: await asyncio.to_thread(
                    initialize_publication, publisher, snapshot, publication
                )
                for publisher in publishers
            }
        finally:
            async with ready:
                ready.notify_all()

    def _files_url(self, context_id: str) -> str:
        return f"{self.public_url}/files/{context_id}"

    @staticmethod
    def _set_status(task: Task, state: TaskState, text: str) -> None:
        task.status.state = state
        task.status.timestamp.GetCurrentTime()
        message = Message(
            message_id=uuid4().hex,
            role=Role.ROLE_AGENT,
            task_id=task.id,
            context_id=task.context_id,
            parts=[Part(text=text, media_type="text/plain")],
        )
        task.status.message.CopyFrom(message)
        task.history.append(message)

    async def _fail(self, run: ActiveRun, text: str) -> None:
        try:
            try:
                await self.service.close_session(run.session_id, cancel_pending=True)
            except Exception:
                logger.exception("Could not isolate unfinished work for task %s", run.task.id)
                # Retry isolation before reusing this workspace, even after a restart.
                await self.store.set_cleanup_pending(run.session_id, True)
            await self._status(run, TaskState.TASK_STATE_FAILED, text)
        except Exception:
            logger.exception("Could not persist failure of task %s", run.task.id)
            run.unconfirmed = True
            self._broadcast(run, None)

    async def _merge_committed_artifacts(self, run: ActiveRun, updated: Task) -> None:
        # Only artifact saves can commit outside the Context lock. Their publisher
        # cannot acknowledge the commit until this transition releases the lock.
        committed = await self.get(run.task.id)
        if committed.status.state in TERMINAL_TASK_STATES:
            raise RuntimeError("Cannot update a terminal task")
        previous = {a.artifact_id: a for a in run.task.artifacts}
        for artifact in committed.artifacts:
            if previous.get(artifact.artifact_id) == artifact:
                continue
            existing = next(
                (a for a in updated.artifacts if a.artifact_id == artifact.artifact_id), None
            )
            if existing is None:
                updated.artifacts.append(artifact)
            else:
                existing.CopyFrom(artifact)
            self._announce_artifact(run, artifact, final=False)
        updated.status.timestamp.CopyFrom(committed.status.timestamp)

    async def _save_transition(self, run: ActiveRun, updated: Task) -> None:
        """Save under the Context lock without dropping a just-committed artifact."""
        if not run.latest:
            await self.store.tasks.save(updated, self.store.context)
        else:
            write = TaskWrite(timestamp=run.task.status.timestamp.ToJsonString())
            await self.store.tasks.save(updated, write)
            if not write.saved:
                await self._merge_committed_artifacts(run, updated)
                retry = TaskWrite(timestamp=updated.status.timestamp.ToJsonString())
                updated.status.timestamp.GetCurrentTime()
                await self.store.tasks.save(updated, retry)
                if not retry.saved:
                    raise RuntimeError("Task changed during a serialized transition")
        run.task = updated

    async def _status(self, run: ActiveRun, state: TaskState, text: str) -> None:
        updated = Task()
        updated.CopyFrom(run.task)
        self._set_status(updated, state, text)
        await self._save_transition(run, updated)
        if state in TERMINAL_TASK_STATES:
            artifact = timeline(run.task)
            if artifact is not None:
                self._announce_artifact(run, artifact, final=True)
        self._broadcast(
            run,
            TaskStatusUpdateEvent(
                task_id=run.task.id, context_id=run.task.context_id, status=run.task.status
            ),
        )
        if state in TERMINAL_TASK_STATES:
            self.active_contexts.pop(run.task.context_id, None)
            self.runs.pop(run.task.id, None)

    @staticmethod
    def _broadcast(run: ActiveRun, event: Event | None) -> None:
        for queue in tuple(run.subscribers):
            if queue.full():
                # Close a slow stream instead of dropping arbitrary deltas or growing forever.
                while not queue.empty():
                    queue.get_nowait()
                queue.put_nowait(None)
                run.subscribers.discard(queue)
            else:
                queue.put_nowait(event)

    async def _artifact(self, run: ActiveRun, artifact: Artifact, request_id: str) -> None:
        if not self._is_current(run, request_id) or artifact.parts[0].media_type not in run.modes:
            return
        if HTML_EXTENSION in artifact.extensions and artifact.parts[0].HasField("data"):
            data = MessageToDict(artifact.parts[0].data)
            if isinstance(data.get("htmlId"), str):
                copy = Artifact()
                copy.CopyFrom(artifact)
                data.pop("htmlVersion", None)
                copy.parts[0].ClearField("data")
                ParseDict(data, copy.parts[0].data)
                version = await self.store.html_version(
                    data["htmlId"],
                    hashlib.sha256(
                        copy.parts[0].data.SerializeToString(deterministic=True)
                    ).hexdigest(),
                )
                ParseDict({**data, "htmlVersion": version}, copy.parts[0].data)
                artifact = copy
        lock = self._context_lock(run.task.context_id)
        while True:
            async with lock:
                if not self._is_current(run, request_id):
                    return
                index = next(
                    (
                        i
                        for i, value in enumerate(run.task.artifacts)
                        if value.artifact_id == artifact.artifact_id
                    ),
                    None,
                )
                if index is not None and fingerprint(run.task.artifacts[index]) == fingerprint(
                    artifact
                ):
                    return
                updated = Task()
                updated.CopyFrom(run.task)
                if index is None:
                    updated.artifacts.append(artifact)
                else:
                    updated.artifacts[index].CopyFrom(artifact)
                write = ArtifactWrite(
                    timestamp=updated.status.timestamp.ToJsonString(), request_id=request_id
                )
                updated.status.timestamp.GetCurrentTime()
            await self.store.tasks.save(updated, write)
            async with lock:
                if not self._is_current(run, request_id):
                    return
                if run.task.status.timestamp.ToJsonString() != write.timestamp:
                    # A same-request notification won the race. Rebase on its snapshot.
                    continue
                if not write.saved:
                    raise RuntimeError("Artifact snapshot no longer matches stored task")
                run.task = updated
                self._announce_artifact(run, artifact, final=False)
                return

    def _announce_artifact(self, run: ActiveRun, artifact: Artifact, *, final: bool) -> None:
        self._broadcast(
            run,
            TaskArtifactUpdateEvent(
                task_id=run.task.id,
                context_id=run.task.context_id,
                artifact=artifact,
                append=False,
                last_chunk=final,
            ),
        )

    async def publish_notification(
        self, task_id: str, level: str, text: str, references: tuple[str, ...] = ()
    ) -> None:
        """Application entry point; persistence precedes delivery to every subscriber."""
        run = self.runs.get(task_id)
        if run is None:
            raise UnsupportedOperationError("Only active Tasks accept notifications")
        async with self._context_lock(run.task.context_id):
            if self.runs.get(task_id) is not run or run.unconfirmed:
                raise UnsupportedOperationError("Only active Tasks accept notifications")
            if references and not set(references) <= {a.artifact_id for a in run.task.artifacts}:
                await self._merge_committed_artifacts(run, run.task)
            await self._notify(run, level, text, references)

    async def _notify(
        self, run: ActiveRun, level: str, text: str, references: tuple[str, ...] = ()
    ) -> None:
        if MEDIA_TYPE not in run.modes:
            return
        full, delta, append = append_notification(
            run.task, level, text, references, english=run.english
        )
        updated = Task()
        updated.CopyFrom(run.task)
        existing = timeline(updated)
        if existing is None:
            updated.artifacts.append(full)
        else:
            existing.CopyFrom(full)
        updated.status.timestamp.GetCurrentTime()
        await self._save_transition(run, updated)
        self._broadcast(
            run,
            TaskArtifactUpdateEvent(
                task_id=run.task.id,
                context_id=run.task.context_id,
                artifact=delta,
                append=append,
                last_chunk=False,
            ),
        )

    async def _publish_content(
        self, run: ActiveRun, projection: ContentProjection, request_id: str
    ) -> None:
        """Persist complete collections before any notification may reference them."""
        # A file may disappear entirely from the source snapshot. Keep a versioned
        # empty collection, including when it only existed in the Task's baseline.
        known = {a.artifact_id for a in run.task.artifacts}
        missing = {key[0] for key in run.observed_pages if key[0] not in projection.artifacts}
        for identity in missing:
            projection.artifacts[identity] = html_artifact(
                run.session_id, identity, [], english=run.english
            )
        changed_pages = {
            page.artifact_id
            for key, page in projection.pages.items()
            if page != run.observed_pages.get(key)
        }
        changed_pages.update(
            page.artifact_id
            for key, page in run.observed_pages.items()
            if key not in projection.pages
        )
        for identity, artifact in projection.artifacts.items():
            if (
                identity in known
                or identity in changed_pages
                or fingerprint(artifact) != run.baseline.get(identity)
            ):
                await self._artifact(run, artifact, request_id)

    def _is_current(self, run: ActiveRun, request_id: str) -> bool:
        return (
            self.runs.get(run.task.id) is run and not run.unconfirmed and run.latest == request_id
        )

    async def publish_application_artifacts(
        self,
        run: ActiveRun,
        snapshot: StatusSnapshot,
        *,
        request_id: str,
        complete: bool,
        followup: PublicationContext | None = None,
    ) -> None:
        lock = self._context_lock(run.task.context_id)
        for publisher in self.artifact_publishers:
            if publisher.uri not in run.extensions:
                continue
            async with lock:
                if not self._is_current(run, request_id):
                    return
                baseline = run.publication_state[publisher.uri]
                requests = tuple(run.order)
                published = frozenset(a.artifact_id for a in run.task.artifacts)
            if followup is not None:
                if not isinstance(publisher, FollowupArtifactPublisher):
                    continue
                baseline = await asyncio.to_thread(publisher.followup_baseline, snapshot, followup)
                if baseline is None:
                    continue
                if not self._is_current(run, request_id):
                    return
            # A stale projection must not mutate the next request's baseline.
            baseline = deepcopy(baseline)
            artifacts = await asyncio.to_thread(
                publisher.project,
                snapshot,
                baseline,
                session_id=run.session_id,
                requests=requests,
                complete=complete,
                published=published,
            )
            for artifact in artifacts:
                await self._artifact(run, artifact, request_id)
            async with lock:
                if not self._is_current(run, request_id):
                    return
                run.publication_state[publisher.uri] = baseline

    async def _publish_pages(self, run: ActiveRun, projection: ContentProjection) -> None:
        """First-result respond is independent of public-description deltas."""
        available = {a.artifact_id for a in run.task.artifacts}
        for key, page in projection.pages.items():
            previous = run.observed_pages.get(key)
            if page == previous:
                continue
            initial = run.initial_pages.get(key)
            first_result = (
                not run.announced_first_page
                and page.ready_content is not None
                and (initial is None or initial.ready_content != page.ready_content)
                and page.artifact_id in available
            )
            text = page_changes(previous, page)
            if first_result and run.english:
                text = "The first page is ready.\n" + (text or f"{page.label} has new content.")
            elif first_result:
                text = "本次任务的首份页面成果已可展示。\n" + (
                    text or f"{page.label}已有新的可见内容。"
                )
            if not text:
                continue
            references = (page.artifact_id,) if page.artifact_id in available else ()
            await self._notify(run, "respond" if first_result else "info", text, references)
            if first_result:
                run.announced_first_page = True
        for key, page in run.observed_pages.items():
            if key not in projection.pages:
                references = (page.artifact_id,) if page.artifact_id in available else ()
                text = page_changes(page, None)
                if text:
                    await self._notify(run, "info", text, references)
        run.observed_pages = dict(projection.pages)

    async def _monitor(self, run: ActiveRun) -> None:
        lock = self._context_lock(run.task.context_id)
        while not self.closing:
            await asyncio.sleep(self.poll_interval)
            if self.runs.get(run.task.id) is not run or run.unconfirmed:
                return
            if run.pending_followup is not None:
                continue
            request_id = run.latest
            try:
                # Follow-ups and cancellation may supersede even a failed snapshot read.
                snapshot = await read_snapshot(self.service, run.session_id)
                async with lock:
                    if self.runs.get(run.task.id) is not run or run.unconfirmed:
                        return
                    if request_id != run.latest:
                        continue
                    latest = next(
                        (r for r in snapshot.requests if r.request_id == run.latest), None
                    )
                    if latest is None:
                        continue
                    progress = (run.latest, latest.state)
                    if progress != run.progress:
                        run.progress = progress
                        if latest.state in {"planning", "processing"}:
                            await self._status(
                                run,
                                TaskState.TASK_STATE_WORKING,
                                "Processing request." if run.english else "正在处理请求。",
                            )
                    projection = content_projection(
                        snapshot, self._files_url(run.task.context_id), english=run.english
                    )
                    if (
                        latest.state == "completed"
                        and not (latest.answer or "").strip()
                        and not any(
                            item.request_id == run.latest and item.status == "done"
                            for item in snapshot.plan_items
                        )
                        and not any(
                            page.ready_content is not None and page != run.initial_pages.get(key)
                            for key, page in projection.pages.items()
                        )
                    ):
                        latest = latest.model_copy(update={"state": "failed"})
                    finished = latest.state in {"completed", "failed", "cancelled", "superseded"}
                await self._publish_content(run, projection, request_id)
                await self.publish_application_artifacts(
                    run, snapshot, request_id=request_id, complete=finished
                )
                summary = None
                async with lock:
                    if not self._is_current(run, request_id):
                        continue
                    plan = plan_projection(snapshot, run.requests)
                    changes = plan_changes(run.observed_plan, plan, english=run.english)
                    if changes:
                        await self._notify(run, "info", changes)
                    run.observed_plan = plan
                    await self._publish_pages(run, projection)
                    if latest.state not in {"completed", "failed", "cancelled", "superseded"}:
                        continue
                    if latest.state == "completed":
                        delivered = sum(
                            page.ready_content is not None
                            and page.artifact_id in {a.artifact_id for a in run.task.artifacts}
                            and page != run.initial_pages.get(key)
                            for key, page in projection.pages.items()
                        )
                        summary = (
                            f"本次任务已完成，已交付 {delivered} 个页面的生成或更新成果。"
                            if delivered
                            else "本次任务已完成。"
                        )
                        if run.english:
                            summary = "Task completed."
                            if delivered:
                                unit = "page" if delivered == 1 else "pages"
                                summary += f" Created or updated {delivered} {unit}."
                if summary is not None:
                    answer = Artifact(
                        artifact_id="answer",
                        name="Answer" if run.english else "回复",
                        parts=[Part(text=latest.answer or summary, media_type="text/plain")],
                    )
                    await self._artifact(run, answer, request_id)
                async with lock:
                    if not self._is_current(run, request_id):
                        continue
                    # Final delivery markers precede the terminal task status.
                    for artifact in list(run.task.artifacts):
                        if MEDIA_TYPE == artifact.parts[0].media_type:
                            continue
                        self._announce_artifact(run, artifact, final=True)
                    if latest.state == "completed":
                        await self._status(
                            run,
                            TaskState.TASK_STATE_COMPLETED,
                            "Task completed." if run.english else "任务已完成。",
                        )
                    else:
                        canceled = latest.state in {"cancelled", "superseded"}
                        failure = "后台执行中断或失败；已有产物已保留。"
                        if run.english:
                            failure = (
                                "Task canceled. Existing results were kept."
                                if canceled
                                else "Task failed. Existing results were kept."
                            )
                        await self._status(
                            run,
                            TaskState.TASK_STATE_CANCELED
                            if canceled
                            else TaskState.TASK_STATE_FAILED,
                            latest.error or failure,
                        )
                    return
            except Exception:
                async with lock:
                    if self.runs.get(run.task.id) is not run or run.unconfirmed:
                        return
                    if request_id != run.latest:
                        continue
                    logger.exception("Interax observation failed")
                    await self._fail(
                        run, "Could not sync task status." if run.english else "后台状态同步失败。"
                    )
                    return

    async def watch(
        self, task_id: str, *, require_active: bool = False
    ) -> AsyncGenerator[Event, None]:
        queue: asyncio.Queue[Event | None] = asyncio.Queue(maxsize=128)
        active = self.runs.get(task_id)
        context_id = active.task.context_id if active else (await self.get(task_id)).context_id
        async with self._context_lock(context_id):
            task = await self.get(task_id)
            terminal = task.status.state in TERMINAL_TASK_STATES
            if require_active and terminal:
                raise UnsupportedOperationError("Cannot subscribe to a terminal Task; use GetTask")
            run = self.runs.get(task_id)
            if run is not None:
                run.subscribers.add(queue)
        try:
            yield task
            if terminal:
                return
            while True:
                event = await queue.get()
                if event is None:
                    if run is not None and run.unconfirmed:
                        raise InternalError("Task status is unconfirmed because persistence failed")
                    return
                yield event
                if (
                    isinstance(event, TaskStatusUpdateEvent)
                    and event.status.state in TERMINAL_TASK_STATES
                ):
                    return
        finally:
            if run is not None:
                run.subscribers.discard(queue)

    async def cancel(self, task_id: str) -> Task:
        active = self.runs.get(task_id)
        context_id = active.task.context_id if active else (await self.get(task_id)).context_id
        async with self._context_lock(context_id):
            task = await self.get(task_id)
            if task.status.state in TERMINAL_TASK_STATES:
                raise TaskNotCancelableError("Task is already terminal")
            run = self.runs[task_id]
            # Work can report cancellation before it persists the queued items' retry flags.
            await self.store.set_cleanup_pending(run.session_id, True)
            await self.service.close_session(run.session_id, cancel_pending=True)
            await self.store.set_cleanup_pending(run.session_id, False)
            await self._status(
                run,
                TaskState.TASK_STATE_CANCELED,
                "Task canceled. Existing results were kept."
                if run.english
                else "任务已取消，已有产物已保留。",
            )
            return await self.get(task_id)

    async def close(self) -> None:
        self.closing = True
        try:
            async with self.lock:
                quick_jobs = tuple(self.quick_jobs)
                for job in quick_jobs:
                    job.cancel()
            if quick_jobs:
                await asyncio.gather(*quick_jobs, return_exceptions=True)
            if self.background:
                await asyncio.gather(*tuple(self.background), return_exceptions=True)
            async with self.lock:
                await self.service.close()
                for run in list(self.runs.values()):
                    await self._status(
                        run, TaskState.TASK_STATE_FAILED, interrupted_message(run.task)
                    )
        finally:
            await self.store.close()
            self.leases.close()
