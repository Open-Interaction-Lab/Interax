"""A2A protocol tests; controlled backend plus the real Interax steering path."""

# ruff: noqa: E402 -- The A2A integration is an optional installation extra.
from __future__ import annotations

import asyncio
import json
import socket
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Any, Literal, cast
from uuid import uuid4

import pytest
from anyio import fail_after

pytest.importorskip("a2a")
pytest.importorskip("sqlalchemy")

import httpx
import uvicorn
from a2a.client import ClientConfig, create_client
from a2a.server.context import ServerCallContext
from a2a.server.events import Event
from a2a.types import (
    Artifact,
    GetTaskRequest,
    ListTasksRequest,
    Message,
    Part,
    Role,
    SendMessageRequest,
    StreamResponse,
    SubscribeToTaskRequest,
    Task,
    TaskArtifactUpdateEvent,
    TaskState,
    TaskStatusUpdateEvent,
)
from a2a.utils.errors import (
    ContentTypeNotSupportedError,
    InternalError,
    InvalidParamsError,
    TaskNotCancelableError,
    UnsupportedOperationError,
)
from google.protobuf.json_format import MessageToDict
from starlette.applications import Starlette

from a2a_adapters import MESSAGE_IDEMPOTENCY_EXTENSION
from a2a_adapters.__main__ import load_backend_config
from a2a_adapters.artifacts import HTML_EXTENSION, PROFILE_EXTENSION, content_projection
from a2a_adapters.extensions import ArtifactPublisher, PublicationContext
from a2a_adapters.handler import InteraxRequestHandler
from a2a_adapters.inputs import parse_input
from a2a_adapters.notifications import EXTENSION, MEDIA_TYPE, timeline
from a2a_adapters.runtime import TERMINAL_TASK_STATES, AdapterRuntime
from a2a_adapters.server import create_app
from a2a_adapters.source import read_snapshot
from a2a_adapters.store import AdapterStore, ArtifactWrite
from interax_work import StreamingEvent, TaskContext
from interax_work.applications import AgentApplication, ApplicationRegistry
from interax_work.harness import SessionDescriptor, SessionService
from interax_work.harness.catalog import SessionCatalog
from interax_work.skill_runtime import SessionExample
from interax_work.status import render_status
from interax_work.status_view import (
    BoardStatus,
    ItemStatus,
    PageStatus,
    PlanStatus,
    RequestStatus,
    RevisionStatus,
    SessionStatus,
    StatusSnapshot,
)
from interax_work.streaming import EventEmitter, SessionAgent
from interax_work.testing import ScriptedModel, assistant_message

from .helpers import CallbackExecutor, item
from .test_skill_runtime import root_config


def message(text: str = "Make a page", **fields: Any) -> SendMessageRequest:
    return SendMessageRequest(
        message=Message(
            message_id=uuid4().hex,
            role=Role.ROLE_USER,
            parts=[Part(text=text)],
            **fields,
        )
    )


def test_a2a_backend_parser_accepts_shared_framework_config() -> None:
    config = load_backend_config(Path(__file__).parents[1] / "interax.example.toml")

    assert set(config.providers) == {"deepseek"}


class MemoryBackend:
    """Controllable STATUS producer; never contacts a real provider."""

    def __init__(self) -> None:
        self.applications = ApplicationRegistry()
        self.applications.register(AgentApplication(name="default"))
        self.snapshots: dict[str, StatusSnapshot] = {}
        self.submissions: list[tuple[str, str, str]] = []
        self.closed: list[str] = []
        self.languages: list[str | None] = []

    async def create_session(self, *, application: str | None = None) -> SessionDescriptor:
        identity = uuid4().hex
        self.snapshots[identity] = StatusSnapshot(
            session=SessionStatus(session_id=identity),
            renderboard=BoardStatus(mode="single"),
        )
        return SessionDescriptor(identity, None)

    async def status_text(self, session_id: str) -> str:
        return render_status(self.snapshots[session_id])

    async def quick_session(
        self, goal: str, *, application: str | None = None, conversation_language: str | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        self.languages.append(conversation_language)
        yield {"type": "completed", "output": goal}

    async def delegate(
        self, session_id: str, goal: str, *, conversation_language: str | None = None
    ) -> str:
        self.languages.append(conversation_language)
        snapshot = self.snapshots[session_id]
        identity = uuid4().hex
        old = tuple(
            request.model_copy(update={"state": "superseded"})
            if request.state in {"received", "processing"}
            else request
            for request in snapshot.requests
        )
        request = RequestStatus(
            request_id=identity,
            input=goal,
            abstract="Working",
            state="processing",
            created_at="now",
        )
        plan = PlanStatus(
            id="private-plan-id",
            title="制作页面",
            abstract="完成页面内容",
            status="processing",
            request_id=identity,
            depends_on=("private-dependency",),
            worker_tools=("private-tool",),
        )
        self.snapshots[session_id] = snapshot.model_copy(
            update={
                "requests": (*old, request),
                "plan_items": (*snapshot.plan_items, plan),
            }
        )
        self.submissions.append((session_id, identity, goal))
        return identity

    def finish(self, session_id: str, *, html: str = "<h1>Result</h1>") -> None:
        snapshot = self.snapshots[session_id]
        latest = snapshot.requests[-1].model_copy(
            update={
                "state": "completed",
                "abstract": "完成",
                "answer": "这是最终答案",
            }
        )
        page = PageStatus(
            pageid=0,
            title="结果",
            abstract="结果页面",
            status="active",
            index=0,
            html_path="renderboard/pages/0.html",
            html=html,
        )
        self.snapshots[session_id] = snapshot.model_copy(
            update={
                "requests": (*snapshot.requests[:-1], latest),
                "renderboard": BoardStatus(mode="single", pages=(page,)),
                "items": (
                    ItemStatus(
                        id="content-0",
                        kind="renderboard/item",
                        title="结果元素",
                        abstract="完整内容摘要",
                        active_revision=1,
                        pageid=0,
                        revisions=(
                            RevisionStatus(
                                abstract="内容摘要", item_id="content-0", revision=1, content=html
                            ),
                        ),
                    ),
                ),
            }
        )

    async def close_session(self, session_id: str, *, cancel_pending: bool = False) -> None:
        self.closed.append(session_id)

    async def close(self) -> None:
        for identity in self.snapshots:
            await self.close_session(identity)


def patch_memory_snapshots(monkeypatch: pytest.MonkeyPatch) -> None:
    async def read(service: SessionService, session_id: str) -> StatusSnapshot:
        if isinstance(service, MemoryBackend):
            return service.snapshots[session_id]
        return await read_snapshot(service, session_id)

    monkeypatch.setattr("a2a_adapters.runtime.read_snapshot", read)


@pytest.fixture(autouse=True)
def controlled_snapshots(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_memory_snapshots(monkeypatch)


@asynccontextmanager
async def runtime_fixture(
    path: Path, artifact_publishers: tuple[ArtifactPublisher, ...] = ()
) -> AsyncGenerator[tuple[AdapterRuntime, MemoryBackend], None]:
    backend = MemoryBackend()
    runtime = AdapterRuntime(
        cast(SessionService, backend),
        AdapterStore(path / "state.sqlite3"),
        artifact_publishers=artifact_publishers,
        public_url="http://test",
        poll_interval=0.01,
    )
    await runtime.start()
    try:
        yield runtime, backend
    finally:
        await runtime.close()


async def terminal(runtime: AdapterRuntime, task_id: str) -> Task:
    async def wait() -> Task:
        while True:
            task = await runtime.get(task_id)
            if task.status.state in TERMINAL_TASK_STATES:
                return task
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(wait(), 5)


async def test_submission_lock_is_reclaimed_after_its_waiters_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        request = message()
        message_id = request.message.message_id
        receiving = asyncio.Event()
        release = asyncio.Event()
        receipt = runtime.store.receipt
        receipt_calls = 0

        async def read_receipt(identity: str) -> tuple[str, str] | None:
            nonlocal receipt_calls
            receipt_calls += 1
            if receipt_calls == 1:
                receiving.set()
                await release.wait()
            return await receipt(identity)

        monkeypatch.setattr(runtime.store, "receipt", read_receipt)
        holder = asyncio.create_task(runtime.submit(request))
        await asyncio.wait_for(receiving.wait(), 5)
        queued = asyncio.Event()

        async def submit_again() -> Task:
            queued.set()
            return await runtime.submit(request)

        waiter = asyncio.create_task(submit_again())
        await asyncio.wait_for(queued.wait(), 5)
        cancelled = asyncio.create_task(submit_again())
        await asyncio.sleep(0)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        assert message_id in runtime.submission_locks
        release.set()
        first, duplicate = await asyncio.wait_for(asyncio.gather(holder, waiter), 5)

        assert message_id not in runtime.submission_locks
        assert (await runtime.submit(request)).id == first.id == duplicate.id
        assert message_id not in runtime.submission_locks
        assert len(backend.submissions) == 1
        request.message.parts[0].text = "different work under the same ID"
        with pytest.raises(InvalidParamsError, match="already used") as failure:
            await runtime.submit(request)
        assert failure.value
        assert message_id not in runtime.submission_locks


async def test_steering_receipts_and_task_boundary(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        first_message = message()
        first = await runtime.submit(first_message)
        second_message = message("Make it blue", context_id=first.context_id)
        second = await runtime.submit(second_message)
        assert second.id == first.id
        assert len(backend.submissions) == 2
        await asyncio.sleep(0.04)
        assert (await runtime.get(first.id)).status.state not in TERMINAL_TASK_STATES
        assert (await runtime.submit(second_message)).id == first.id
        assert len(backend.submissions) == 2
        backend.finish(backend.submissions[-1][0])
        finished = await terminal(runtime, first.id)
        assert finished.status.state == TaskState.TASK_STATE_COMPLETED
        assert {artifact.artifact_id for artifact in finished.artifacts} == {
            "notifications",
            "presentation",
            "answer",
        }
        encoded = json.dumps(MessageToDict(finished))
        assert "private-plan-id" not in encoded and "private-tool" not in encoded
        assert "private-dependency" not in encoded
        inputs = [entry for entry in finished.history if entry.role == Role.ROLE_USER]
        assert [entry.message_id for entry in inputs] == [
            first_message.message.message_id,
            second_message.message.message_id,
        ]
        # Retrying the original message after completion still does not execute twice.
        assert (await runtime.submit(first_message)).id == first.id
        with pytest.raises(UnsupportedOperationError):
            await runtime.submit(message("more", task_id=first.id))
        third = await runtime.submit(message("Next task", context_id=first.context_id))
        assert third.id != first.id and third.context_id == first.context_id
        backend.finish(backend.submissions[-1][0])
        final = await terminal(runtime, third.id)
        assert "presentation" not in {artifact.artifact_id for artifact in final.artifacts}


@pytest.mark.parametrize("action", ["followup", "cancel", "failed_read"])
async def test_slow_snapshot_does_not_block_other_contexts_or_commit_stale_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        first = await runtime.submit(message("First"))
        session = backend.submissions[-1][0]
        other = await runtime.submit(message("Other"))
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow_read(service: SessionService, session_id: str) -> StatusSnapshot:
            current = backend.snapshots[session_id]
            if session_id != session or entered.is_set():
                return current
            backend.finish(session_id, html="<p>Obsolete page</p>")
            stale = backend.snapshots[session_id]
            backend.snapshots[session_id] = current
            entered.set()
            await release.wait()
            if action == "failed_read":
                raise OSError("stale failure")
            return stale

        monkeypatch.setattr("a2a_adapters.runtime.read_snapshot", slow_read)
        stopped = None
        await asyncio.wait_for(entered.wait(), 5)
        try:
            with fail_after(3):
                canceled, third = await asyncio.gather(
                    runtime.cancel(other.id), runtime.submit(message("Independent"))
                )
                assert canceled.status.state == TaskState.TASK_STATE_CANCELED
                assert third.context_id not in {first.context_id, other.context_id}
                if action == "cancel":
                    stopped = await runtime.cancel(first.id)
                    assert stopped.status.state == TaskState.TASK_STATE_CANCELED
                else:
                    updated = await runtime.submit(message("Latest", task_id=first.id))
                    assert updated.id == first.id
                    backend.finish(session, html="<p>Current page</p>")
        finally:
            release.set()
        final = await terminal(runtime, first.id)
        if action == "cancel":
            assert stopped is not None and final == stopped
        else:
            assert final.status.state == TaskState.TASK_STATE_COMPLETED
            assert "Current page" in presentation(final)["pages"][0]["html"]
        assert "Obsolete page" not in json.dumps(MessageToDict(final))


@pytest.mark.parametrize("action", ["independent", "cancel", "followup", "handoff_cancel"])
async def test_slow_application_publisher_does_not_block_task_control(
    tmp_path: Path,
    action: str,
) -> None:
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()

    class SlowPublisher:
        uri = "https://test/slow"
        description = "Slow projection"
        media_type = "application/json"

        def initialize(self, snapshot: StatusSnapshot) -> list[str]:
            return []

        def followup_baseline(
            self, snapshot: StatusSnapshot, context: PublicationContext
        ) -> list[str]:
            return []

        def project(
            self,
            snapshot: StatusSnapshot,
            baseline: object,
            *,
            session_id: str,
            requests: Sequence[str],
            complete: bool,
            published: frozenset[str],
        ) -> Sequence[Artifact]:
            assert isinstance(baseline, list)
            entries = cast(list[str], baseline)
            if len(requests) == (2 if action == "handoff_cancel" else 1):
                entries.append("stale")
                loop.call_soon_threadsafe(started.set)
                if not release.wait(10):
                    raise TimeoutError("Publisher blocked the event loop")
            return (
                Artifact(
                    artifact_id="projection",
                    parts=[Part(text=",".join(entries) or "fresh", media_type="text/plain")],
                ),
            )

    async with runtime_fixture(tmp_path, (SlowPublisher(),)) as (runtime, backend):
        first = message(metadata={"preparation": action == "handoff_cancel"})
        task = await runtime.send(first, frozenset({SlowPublisher.uri}))
        assert isinstance(task, Task)
        handoff = None
        canceled = None
        if action == "handoff_cancel":
            handoff = asyncio.create_task(runtime.submit(message("Take over", task_id=task.id)))
        try:
            await asyncio.wait_for(started.wait(), 5)
            other = await asyncio.wait_for(runtime.submit(message("Other task")), 3)
            assert other.context_id != task.context_id
            if action in {"cancel", "handoff_cancel"}:
                canceled = await asyncio.wait_for(runtime.cancel(task.id), 3)
                assert canceled.status.state == TaskState.TASK_STATE_CANCELED
            elif action == "followup":
                updated = await asyncio.wait_for(
                    runtime.submit(message("Latest", task_id=task.id)), 3
                )
                assert updated.id == task.id
        finally:
            release.set()
        if action in {"cancel", "handoff_cancel"}:
            assert canceled is not None
            if action == "handoff_cancel":
                assert handoff is not None
                assert await handoff == canceled
            await runtime.cancel(other.id)
            assert await runtime.get(task.id) == canceled
            return
        backend.finish(backend.submissions[0][0])
        done = await terminal(runtime, task.id)
        assert done.status.state == TaskState.TASK_STATE_COMPLETED
        if action == "followup":
            artifact = next(a for a in done.artifacts if a.artifact_id == "projection")
            assert artifact.parts[0].text == "fresh"


@pytest.mark.parametrize("pause", ["save", "version", "initialize", "notify", "followup"])
async def test_cancel_during_publication_does_not_commit_late_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pause: str
) -> None:
    loop = asyncio.get_running_loop()
    entered, release = asyncio.Event(), asyncio.Event()
    allow_init = threading.Event()

    class Publisher:
        uri = "https://test/paused"
        description = "Controlled publication"
        media_type = "text/plain"

        def initialize(self, snapshot: StatusSnapshot) -> None:
            if pause == "initialize":
                loop.call_soon_threadsafe(entered.set)
                if not allow_init.wait(10):
                    raise TimeoutError("Initialization was not released")

        def project(
            self,
            snapshot: StatusSnapshot,
            baseline: object,
            *,
            session_id: str,
            requests: Sequence[str],
            complete: bool,
            published: frozenset[str],
        ) -> Sequence[Artifact]:
            text = "late" if len(requests) == 1 else "current"
            return [
                Artifact(artifact_id="paused", parts=[Part(text=text, media_type="text/plain")])
            ]

    async with runtime_fixture(tmp_path, (Publisher(),)) as (runtime, backend):
        save = runtime.store.tasks.save
        version = runtime.store.html_version
        resumed = asyncio.Event()

        async def slow_save(task: Task, context: ServerCallContext) -> None:
            if not entered.is_set() and any(a.artifact_id == "paused" for a in task.artifacts):
                entered.set()
                await release.wait()
                await save(task, context)
                resumed.set()
            else:
                await save(task, context)

        async def slow_version(html_id: str, digest: str) -> int:
            entered.set()
            await release.wait()
            value = await version(html_id, digest)
            resumed.set()
            return value

        if pause in {"save", "notify", "followup"}:
            monkeypatch.setattr(runtime.store.tasks, "save", slow_save)
        if pause == "version":
            monkeypatch.setattr(runtime.store, "html_version", slow_version)
        request = message()
        extensions: frozenset[str] = (
            frozenset() if pause == "version" else frozenset({Publisher.uri})
        )
        sending = asyncio.create_task(runtime.send(request, extensions))
        try:
            if pause == "version":
                await sending
                backend.finish(backend.submissions[-1][0])
            await asyncio.wait_for(entered.wait(), 5)
            [task] = await runtime.store.all_tasks()
            with fail_after(5):
                async with aclosing(runtime.watch(task.id)) as events:
                    assert isinstance(await anext(events), Task)
                    if pause in {"notify", "followup"}:
                        await runtime.publish_notification(
                            task.id, "info", "keep this notification"
                        )
                        if pause == "followup":
                            updated = await runtime.submit(message("Latest", task_id=task.id))
                            assert updated.id == task.id
                        backend.finish(backend.submissions[-1][0])
                        release.set()
                        published = [
                            event.artifact.parts[0].text
                            async for event in events
                            if isinstance(event, TaskArtifactUpdateEvent)
                            and event.artifact.artifact_id == "paused"
                            and not event.last_chunk
                        ]
                        assert published == ["current" if pause == "followup" else "late"]
                        done = await runtime.get(task.id)
                        assert done.status.state == TaskState.TASK_STATE_COMPLETED
                        assert any(
                            note["text"] == "keep this notification" for note in notices(done)
                        )
                        return
                    canceled = await asyncio.wait_for(runtime.cancel(task.id), 3)
                    assert canceled.status.state == TaskState.TASK_STATE_CANCELED
                    assert backend.closed == list(backend.snapshots)
                    assert not any(
                        a.artifact_id in {"paused", "presentation"} for a in canceled.artifacts
                    )
                    assert not [
                        event
                        async for event in events
                        if isinstance(event, TaskArtifactUpdateEvent)
                        and event.artifact.artifact_id in {"paused", "presentation"}
                    ]
        finally:
            allow_init.set()
            release.set()
            await sending
        if pause == "initialize":
            assert not backend.submissions
        else:
            await asyncio.wait_for(resumed.wait(), 5)
        assert await runtime.submit(request) == canceled
    # Shutdown has drained all monitor writes. Check the durable snapshot independently.
    store = AdapterStore(tmp_path / "state.sqlite3")
    try:
        assert await store.tasks.get(task.id, store.context) == canceled
    finally:
        await store.close()


@pytest.mark.parametrize("action", ["cancel", "followup", "notify", "reference"])
async def test_committed_page_survives_concurrent_task_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    committed, release = asyncio.Event(), asyncio.Event()
    async with runtime_fixture(tmp_path) as (runtime, backend):
        save = runtime.store.tasks.save

        async def pause_after_commit(task: Task, context: ServerCallContext) -> None:
            await save(task, context)
            if isinstance(context, ArtifactWrite) and context.saved and not committed.is_set():
                committed.set()
                await release.wait()

        monkeypatch.setattr(runtime.store.tasks, "save", pause_after_commit)
        request = message()
        task = await runtime.submit(request)
        session = backend.submissions[0][0]
        with fail_after(8):
            async with aclosing(runtime.watch(task.id)) as existing:
                assert isinstance(await anext(existing), Task)
                try:
                    set_page(backend, session, 0, text="Already visible")
                    await committed.wait()
                    visible = presentation(await runtime.get(task.id))
                    assert "Already visible" in visible["pages"][0]["html"]
                    async with aclosing(runtime.watch(task.id)) as late:
                        first = await anext(late)
                        assert isinstance(first, Task) and presentation(first) == visible
                        if action == "followup":
                            updated = await runtime.submit(message("Keep this", task_id=task.id))
                            assert presentation(updated) == visible
                        elif action in {"notify", "reference"}:
                            references = ("presentation",) if action == "reference" else ()
                            await runtime.publish_notification(
                                task.id, "info", "Page saved", references
                            )
                            updated = await runtime.get(task.id)
                            assert presentation(updated) == visible
                            assert notices(updated)[-1]["text"] == "Page saved"
                        canceled = await runtime.cancel(task.id)
                        assert canceled.status.state == TaskState.TASK_STATE_CANCELED
                        assert presentation(canceled) == visible
                        for stream in (existing, late):
                            events = [event async for event in stream]
                            assert isinstance(events[-1], TaskStatusUpdateEvent)
                            assert events[-1].status.state == TaskState.TASK_STATE_CANCELED
                            pages = [
                                MessageToDict(event.artifact.parts[0].data)
                                for event in events
                                if isinstance(event, TaskArtifactUpdateEvent)
                                and event.artifact.artifact_id == "presentation"
                            ]
                            assert pages == [visible]
                finally:
                    release.set()
        assert await runtime.submit(request) == canceled
    store = AdapterStore(tmp_path / "state.sqlite3")
    try:
        assert await store.tasks.get(task.id, store.context) == canceled
    finally:
        await store.close()


async def test_concurrent_acceptance_and_validation(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        request = message()
        first, retry = await asyncio.gather(runtime.submit(request), runtime.submit(request))
        assert first.id == retry.id and len(backend.submissions) == 1
        messages = [message(str(i), context_id=first.context_id) for i in range(5)]
        tasks = await asyncio.gather(*(runtime.submit(entry) for entry in messages))
        assert {task.id for task in tasks} == {first.id}
        assert [goal for _, _, goal in backend.submissions[1:]] == ["0", "1", "2", "3", "4"]
        other = await runtime.submit(message("Different context"))
        assert other.context_id != first.context_id and len(runtime.runs) == 2
        with pytest.raises(InvalidParamsError):
            await runtime.submit(message("Mismatch", task_id=first.id, context_id=other.context_id))
        changed = SendMessageRequest()
        changed.CopyFrom(request)
        changed.message.parts[0].text = "different"
        with pytest.raises(InvalidParamsError):
            await runtime.submit(changed)
        unsupported = message()
        unsupported.message.parts[0].ClearField("text")
        unsupported.message.parts[0].url = "https://example.com/image.png"
        with pytest.raises(ContentTypeNotSupportedError):
            await runtime.submit(unsupported)
        with pytest.raises(InvalidParamsError):
            await runtime.submit(message("", context_id=first.context_id))
        with pytest.raises(InvalidParamsError):
            await runtime.submit(message(context_id="unknown"))


@pytest.mark.parametrize(
    ("language", "receipt"),
    [
        ("en", "Request received."),
        ("zh", "请求已接收。"),
        (None, "请求已接收。"),
        ("en-US", "Request received."),
    ],
)
async def test_conversation_language_reaches_delegation_and_quick_answer(
    tmp_path: Path, language: str | None, receipt: str
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        metadata = {"conversation_language": language} if language else {}
        task = await runtime.submit(message("做一份英文 PPT", metadata=metadata))
        assert task.status.message.parts[0].text == receipt
        assert backend.submissions[0][2] == "做一份英文 PPT"
        quick = await runtime.send(message("Quick", metadata={**metadata, "skill": "quick-answer"}))
        assert isinstance(quick, Message) and quick.parts[0].text == "Quick"
        assert backend.languages == [language, language]


@pytest.mark.parametrize(
    "invalid", [None, 1, True, {}, "", "en_US", "en--US", "en ", "en-12", "english"]
)
async def test_invalid_language_rejected_before_acceptance(tmp_path: Path, invalid: object) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        request = message(metadata={"conversation_language": invalid})
        with pytest.raises(InvalidParamsError, match="conversation_language"):
            await runtime.send(request)
        assert not backend.snapshots and not runtime.runs
        assert await runtime.store.receipt(request.message.message_id) is None


async def test_metadata_skill_selects_the_context_application(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        backend.applications.register(AgentApplication(name="live-slides"))
        request = message()
        request.message.metadata.update({"skill": "live-slides"})
        task = await runtime.submit(request)
        assert await runtime.store.application(task.context_id) == "live-slides"
        follow_up = message("More", context_id=task.context_id)
        assert (await runtime.submit(follow_up)).context_id == task.context_id
        conflicting = message("Switch", context_id=task.context_id)
        conflicting.message.metadata.update({"skill": "default"})
        with pytest.raises(InvalidParamsError):
            await runtime.submit(conflicting)
        unknown = message()
        unknown.message.metadata.update({"skill": "missing"})
        with pytest.raises(InvalidParamsError):
            await runtime.submit(unknown)


def test_metadata_skill_must_match_json_skill_hint() -> None:
    request = message()
    request.message.metadata.update({"skill": "live-slides"})
    assert parse_input(request.message).skill_hint == "live-slides"
    request.message.metadata.update({"skill": 3})
    with pytest.raises(InvalidParamsError):
        parse_input(request.message)
    structured = message()
    structured.message.parts[0].ClearField("text")
    structured.message.parts[0].data.struct_value.update(
        {"query": "Make a page", "skill_hint": "default"}
    )
    structured.message.parts[0].media_type = "application/json"
    structured.message.metadata.update({"skill": "live-slides"})
    with pytest.raises(InvalidParamsError):
        parse_input(structured.message)


async def test_english_task_progress_and_delivery(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message(metadata={"conversation_language": "EN-US"}))
        session = backend.submissions[0][0]
        set_page(backend, session, 0, abstract="Solar System")
        ready = await wait_task(
            runtime, task.id, lambda t: any(n["level"] == "respond" for n in notices(t))
        )
        assert ready.status.message.parts[0].text == "Processing request."
        assert any(n["text"] == "New plan: 制作页面" for n in notices(ready))
        page = next(n["text"] for n in notices(ready) if n["level"] == "respond")
        assert "The first page is ready." in page and "Page 1" in page
        assert "Solar System" in page and "当前元素" in page
        snapshot = backend.snapshots[session]
        request = snapshot.requests[0].model_copy(update={"state": "completed"})
        backend.snapshots[session] = snapshot.model_copy(update={"requests": (request,)})
        final = await terminal(runtime, task.id)
        assert final.status.message.parts[0].text == "Task completed."
        answer = next(a for a in final.artifacts if a.artifact_id == "answer")
        assert answer.parts[0].text == "Task completed. Created or updated 1 page."
        assert {a.name for a in final.artifacts} == {"Notifications", "HTML pages", "Answer"}


async def test_english_failure_and_cancellation(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message(metadata={"conversation_language": "en"}))
        followup = await runtime.submit(message("More", task_id=task.id))
        assert "received" in followup.status.message.parts[0].text.lower()
        assert backend.languages == ["en", "en"]
        canceled = await runtime.cancel(task.id)
        assert "Task canceled" in canceled.status.message.parts[0].text
        task = await runtime.submit(message(metadata={"conversation_language": "en"}))
        session = backend.submissions[-1][0]
        snapshot = backend.snapshots[session]
        request = snapshot.requests[0].model_copy(update={"state": "failed"})
        backend.snapshots[session] = snapshot.model_copy(update={"requests": (request,)})
        failed = await terminal(runtime, task.id)
        assert "Task failed" in failed.status.message.parts[0].text


async def test_cancel_stops_backend_and_context_survives(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message())
        await runtime.submit(message("Steer", task_id=task.id))
        canceled = await runtime.cancel(task.id)
        assert canceled.status.state == TaskState.TASK_STATE_CANCELED
        assert backend.closed == [backend.submissions[0][0]]
        with pytest.raises(TaskNotCancelableError):
            await runtime.cancel(task.id)
        followup = await runtime.submit(message("New", context_id=task.context_id))
        assert followup.id != task.id


async def test_slow_cancel_does_not_block_other_submissions_or_subscriptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        first = await runtime.submit(message("First"))
        entered, release = asyncio.Event(), asyncio.Event()
        original_close = backend.close_session

        async def slow_close(session_id: str, *, cancel_pending: bool = False) -> None:
            entered.set()
            await release.wait()
            await original_close(session_id, cancel_pending=cancel_pending)

        monkeypatch.setattr(backend, "close_session", slow_close)
        canceling = asyncio.create_task(runtime.cancel(first.id))
        try:
            await asyncio.wait_for(entered.wait(), 2)
            second = await asyncio.wait_for(runtime.submit(message("Second")), 2)
            assert second.id != first.id
            async with aclosing(runtime.watch(second.id, require_active=True)) as events:
                snapshot = await asyncio.wait_for(anext(events), 2)
                assert isinstance(snapshot, Task)
                assert snapshot.id == second.id
        finally:
            release.set()
            await asyncio.wait_for(canceling, 2)


async def test_disconnected_acceptance_is_durable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        entered, release = asyncio.Event(), asyncio.Event()
        original = backend.delegate

        async def delayed(
            session_id: str, goal: str, *, conversation_language: str | None = None
        ) -> str:
            entered.set()
            await release.wait()
            return await original(session_id, goal, conversation_language=conversation_language)

        monkeypatch.setattr(backend, "delegate", delayed)
        request = message()
        waiter = asyncio.create_task(runtime.durable(runtime.submit(request)))
        try:
            await asyncio.wait_for(entered.wait(), 3)
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiter
        finally:
            release.set()
        # A retry waits for acceptance to finish and receives the same Task.
        task = await asyncio.wait_for(runtime.submit(request), 3)
        assert len(backend.submissions) == 1
        backend.finish(backend.submissions[0][0])
        assert (await terminal(runtime, task.id)).status.state == TaskState.TASK_STATE_COMPLETED


@pytest.mark.parametrize("cleanup_fails", [False, True])
async def test_submission_failure_is_queryable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup_fails: bool
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):

        async def fail(
            session_id: str, goal: str, *, conversation_language: str | None = None
        ) -> str:
            raise RuntimeError("private provider details")

        async def fail_close(session_id: str, *, cancel_pending: bool = False) -> None:
            raise OSError("workspace unavailable")

        monkeypatch.setattr(backend, "delegate", fail)
        request = message()
        with monkeypatch.context() as fault:
            if cleanup_fails:
                fault.setattr(backend, "close_session", fail_close)
            task = await runtime.submit(request)
        assert task.status.state == TaskState.TASK_STATE_FAILED
        assert not runtime.runs and not runtime.active_contexts
        assert (await runtime.submit(request)).id == task.id
        assert "private provider details" not in json.dumps(MessageToDict(task))


async def test_initial_snapshot_failure_is_saved_before_work_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        request = message()

        async def unavailable(service: SessionService, session_id: str) -> StatusSnapshot:
            raise OSError("workspace unavailable")

        with monkeypatch.context() as fault:
            fault.setattr("a2a_adapters.runtime.read_snapshot", unavailable)
            failed = await runtime.submit(request)
            assert failed.status.state == TaskState.TASK_STATE_FAILED
            assert await runtime.submit(request) == failed
            assert await runtime.get(failed.id) == failed
            assert not backend.submissions
        continued = await runtime.submit(message("Retry", context_id=failed.context_id))
        assert continued.id != failed.id
        backend.finish(backend.submissions[-1][0])
        assert (
            await terminal(runtime, continued.id)
        ).status.state == TaskState.TASK_STATE_COMPLETED


async def test_unwritable_message_receipt_never_starts_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):

        async def reject_receipt(message_id: str, digest: str, task_id: str) -> None:
            raise OSError("state storage unavailable")

        with monkeypatch.context() as fault:
            fault.setattr(runtime.store, "remember", reject_receipt)
            with pytest.raises(InternalError, match="unconfirmed"):
                await runtime.submit(message())
        assert not backend.submissions
        assert backend.closed == list(backend.snapshots)
        tasks = await runtime.store.all_tasks()
        assert [task.status.state for task in tasks] == [TaskState.TASK_STATE_FAILED]


async def test_unwritable_terminal_state_is_unconfirmed_for_watch_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        request = message()
        task = await runtime.submit(request)
        saved = runtime.store.tasks.save

        async def reject_terminal(task: Task, context: ServerCallContext) -> None:
            if task.status.state in TERMINAL_TASK_STATES:
                raise OSError("state storage unavailable")
            await saved(task, context)

        async with aclosing(runtime.watch(task.id)) as events:
            assert isinstance(await anext(events), Task)
            with monkeypatch.context() as fault:
                fault.setattr(runtime.store.tasks, "save", reject_terminal)
                backend.finish(backend.submissions[-1][0])
                with pytest.raises(InternalError, match="unconfirmed"):
                    with fail_after(5):
                        async for event in events:
                            if isinstance(event, TaskStatusUpdateEvent):
                                assert event.status.state not in TERMINAL_TASK_STATES
                with pytest.raises(InternalError, match="unconfirmed"):
                    await runtime.get(task.id)
                with pytest.raises(InternalError, match="unconfirmed"):
                    await runtime.submit(request)
                assert len(backend.submissions) == 1


async def test_restart_fails_interrupted_tasks_and_preserves_history(tmp_path: Path) -> None:
    backend = MemoryBackend()
    descriptor = await backend.create_session()
    store = AdapterStore(tmp_path / "state.sqlite3")
    await store.initialize()
    await store.add_context("context", descriptor.session_id)
    interrupted = Task(id="interrupted", context_id="context")
    interrupted.status.state = TaskState.TASK_STATE_WORKING
    interrupted.status.timestamp.GetCurrentTime()
    interrupted.history.append(
        message("Original input", metadata={"conversation_language": "EN-US"}).message
    )
    completed = Task(id="completed", context_id="context")
    completed.status.state = TaskState.TASK_STATE_COMPLETED
    completed.status.timestamp.GetCurrentTime()
    for task in (interrupted, completed):
        await store.tasks.save(task, store.context)
    await store.close()
    runtime = AdapterRuntime(
        cast(SessionService, backend),
        AdapterStore(tmp_path / "state.sqlite3"),
        public_url="http://test",
    )
    await runtime.start()
    try:
        assert (await runtime.get("interrupted")).status.state == TaskState.TASK_STATE_FAILED
        assert "interrupted" in (await runtime.get("interrupted")).status.message.parts[0].text
        assert (await runtime.get("interrupted")).history[0].parts[0].text == "Original input"
        assert (await runtime.get("completed")).status.state == TaskState.TASK_STATE_COMPLETED
        assert backend.submissions == []
        task = await runtime.submit(message("Continue", context_id="context"))
        assert task.id not in {"interrupted", "completed"}
        duplicate = AdapterRuntime(
            cast(SessionService, MemoryBackend()),
            AdapterStore(tmp_path / "state.sqlite3"),
            public_url="http://test",
        )
        with pytest.raises(RuntimeError, match="already in use"):
            await duplicate.start()
    finally:
        await runtime.close()


async def test_list_tasks_limits_each_history_without_changing_stored_tasks(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        handler = InteraxRequestHandler(runtime)
        context = ServerCallContext()
        originals: dict[str, Task] = {}
        for goal in ("First task", "Second task"):
            task = await runtime.submit(message(goal))
            backend.finish(backend.submissions[-1][0])
            originals[task.id] = await terminal(runtime, task.id)

        listed = await handler.on_list_tasks(ListTasksRequest(history_length=1), context)
        assert {task.id for task in listed.tasks} == set(originals)
        for task in listed.tasks:
            assert list(task.history) == [originals[task.id].history[-1]]
            assert not task.artifacts

        first = await handler.on_list_tasks(
            ListTasksRequest(page_size=1, history_length=0, include_artifacts=True), context
        )
        assert first.total_size == 2 and first.next_page_token
        assert len(first.tasks) == 1
        assert not first.tasks[0].history and first.tasks[0].artifacts
        second = await handler.on_list_tasks(
            ListTasksRequest(page_token=first.next_page_token, include_artifacts=True), context
        )
        assert len(second.tasks) == 1 and not second.next_page_token
        assert second.tasks[0].id != first.tasks[0].id
        assert second.tasks[0] == originals[second.tasks[0].id]
        for task_id, original in originals.items():
            assert await runtime.get(task_id) == original


@pytest.mark.parametrize(
    "params",
    [
        ListTasksRequest(history_length=-1),
        ListTasksRequest(page_size=0),
        ListTasksRequest(page_size=101),
    ],
)
async def test_list_tasks_rejects_invalid_limits(tmp_path: Path, params: ListTasksRequest) -> None:
    async with runtime_fixture(tmp_path) as (runtime, _):
        with pytest.raises(InvalidParamsError):
            await InteraxRequestHandler(runtime).on_list_tasks(params, ServerCallContext())


async def test_subscribers_are_independent_and_ordered(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message())
        first = runtime.watch(task.id)
        second = runtime.watch(task.id)
        assert isinstance(await anext(first), Task)
        assert isinstance(await anext(second), Task)
        await first.aclose()
        assert len(runtime.runs[task.id].subscribers) == 1
        backend.finish(backend.submissions[-1][0])
        events = [event async for event in second]
        assert isinstance(events[-1], TaskStatusUpdateEvent)
        assert events[-1].status.state == TaskState.TASK_STATE_COMPLETED
        final_artifacts = events[-4:-1]
        assert len(final_artifacts) == 3
        assert all(
            isinstance(event, TaskArtifactUpdateEvent) and event.last_chunk
            for event in final_artifacts
        )
        with pytest.raises(UnsupportedOperationError):
            await anext(runtime.watch(task.id, require_active=True))


class _QuietConfig(uvicorn.Config):
    def configure_logging(self) -> None:
        """Leave process-wide loggers untouched; uvicorn would reset access-log levels."""


@asynccontextmanager
async def serve(app: Starlette, listener: socket.socket) -> AsyncGenerator[None, None]:
    server = uvicorn.Server(_QuietConfig(app, log_level="error", lifespan="on"))
    worker = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        for _ in range(200):
            if server.started:
                break
            if worker.done():
                await worker
            await asyncio.sleep(0.01)
        assert server.started
        yield
    finally:
        server.should_exit = True
        await asyncio.wait_for(worker, 8)
        listener.close()


@pytest.mark.parametrize(
    ("application", "allow_quick_answer"),
    [(None, True), ("live-slides", True), ("custom-app", True), ("live-lecture", False)],
)
async def test_agent_card_skills_match_deployment(
    tmp_path: Path, application: str | None, allow_quick_answer: bool
) -> None:
    backend = MemoryBackend()
    backend.applications.register(AgentApplication(name="live-slides", description="制作课件"))
    backend.applications.register(AgentApplication(name="custom-app", description="自定义应用"))
    backend.applications.register(AgentApplication(name="live-lecture", description="讲课"))
    app = create_app(
        cast(SessionService, backend),
        database=tmp_path / "state.sqlite3",
        public_url="http://test",
        application=application,
        allow_quick_answer=allow_quick_answer,
        poll_interval=0.01,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            response = await http.get("/.well-known/agent-card.json")
            response.raise_for_status()
            skills = {skill["id"]: skill for skill in response.json()["skills"]}
            expected = {application} if application else set(backend.applications.names())
            assert set(skills) == (expected | ({"quick-answer"} if allow_quick_answer else set()))
            if allow_quick_answer:
                assert skills["quick-answer"]["inputModes"] == ["text/plain", "application/json"]
            runtime = cast(AdapterRuntime, app.state.a2a_runtime)
            for name in expected:
                assert name is not None
                registered = backend.applications.get(name)
                if registered.description:
                    assert skills[name]["description"].startswith(registered.description)
                request = message()
                request.message.metadata.update({"skill": name})
                task = await runtime.submit(request)
                assert await runtime.store.application(task.context_id) == name
            if application:
                request = message()
                request.message.metadata.update({"skill": "default"})
                with pytest.raises(InvalidParamsError, match="deployed Application"):
                    await runtime.submit(request)
            if not allow_quick_answer:
                request = message()
                request.message.metadata.update({"skill": "quick-answer"})
                with pytest.raises(InvalidParamsError, match="disabled"):
                    await runtime.send(request)


def test_agent_card_rejects_unknown_deployed_application(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="Application does not exist: missing"):
        create_app(
            cast(SessionService, MemoryBackend()),
            database=tmp_path / "state.sqlite3",
            public_url="http://test",
            application="missing",
        )


async def test_official_client_and_actual_sse_disconnect(tmp_path: Path) -> None:
    backend = MemoryBackend()
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    app = create_app(
        cast(SessionService, backend),
        database=tmp_path / "state.sqlite3",
        public_url=url,
        token="test-token",
        poll_interval=0.01,
    )
    async with serve(app, listener):
        async with httpx.AsyncClient(timeout=5) as http:
            assert (await http.post(f"{url}/a2a", json={})).status_code == 401
            card = (await http.get(f"{url}/.well-known/agent-card.json")).json()
            assert card["capabilities"]["streaming"]
            assert "bearer" in card["securitySchemes"]
            http.headers["Authorization"] = "Bearer test-token"
            client = await create_client(url, client_config=ClientConfig(httpx_client=http))
            try:
                stream = cast(AsyncGenerator[StreamResponse, None], client.send_message(message()))
                first = await anext(stream)
                task_id = first.task.id
                context_id = first.task.context_id
                assert task_id and context_id
                await stream.aclose()  # Close a real TCP SSE connection while backend is working.
                await asyncio.sleep(0.03)
                assert backend.closed == []
                task = await client.get_task(GetTaskRequest(id=task_id))
                assert task.status.state not in TERMINAL_TASK_STATES
                # Steering is immediately accepted without waiting for the first execution.
                stream2 = cast(
                    AsyncGenerator[StreamResponse, None],
                    client.send_message(message("Change it", context_id=context_id)),
                )
                assert (await anext(stream2)).task.id == task_id
                await stream2.aclose()
                assert len(backend.submissions) == 2
                subscription = client.subscribe(SubscribeToTaskRequest(id=task_id))
                assert (await anext(subscription)).task.id == task_id
                backend.finish(backend.submissions[-1][0])
                events = [event async for event in subscription]
                assert events[-1].status_update.status.state == TaskState.TASK_STATE_COMPLETED
                fetched = await client.get_task(GetTaskRequest(id=task_id, history_length=0))
                assert not fetched.history and fetched.artifacts
                listed = await client.list_tasks(
                    ListTasksRequest(context_id=context_id, history_length=0)
                )
                assert [task.id for task in listed.tasks] == [task_id]
                assert not listed.tasks[0].history
                assert not listed.tasks[0].artifacts
            finally:
                await client.close()


async def test_empty_completion_cannot_reuse_previous_task_results(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        first = await runtime.submit(message())
        session = backend.submissions[-1][0]
        backend.finish(session)
        assert (await terminal(runtime, first.id)).status.state == TaskState.TASK_STATE_COMPLETED
        followup = await runtime.submit(message("Add another page", context_id=first.context_id))
        snapshot = backend.snapshots[session]
        latest = snapshot.requests[-1].model_copy(update={"state": "completed"})
        backend.snapshots[session] = snapshot.model_copy(
            update={
                "requests": (*snapshot.requests[:-1], latest),
                "plan_items": snapshot.plan_items[:-1],
            }
        )
        finished = await terminal(runtime, followup.id)
        assert finished.status.state == TaskState.TASK_STATE_FAILED
        assert all(artifact.artifact_id != "answer" for artifact in finished.artifacts)


@pytest.mark.parametrize("application", ["default", "live-slides"])
async def test_control_only_plan_fails_after_bounded_correction(
    tmp_path: Path, application: str
) -> None:
    model = ScriptedModel([[assistant_message('{"supersede":[]}')] for _ in range(2)])

    def configure(agent: SessionAgent) -> None:
        agent.model = model
        agent.max_planning_retries = 1

    registry = ApplicationRegistry()
    registry.register(
        AgentApplication(
            name=application,
            skill=None if application == "default" else application,
            configure=configure,
        )
    )
    service = SessionService(
        root_config(), skill_root="skills", workspace_parent=tmp_path, application_registry=registry
    )
    runtime = AdapterRuntime(
        service,
        AdapterStore(tmp_path / "state.sqlite3"),
        public_url="http://test",
        application=application,
        poll_interval=0.01,
    )
    await runtime.start()
    try:
        task = await runtime.submit(message("Create three pages"))
        finished = await terminal(runtime, task.id)
        assert finished.status.state == TaskState.TASK_STATE_FAILED
        assert all(artifact.artifact_id != "answer" for artifact in finished.artifacts)
        model.assert_complete()
    finally:
        await runtime.close()


@pytest.mark.parametrize("cancel", [False, True])
async def test_real_interax_steering_replaces_pending_work(tmp_path: Path, cancel: bool) -> None:
    service = SessionService(root_config(), skill_root="skills", workspace_parent=tmp_path / "work")
    descriptor = await service.create_session("live-slides")
    internal = cast(Any, service)._sessions[descriptor.session_id]
    agent = internal.example.initialize()
    model = ScriptedModel(
        [
            [
                assistant_message(
                    json.dumps(
                        {
                            "plan_items": [
                                item("first", kind="interactive").model_dump(mode="json"),
                                item("stale", kind="interactive", depends_on=("first",)).model_dump(
                                    mode="json"
                                ),
                            ]
                        }
                    )
                )
            ],
            [
                assistant_message(
                    json.dumps(
                        {
                            "supersede": ["stale"],
                            "plan_items": [
                                item(
                                    "updated", kind="interactive", depends_on=("first",)
                                ).model_dump(mode="json"),
                            ],
                        }
                    )
                )
            ],
        ]
    )
    agent.model = model
    entered, release = asyncio.Event(), asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        if context.item.id == "first":
            entered.set()
            await release.wait()
        context.workspace.write_file(f"{context.item.id}.py", "result = 1\n")
        return "verified"

    async def delegate(
        goal: str, *, request_id: str | None = None, conversation_language: str | None = None
    ) -> AsyncIterator[Any]:
        async for event in agent.run_streamed(
            request=goal, _request_id=request_id, executor=CallbackExecutor(execute)
        ):
            yield event

    internal.example.delegate = delegate
    runtime = AdapterRuntime(
        service,
        AdapterStore(tmp_path / "state.sqlite3"),
        public_url="http://test",
        poll_interval=0.01,
    )
    await runtime.start()
    await runtime.store.add_context("existing", descriptor.session_id)
    try:
        first = await runtime.submit(message("Initial work", context_id="existing"))
        await asyncio.wait_for(entered.wait(), 5)
        second = await runtime.submit(message("Replace stale work", task_id=first.id))
        assert second.id == first.id
        snapshot = await service.status(descriptor.session_id)
        assert snapshot.stop_requested
        if cancel:
            canceled = await runtime.cancel(first.id)
            assert canceled.status.state == TaskState.TASK_STATE_CANCELED
            release.set()
            await asyncio.sleep(0.05)
            assert not (agent.workspace_root / "stale.py").exists()
            assert not (agent.workspace_root / "updated.py").exists()
            assert (agent.workspace_root / "STATUS.md").exists()
            return
        release.set()
        finished = await terminal(runtime, first.id)
        assert finished.status.state == TaskState.TASK_STATE_COMPLETED
        snapshot = await service.status(descriptor.session_id)
        assert [entry.state for entry in snapshot.request_history] == ["superseded", "completed"]
        assert [plan.status for plan in snapshot.plan_items] == ["done", "superseded", "done"]
        assert not (agent.workspace_root / "stale.py").exists()
        model.assert_complete()
    finally:
        release.set()
        await runtime.close()


@pytest.mark.parametrize(
    "scenario",
    ["continue", "reopen", "planning", "unavailable", "unavailable_reopen", "cancel_read_error"],
)
async def test_real_interax_cancel_keeps_old_work_from_running_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    scenario: Literal[
        "continue", "reopen", "planning", "unavailable", "unavailable_reopen", "cancel_read_error"
    ],
) -> None:
    initial_plan = (
        item("saved", kind="interactive"),
        item("first", kind="interactive", depends_on=("saved",)),
        item("old", kind="interactive", depends_on=("saved",)),
    )
    continued_plan = (item("new", kind="interactive"),)
    model = ScriptedModel(
        [
            [
                assistant_message(
                    json.dumps({"plan_items": [entry.model_dump(mode="json") for entry in plan]})
                )
            ]
            for plan in (initial_plan, continued_plan)
        ]
    )
    entered, release = asyncio.Event(), asyncio.Event()
    validating, allow_admission = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    executed: list[str] = []

    def validate_plan(_items: tuple[object, ...], _document: object) -> None:
        loop.call_soon_threadsafe(validating.set)
        if not allow_admission.wait(10):
            raise TimeoutError("Timed out waiting to admit the old plan")

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        identity = context.item.id
        executed.append(identity)
        if identity == "first":
            entered.set()
            await release.wait()
        context.workspace.write_file(f"{identity}.py", "result = 1\n")
        return "verified"

    async def delegate(
        example: SessionExample,
        goal: str,
        *,
        request_id: str | None = None,
        conversation_language: str | None = None,
    ) -> AsyncIterator[StreamingEvent]:
        agent = example.initialize()
        agent.model = model
        agent.max_concurrency = 1
        if scenario == "planning" and goal == "Initial work":
            agent.plan_validator = validate_plan
        async for event in agent.run_streamed(
            request=goal, _request_id=request_id, executor=CallbackExecutor(execute)
        ):
            yield event

    monkeypatch.setattr(SessionExample, "delegate", delegate)

    def new_runtime() -> AdapterRuntime:
        service = SessionService(
            root_config(), skill_root="skills", workspace_parent=tmp_path / "work"
        )
        return AdapterRuntime(
            service,
            AdapterStore(tmp_path / "state.sqlite3"),
            public_url="http://test",
            application="live-slides",
            poll_interval=0.01,
        )

    runtime = new_runtime()
    await runtime.start()
    try:
        request = message("Initial work")
        started = await runtime.submit(request)
        await asyncio.wait_for((validating if scenario == "planning" else entered).wait(), 5)
        session_id = await runtime.store.session(started.context_id)
        assert session_id is not None
        root, status = await runtime.service.status_source(session_id)
        if scenario == "planning":
            assert not status.plan_items
        else:
            assert {entry.id: entry.status for entry in status.plan_items} == {
                "saved": "done",
                "first": "processing",
                "old": "pending",
            }
            assert (root / "saved.py").read_text() == "result = 1\n"

        if scenario == "cancel_read_error":

            def unavailable_workspace(catalog: SessionCatalog, identity: str) -> Path:
                raise OSError("cancel workspace read failed")

            with monkeypatch.context() as fault:
                fault.setattr(SessionCatalog, "workspace", unavailable_workspace)
                with pytest.raises(OSError, match="cancel workspace read failed"):
                    await runtime.cancel(started.id)
            canceled = await terminal(runtime, started.id)
            assert canceled.status.state == TaskState.TASK_STATE_CANCELED
        elif scenario.startswith("unavailable"):

            def unavailable(catalog: SessionCatalog, identity: str) -> None:
                raise OSError("workspace unavailable")

            async with aclosing(runtime.watch(started.id)) as events:
                assert isinstance(await anext(events), Task)
                with monkeypatch.context() as fault:
                    fault.setattr(SessionCatalog, "load", unavailable)
                    with fail_after(5):
                        terminal_states = [
                            event.status.state
                            async for event in events
                            if isinstance(event, TaskStatusUpdateEvent)
                            and event.status.state in TERMINAL_TASK_STATES
                        ]
                    assert terminal_states == [TaskState.TASK_STATE_FAILED]
                    failed = await runtime.get(started.id)
                    assert failed.status.state == TaskState.TASK_STATE_FAILED
                    assert await runtime.submit(request) == failed
        else:
            canceled = await runtime.cancel(started.id)
            assert canceled.status.state == TaskState.TASK_STATE_CANCELED
        release.set()
        allow_admission.set()
        if scenario in {"reopen", "unavailable_reopen", "cancel_read_error"}:
            await runtime.close()
            runtime = new_runtime()
            await runtime.start()
        if not scenario.startswith("unavailable"):
            assert (await runtime.get(started.id)).status.state == TaskState.TASK_STATE_CANCELED

        continued = await runtime.submit(message("Only do new work", context_id=started.context_id))
        assert continued.id != started.id
        finished = await terminal(runtime, continued.id)
        assert finished.status.state == TaskState.TASK_STATE_COMPLETED
        if scenario == "planning":
            assert executed == ["new"]
            assert sorted(path.name for path in root.glob("*.py")) == ["new.py"]
        else:
            assert executed == ["saved", "first", "new"]
            assert sorted(path.name for path in root.glob("*.py")) == ["new.py", "saved.py"]
            assert (root / "saved.py").read_text() == "result = 1\n"
        model.assert_complete()
    finally:
        allow_admission.set()
        release.set()
        await runtime.close()


async def wait_task(
    runtime: AdapterRuntime, task_id: str, predicate: Callable[[Task], bool]
) -> Task:
    async def wait() -> Task:
        while True:
            task = await runtime.get(task_id)
            if predicate(task):
                return task
            assert task.status.state not in TERMINAL_TASK_STATES, task.status
            await asyncio.sleep(0.01)

    return await asyncio.wait_for(wait(), 5)


def notices(task: Task) -> list[dict[str, Any]]:
    artifact = timeline(task)
    return (
        [json.loads(line) for part in artifact.parts for line in part.text.splitlines()]
        if artifact
        else []
    )


def presentation(task: Task) -> dict[str, Any]:
    artifact = next(a for a in task.artifacts if a.artifact_id == "presentation")
    assert list(artifact.extensions) == [HTML_EXTENSION]
    return MessageToDict(artifact.parts[0].data)


def set_page(
    backend: MemoryBackend,
    session_id: str,
    page_id: int,
    *,
    generated: bool = True,
    hidden: bool = False,
    deleted: bool = False,
    text: str = "内容",
    abstract: str = "完整页面概览",
    request_id: str | None = None,
) -> None:
    snapshot = backend.snapshots[session_id]
    page = PageStatus(
        pageid=page_id,
        title=f"页面 {page_id}",
        abstract=abstract,
        status="deleted" if deleted else "active",
        index=page_id,
        html_path=f"renderboard/pages/{page_id}.html",
        html=f"<html><body>{text}</body></html>",
    )
    component = ItemStatus(
        id=f"element-{page_id}",
        kind="renderboard/item",
        title="当前元素",
        abstract="完整元素摘要",
        pageid=page_id,
        active_revision=1,
        hidden=hidden,
        deleted=deleted,
        revisions=(
            RevisionStatus(
                abstract="内容摘要",
                item_id=f"element-{page_id}",
                revision=1,
                content=text if generated else None,
                request_id=request_id,
            ),
        ),
    )
    backend.snapshots[session_id] = snapshot.model_copy(
        update={
            "renderboard": BoardStatus(
                mode="multi",
                pages=(
                    *(p for p in snapshot.renderboard.pages if p.pageid != page_id),
                    page,
                ),
            ),
            "items": (*(i for i in snapshot.items if i.pageid != page_id), component),
        }
    )


async def test_first_visible_content_once_per_task_and_page_deltas(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message())
        session = backend.submissions[-1][0]
        set_page(backend, session, 0, generated=False)
        shell = await wait_task(
            runtime, task.id, lambda t: any(a.artifact_id == "presentation" for a in t.artifacts)
        )
        assert not any(n["level"] == "respond" for n in notices(shell))
        assert presentation(shell)["pages"] == []
        set_page(backend, session, 0, hidden=True)
        await asyncio.sleep(0.04)
        assert not any(n["level"] == "respond" for n in notices(await runtime.get(task.id)))
        # Two pages become available in a single observation. Only the first responds.
        set_page(backend, session, 0)
        set_page(backend, session, 1)
        ready = await wait_task(
            runtime,
            task.id,
            lambda t: any("第2页「页面 1」已有可见内容" in n["text"] for n in notices(t)),
        )
        assert len([n for n in notices(ready) if n["level"] == "respond"]) == 1
        data = presentation(ready)
        assert [p["id"] for p in data["pages"]] == ["0", "1"]
        assert set(data) == {"htmlId", "htmlVersion", "pages"}
        for page in data["pages"]:
            assert "actions" not in page and "abstract" not in page and "items" not in page
        page_notices = [n for n in notices(ready) if "已有可见内容" in n["text"]]
        assert [n["level"] for n in page_notices] == ["respond", "info"]
        assert all(
            "完整页面概览" in n["text"] and "完整元素摘要" in n["text"] for n in page_notices
        )
        assert all(n["artifacts"] == [{"artifactId": "presentation"}] for n in page_notices)
        before = len(notices(ready))
        await asyncio.sleep(0.04)
        assert len(notices(await runtime.get(task.id))) == before
        # Steering does not reset the one-per-Task automatic response.
        await runtime.submit(message("继续修改", task_id=task.id))
        set_page(backend, session, 1, text="修订后的内容", abstract="修订后的完整概览")
        updated = await wait_task(
            runtime, task.id, lambda t: any("修订后的完整概览" in n["text"] for n in notices(t))
        )
        assert len([n for n in notices(updated) if n["level"] == "respond"]) == 1
        assert presentation(updated)["htmlVersion"] > data["htmlVersion"]
        assert "完整元素摘要" not in notices(updated)[-1]["text"]
        # Each page removal publishes the complete remaining collection; empty clears it.
        set_page(backend, session, 0, deleted=True)
        remaining = await wait_task(
            runtime,
            task.id,
            lambda t: any("第1页「页面 0」已移除" in n["text"] for n in notices(t)),
        )
        assert [p["id"] for p in presentation(remaining)["pages"]] == ["1"]
        set_page(backend, session, 1, deleted=True)
        cleared = await wait_task(
            runtime,
            task.id,
            lambda t: any("第2页「页面 1」已移除" in n["text"] for n in notices(t)),
        )
        assert presentation(cleared)["pages"] == []
        assert presentation(cleared)["htmlVersion"] > presentation(remaining)["htmlVersion"]
        assert [n["seq"] for n in notices(cleared)] == list(range(1, len(notices(cleared)) + 1))


async def test_new_task_baseline_summary_only_change_and_version_restart(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message())
        session = backend.submissions[-1][0]
        backend.finish(session)
        first = await terminal(runtime, task.id)
        original = presentation(first)
        second = await runtime.submit(message("修改旧页面", context_id=task.context_id))
        await wait_task(
            runtime, second.id, lambda t: any("新增计划" in n["text"] for n in notices(t))
        )
        snapshot = backend.snapshots[session]
        backend.snapshots[session] = snapshot.model_copy(
            update={
                "renderboard": snapshot.renderboard.model_copy(
                    update={
                        "pages": (
                            snapshot.renderboard.pages[0].model_copy(
                                update={"abstract": "仅摘要变化"}
                            ),
                        )
                    }
                )
            }
        )
        summary = await wait_task(
            runtime, second.id, lambda t: any("仅摘要变化" in n["text"] for n in notices(t))
        )
        assert not any(n["level"] == "respond" for n in notices(summary))
        assert presentation(summary) == original
        backend.finish(session, html="<h1>修改后的结果</h1>")
        changed = await terminal(runtime, second.id)
        assert len([n for n in notices(changed) if n["level"] == "respond"]) == 1
        newer = presentation(changed)
        assert newer["htmlId"] == original["htmlId"]
        assert newer["htmlVersion"] > original["htmlVersion"]
    # Same backend state and SQLite survive a runtime restart.
    restarted = AdapterRuntime(
        cast(SessionService, backend),
        AdapterStore(tmp_path / "state.sqlite3"),
        public_url="http://test",
        poll_interval=0.01,
    )
    await restarted.start()
    try:
        restored = await restarted.get(second.id)
        assert presentation(restored) == newer and notices(restored) == notices(changed)
        third = await restarted.submit(message("再次修改", context_id=task.context_id))
        backend.finish(session, html="<h1>重启后的新结果</h1>")
        final = await terminal(restarted, third.id)
        assert presentation(final)["htmlId"] == newer["htmlId"]
        assert presentation(final)["htmlVersion"] > newer["htmlVersion"]
    finally:
        await restarted.close()


async def test_plan_notifications_only_describe_intention_changes(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message())
        session = backend.submissions[-1][0]
        initial = await wait_task(
            runtime, task.id, lambda t: any("新增计划" in n["text"] for n in notices(t))
        )
        assert notices(initial)[-1]["text"] == "新增计划：制作页面"
        snapshot = backend.snapshots[session]
        plan = snapshot.plan_items[0]
        # Progress and completion abstracts do not change the public plan intention.
        backend.snapshots[session] = snapshot.model_copy(
            update={
                "plan_items": (plan.model_copy(update={"status": "done", "abstract": "结果说明"}),)
            }
        )
        await asyncio.sleep(0.06)
        assert notices(await runtime.get(task.id)) == notices(initial)
        changed = plan.model_copy(update={"title": "制作太阳系课件"})
        backend.snapshots[session] = snapshot.model_copy(update={"plan_items": (changed,)})
        edited = await wait_task(
            runtime, task.id, lambda t: len(notices(t)) > len(notices(initial))
        )
        assert notices(edited)[-1]["text"] == "计划「制作页面」调整为：制作太阳系课件"
        backend.snapshots[session] = snapshot.model_copy(
            update={"plan_items": (changed.model_copy(update={"status": "superseded"}),)}
        )
        removed = await wait_task(
            runtime, task.id, lambda t: len(notices(t)) > len(notices(edited))
        )
        assert notices(removed)[-1]["text"] == "已撤回计划：制作太阳系课件"
        assert "private-plan-id" not in json.dumps(notices(removed))


async def test_html_updates_are_independent_of_element_notifications(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message())
        session = backend.submissions[-1][0]
        set_page(backend, session, 0)
        snapshot = backend.snapshots[session]
        element = snapshot.items[0].model_copy(
            update={
                "id": "renderboard:0:solar-title",
                "title": "solar-title",
                "abstract": "太阳系主标题",
            }
        )
        backend.snapshots[session] = snapshot.model_copy(update={"items": (element,)})
        first = await wait_task(
            runtime, task.id, lambda t: any(n["level"] == "respond" for n in notices(t))
        )
        assert "第1页的 solar-title 已生成：太阳系主标题" in notices(first)[-1]["text"]
        assert "renderboard:" not in json.dumps(notices(first))
        snapshot = backend.snapshots[session]
        backend.snapshots[session] = snapshot.model_copy(
            update={
                "renderboard": snapshot.renderboard.model_copy(
                    update={
                        "pages": (
                            snapshot.renderboard.pages[0].model_copy(
                                update={"html": "<html>新样式</html>"}
                            ),
                        )
                    }
                )
            }
        )
        # The pages are published first and the notice about them right after: wait for both.
        html_update = await wait_task(
            runtime,
            task.id,
            lambda t: (
                presentation(t)["htmlVersion"] > presentation(first)["htmlVersion"]
                and len(notices(t)) > len(notices(first))
            ),
        )
        assert notices(html_update)[:-1] == notices(first)
        assert notices(html_update)[-1]["level"] == "info"
        assert notices(html_update)[-1]["text"] == "第1页「页面 0」的展示内容已更新。"
        snapshot = backend.snapshots[session]
        added = element.model_copy(
            update={
                "id": "renderboard:0:solar-subtitle",
                "title": "solar-subtitle",
                "abstract": "太阳系组成",
            }
        )
        backend.snapshots[session] = snapshot.model_copy(update={"items": (element, added)})
        addition = await wait_task(
            runtime, task.id, lambda t: len(notices(t)) > len(notices(html_update))
        )
        assert notices(addition)[-1]["text"] == "第1页的 solar-subtitle 已生成：太阳系组成"
        revised = added.model_copy(update={"abstract": "八大行星与小行星带"})
        backend.snapshots[session] = snapshot.model_copy(update={"items": (element, revised)})
        revision = await wait_task(
            runtime, task.id, lambda t: len(notices(t)) > len(notices(addition))
        )
        assert notices(revision)[-1]["text"] == "第1页的 solar-subtitle 已更新：八大行星与小行星带"
        backend.snapshots[session] = snapshot.model_copy(update={"items": (element,)})
        removal = await wait_task(
            runtime, task.id, lambda t: len(notices(t)) > len(notices(revision))
        )
        assert notices(removal)[-1]["text"] == "第1页的 solar-subtitle 已移除。"
        # Order and title changes describe both the old and the new page address.
        page = snapshot.renderboard.pages[0].model_copy(update={"index": 1, "title": "太阳系"})
        backend.snapshots[session] = snapshot.model_copy(
            update={
                "renderboard": snapshot.renderboard.model_copy(update={"pages": (page,)}),
                "items": (element,),
            }
        )
        reordered = await wait_task(
            runtime, task.id, lambda t: len(notices(t)) > len(notices(removal))
        )
        assert notices(reordered)[-1]["text"] == "第1页「页面 0」现为第2页「太阳系」。"


async def test_new_task_html_only_change_still_responds(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message())
        session = backend.submissions[-1][0]
        backend.finish(session)
        original = await terminal(runtime, task.id)
        second = await runtime.submit(message("修改样式", context_id=task.context_id))
        backend.finish(session, html="<h1 style='color:blue'>Result</h1>")
        finished = await terminal(runtime, second.id)
        responses = [n for n in notices(finished) if n["level"] == "respond"]
        assert len(responses) == 1
        assert "第1页「结果」的展示内容已更新" in responses[0]["text"]
        assert presentation(finished)["htmlVersion"] > presentation(original)["htmlVersion"]


async def test_independent_html_files_share_first_result_budget(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        task = await runtime.submit(message())
        session = backend.submissions[-1][0]
        snapshot = backend.snapshots[session]
        file = ItemStatus(
            id="file:report.html",
            kind="file",
            title="报告",
            abstract="报告概览",
            active_revision=1,
            revisions=(
                RevisionStatus(
                    abstract="内容摘要",
                    item_id="file:report.html",
                    revision=1,
                    content="<html>报告</html>",
                ),
            ),
        )
        backend.snapshots[session] = snapshot.model_copy(update={"items": (file,)})
        ready = await wait_task(
            runtime, task.id, lambda t: any(n["level"] == "respond" for n in notices(t))
        )
        artifact = next(a for a in ready.artifacts if a.artifact_id == "content:file:report.html")
        assert HTML_EXTENSION in artifact.extensions
        assert MessageToDict(artifact.parts[0].data)["pages"][0]["id"] == "file:report.html"
        set_page(backend, session, 0)
        ready = await wait_task(
            runtime, task.id, lambda t: any("完整页面概览" in n["text"] for n in notices(t))
        )
        assert len([n for n in notices(ready) if n["level"] == "respond"]) == 1
        snapshot = backend.snapshots[session]
        backend.snapshots[session] = snapshot.model_copy(
            update={"items": tuple(i for i in snapshot.items if i.id != file.id)}
        )
        removed = await wait_task(
            runtime, task.id, lambda t: any("页面「报告」已移除" in n["text"] for n in notices(t))
        )
        data = MessageToDict(
            next(a for a in removed.artifacts if a.artifact_id == artifact.artifact_id)
            .parts[0]
            .data
        )
        assert data["pages"] == []


async def test_visual_completion_is_concise_across_tasks(tmp_path: Path) -> None:
    async with runtime_fixture(tmp_path) as (runtime, backend):
        first = await runtime.submit(message())
        session = backend.submissions[-1][0]
        for index in range(2):
            task = (
                first
                if index == 0
                else await runtime.submit(message("修改页面", context_id=first.context_id))
            )
            backend.finish(session, html=f"<h1>Version {index}</h1>")
            snapshot = backend.snapshots[session]
            notes = ItemStatus(
                id="file:research-notes.md",
                kind="file",
                title="工作笔记",
                abstract="内部资料",
                active_revision=1,
                revisions=(
                    RevisionStatus(
                        item_id="file:research-notes.md",
                        revision=1,
                        abstract="内部资料",
                        content="INTERNAL_RESEARCH" * 5000,
                    ),
                ),
            )
            backend.snapshots[session] = snapshot.model_copy(
                update={
                    "items": (*snapshot.items, notes),
                    "requests": (
                        *snapshot.requests[:-1],
                        snapshot.requests[-1].model_copy(
                            update={
                                "answer": None,
                                "abstract": "For the next step building the page",
                            }
                        ),
                    ),
                }
            )
            finished = await terminal(runtime, task.id)
            encoded = json.dumps(MessageToDict(finished))
            assert "INTERNAL_RESEARCH" not in encoded
            assert "research-notes.md" not in encoded
            assert "next step" not in encoded
            answer = next(a for a in finished.artifacts if a.artifact_id == "answer")
            assert answer.parts[0].text == "本次任务已完成，已交付 1 个页面的生成或更新成果。"


def test_shell_deleted_and_hidden_content_do_not_establish_readiness() -> None:
    backend = MemoryBackend()
    backend.snapshots["s"] = StatusSnapshot(
        session=SessionStatus(session_id="s"), renderboard=BoardStatus(mode="multi")
    )
    set_page(backend, "s", 0, generated=False)
    set_page(backend, "s", 1, hidden=True)
    set_page(backend, "s", 2, deleted=True)
    snapshot = backend.snapshots["s"]
    result = content_projection(snapshot, "http://test/files")
    assert MessageToDict(result.artifacts["presentation"].parts[0].data)["pages"] == []
    assert all(p.ready_content is None for p in result.pages.values())


@pytest.mark.parametrize(
    "extension,required", [(EXTENSION, MEDIA_TYPE), (HTML_EXTENSION, "application/json")]
)
async def test_extension_output_modes(tmp_path: Path, extension: str, required: str) -> None:
    async with runtime_fixture(tmp_path) as (runtime, _):
        handler = InteraxRequestHandler(runtime)
        params = message()
        params.configuration.return_immediately = True
        params.configuration.accepted_output_modes.append("text/plain")
        context = ServerCallContext(requested_extensions={extension})
        with pytest.raises(ContentTypeNotSupportedError):
            await handler.on_message_send(params, context)
        params.configuration.accepted_output_modes.append(required)
        assert isinstance(await handler.on_message_send(params, context), Task)
        # The overall profile does not implicitly activate either concrete extension.
        profile_params = message()
        profile_params.configuration.return_immediately = True
        profile_params.configuration.accepted_output_modes.append("text/plain")
        assert isinstance(
            await handler.on_message_send(
                profile_params, ServerCallContext(requested_extensions={PROFILE_EXTENSION})
            ),
            Task,
        )


async def test_official_client_asgi_extensions_snapshots_and_sse(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = MemoryBackend()
    app = create_app(
        cast(SessionService, backend),
        database=tmp_path / "asgi.sqlite3",
        public_url="http://test",
        token="test-token",
        poll_interval=0.01,
    )
    requested = {PROFILE_EXTENSION, HTML_EXTENSION, EXTENSION, MESSAGE_IDEMPOTENCY_EXTENSION}
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer test-token", "A2A-Extensions": ",".join(requested)},
        ) as http:
            response = await http.get("/.well-known/agent-card.json")
            offered = {e["uri"] for e in response.json()["capabilities"]["extensions"]}
            assert offered == requested
            assert set(response.headers["a2a-extensions"].split(",")) == requested
            profile = await http.get(
                "/health", headers={"A2A-Extensions": PROFILE_EXTENSION + ",urn:unknown:v1"}
            )
            assert profile.headers["a2a-extensions"] == PROFILE_EXTENSION
            assert (
                "a2a-extensions"
                not in (await http.get("/health", headers={"A2A-Extensions": ""})).headers
            )
            client = await create_client(
                "http://test",
                client_config=ClientConfig(httpx_client=http, streaming=False, polling=True),
            )
            try:
                accepted = [event async for event in client.send_message(message())]
                task = accepted[0].task
                backend.finish(backend.submissions[-1][0])
                await terminal(app.state.a2a_runtime, task.id)
                fetched = await client.get_task(GetTaskRequest(id=task.id))
                assert len(presentation(fetched)["pages"]) == 1
                assert len([n for n in notices(fetched) if n["level"] == "respond"]) == 1
                assert notices(await client.get_task(GetTaskRequest(id=task.id))) == notices(
                    fetched
                )
            finally:
                await client.close()
        # Exercise SSE encoding through the real SDK routes without requiring a TCP listener.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
            headers={"Authorization": "Bearer test-token", "A2A-Extensions": ",".join(requested)},
        ) as http:
            client = await create_client(
                "http://test", client_config=ClientConfig(httpx_client=http)
            )

            runtime: AdapterRuntime = app.state.a2a_runtime
            watch = runtime.watch

            async def finish_after_snapshot(
                task_id: str,
                *,
                require_active: bool = False,
            ) -> AsyncGenerator[Event, None]:
                async with aclosing(watch(task_id, require_active=require_active)) as events:
                    yield await anext(events)
                    # Finishing before the stream subscribes can return only a terminal snapshot.
                    backend.finish(backend.submissions[-1][0])
                    async for event in events:
                        yield event

            monkeypatch.setattr(runtime, "watch", finish_after_snapshot)
            try:

                async def collect() -> list[StreamResponse]:
                    return [event async for event in client.send_message(message("下一份课件"))]

                events = await asyncio.wait_for(collect(), 5)
                assert events[-1].status_update.status.state == TaskState.TASK_STATE_COMPLETED
                published: set[str] = set()
                responses = 0
                for event in events:
                    if event.HasField("task"):
                        published.update(a.artifact_id for a in event.task.artifacts)
                    if event.HasField("artifact_update"):
                        update = event.artifact_update
                        if update.artifact.artifact_id != "notifications":
                            published.add(update.artifact.artifact_id)
                            assert not update.append
                        elif not update.last_chunk:
                            for part in update.artifact.parts:
                                for line in part.text.splitlines():
                                    note = json.loads(line)
                                    assert {
                                        r["artifactId"] for r in note.get("artifacts", [])
                                    } <= published
                                    responses += note["level"] == "respond"
                assert responses == 1
            finally:
                await client.close()


async def test_lifespan_runs_all_shutdown_hooks_when_runtime_close_or_hook_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    async def failing_hook() -> None:
        events.append("hook1")
        raise RuntimeError("hook1 boom")

    async def second_hook() -> None:
        events.append("hook2")

    app = create_app(
        cast(SessionService, MemoryBackend()),
        database=tmp_path / "state.sqlite3",
        public_url="http://test",
        poll_interval=0.01,
        on_shutdown=(failing_hook, second_hook),
    )
    runtime = cast(AdapterRuntime, app.state.a2a_runtime)
    real_close = runtime.close

    async def failing_close() -> None:
        events.append("runtime.close")
        await real_close()
        raise RuntimeError("runtime close boom")

    monkeypatch.setattr(runtime, "close", failing_close)
    with pytest.raises(RuntimeError, match="runtime close boom"):
        async with app.router.lifespan_context(app):
            pass

    assert events == ["runtime.close", "hook1", "hook2"]


@pytest.mark.parametrize("error_type", [asyncio.CancelledError, RuntimeError])
async def test_lifespan_propagates_first_hook_failure_after_remaining_hooks(
    tmp_path: Path, error_type: type[BaseException]
) -> None:
    events: list[str] = []
    failure = error_type("first hook failed")

    async def failing_hook() -> None:
        events.append("first")
        raise failure

    async def second_hook() -> None:
        events.append("second")

    app = create_app(
        cast(SessionService, MemoryBackend()),
        database=tmp_path / "state.sqlite3",
        public_url="http://test",
        on_shutdown=(failing_hook, second_hook),
    )
    with pytest.raises(error_type) as caught:
        async with app.router.lifespan_context(app):
            pass

    assert caught.value is failure
    assert events == ["first", "second"]
