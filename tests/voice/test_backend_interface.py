"""Core and extension contracts without importing Pipecat or starting a browser."""

import asyncio
import copy
import json
import subprocess
import sys
from typing import Any
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("a2a")
pytest.importorskip("loguru")

import httpx
from a2a.types import a2a_pb2 as pb

from interax_voice.backend.client import A2AConnection
from interax_voice.backend.config import A2AConfig
from interax_voice.backend.interface import (
    ArtifactUpdated,
    BackendEvent,
    BackendInterface,
    OperationResolved,
    TaskUpdated,
)
from interax_voice.backend.timeline import TIMELINE, NotificationTimeline


def task(state="working", *, records=()):
    artifacts = [{"artifactId": "answer", "parts": [{"text": "ready"}]}]
    if records:
        artifacts.append(
            {
                "artifactId": "timeline",
                "extensions": [TIMELINE],
                "parts": [
                    {
                        "mediaType": "application/x-ndjson",
                        "text": "".join(json.dumps(n) + "\n" for n in records),
                    }
                ],
            }
        )
    return {
        "id": "t",
        "contextId": "c",
        "status": {"state": "TASK_STATE_" + state.upper()},
        "artifacts": artifacts,
    }


def record(seq):
    return {
        "seq": seq,
        "level": "respond",
        "text": f"Result {seq}",
        "artifacts": [{"artifactId": "answer"}],
    }


def test_core_and_extensions_import_without_voice_runtime():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['pipecat'] = None
from interax_voice.backend import BackendInterface
from interax_voice.backend.config import A2AConfig
from interax_voice.backend.timeline import NotificationTimeline
from interax_voice.backend.renderable_html import RenderableHtml
from interax_voice.backend.ui import RtviBackendBridge
backend = BackendInterface(config=A2AConfig())
NotificationTimeline(backend)
RenderableHtml(backend)
assert not any(name.startswith('pipecat.') for name in sys.modules)
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


async def test_snapshot_live_handoff_and_event_copies_are_consistent():
    async with BackendInterface(config=A2AConfig()) as backend:
        first = task()
        await backend._update_task("a", first)
        seen = []

        async def consume(event):
            seen.append(event)

        subscription = backend.subscribe(consume)
        await backend._update_task("a", task("input_required"))
        await backend._update_task("a", task("working"))
        await backend._update_task("a", task("working"))
        await subscription.flush()
        updates = [e for e in seen if isinstance(e, TaskUpdated)]
        assert [e.task["status"]["state"] for e in updates] == [
            "TASK_STATE_WORKING",
            "TASK_STATE_INPUT_REQUIRED",
            "TASK_STATE_WORKING",
        ]
        assert [e.revision for e in updates] == [1, 2, 3]
        assert len([e for e in seen if isinstance(e, ArtifactUpdated)]) == 1
        updates[0].task["artifacts"].clear()
        snapshot = backend.snapshot("a", "t")
        assert snapshot and snapshot["artifacts"] == first["artifacts"]
        snapshot["artifacts"].clear()
        current = backend.snapshot("a", "t")
        assert current and current["artifacts"]


async def test_slow_and_failed_subscribers_do_not_delay_other_consumers():
    async with BackendInterface(config=A2AConfig()) as backend:
        release = asyncio.Event()
        failures = 0
        retried, fast = [], []

        async def slow(event):
            await release.wait()

        async def flaky(event):
            nonlocal failures
            if failures == 0:
                failures += 1
                raise RuntimeError("delivery failed")
            retried.append(event)

        async def ready(event):
            fast.append(event)

        slow_subscription = backend.subscribe(slow)
        flaky_subscription = backend.subscribe(flaky)
        fast_subscription = backend.subscribe(ready)
        await backend._update_task("a", task())
        await backend._update_task("a", task("completed"))
        async with asyncio.timeout(2):
            await fast_subscription.flush()
        assert not release.is_set()
        assert len(fast) == 3
        release.set()
        async with asyncio.timeout(2):
            await slow_subscription.flush()
            await flaky_subscription.flush()
        assert retried == fast


@pytest.mark.parametrize("contexts", [None, []])
async def test_cancelled_method_waiter_keeps_result_and_publishes_it_once(contexts):
    async with BackendInterface(config=A2AConfig(), contexts=contexts) as backend:
        started, release = asyncio.Event(), asyncio.Event()
        result = {"kind": "task", "task": task()}

        async def command(*args, **kwargs):
            started.set()
            await release.wait()
            return result

        connection = AsyncMock()
        connection.command.side_effect = command
        backend._registry.connection = AsyncMock(return_value=connection)
        events = AsyncMock()
        subscription = backend.subscribe(events)
        waiter = asyncio.create_task(backend.send_message("a", "work", operation_id="request"))
        await started.wait()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        operations = list(backend._operations)
        release.set()
        await asyncio.gather(*operations)
        await subscription.flush()
        resolved = [
            c.args[0] for c in events.call_args_list if isinstance(c.args[0], OperationResolved)
        ]
        assert len(resolved) == 1
        assert resolved[0].operation_id == "request"
        assert resolved[0].result == result
        assert backend.snapshot("a", "t") == result["task"]
        connection.command.assert_awaited_once()


async def test_timeline_is_optional_and_has_independent_queries_and_consumers():
    async with BackendInterface(config=A2AConfig()) as backend:
        assert TIMELINE not in backend._registry.extensions
        await backend._update_task("a", task(records=[record(1)]))
        timeline = NotificationTimeline(backend)
        try:
            await timeline.start()
            await timeline.flush()
            first, second = AsyncMock(), AsyncMock()
            one, two = timeline.subscribe(first), timeline.subscribe(second)
            await backend._update_task("a", task("completed", records=[record(1), record(2)]))
            await timeline.flush()
            await one.flush()
            await two.flush()
            assert first.call_args_list == second.call_args_list
            assert timeline.read("a", "t", after_seq=1) == [record(2)]
            assert timeline.read("b", "t") == []
            detached = timeline.read("a", "t")
            detached[0]["text"] = "mutated"
            assert timeline.read("a", "t")[0] == record(1)
        finally:
            await timeline.close()
        # Closing an extension leaves the shared core usable.
        await backend._update_task("a", task("completed", records=[record(1), record(2)]))
        assert backend.snapshot("a", "t") is not None


async def test_bad_timeline_does_not_hide_task_completion_and_valid_update_recovers():
    async with BackendInterface(config=A2AConfig()) as backend:
        timeline = NotificationTimeline(backend)
        events = AsyncMock()
        subscription = timeline.subscribe(events)
        try:
            await timeline.start()
            await backend._update_task("a", task(records=[record(1)]))
            await timeline.flush()
            changed = copy.deepcopy(record(1))
            changed["text"] = "illegal mutation"
            await backend._update_task("a", task("completed", records=[changed]))
            await timeline.flush()
            await subscription.flush()
            event = events.call_args.args[0]
            assert event.error == "ValueError"
            assert event.update.task["status"]["state"] == "TASK_STATE_COMPLETED"
            assert event.records == [record(1)]
            await backend._update_task("a", task("completed", records=[record(1), record(2)]))
            await timeline.flush()
            await subscription.flush()
            assert events.call_args.args[0].error is None
            assert timeline.read("a", "t", after_seq=1) == [record(2)]
        finally:
            await timeline.close()


async def test_arbitrary_extension_method_needs_no_core_registration():
    class TaskNotes:
        def __init__(self, backend):
            self.backend = backend

        def text(self, agent, task_id):
            snapshot = self.backend.snapshot(agent, task_id)
            return snapshot["artifacts"][0]["parts"][0]["text"]

    async with BackendInterface(config=A2AConfig()) as backend:
        notes = TaskNotes(backend)
        await backend._update_task("a", task())
        assert notes.text("a", "t") == "ready"


async def test_subscriber_can_unsubscribe_itself_without_stopping_other_consumers():
    async with BackendInterface(config=A2AConfig()) as backend:
        once, always = [], []

        async def consume_once(event: BackendEvent) -> None:
            once.append(event)
            await subscription.close()

        async def consume_always(event):
            always.append(event)

        subscription = backend.subscribe(consume_once)
        other = backend.subscribe(consume_always)
        await backend._update_task("a", task())
        await subscription.flush()
        await backend._update_task("a", task("completed"))
        await other.flush()
        assert len(once) == 1
        assert len(always) == 3


async def test_context_scope_filters_live_updates_replay_and_snapshots_by_agent():
    contexts = [("a", "c"), ("a", "second")]
    async with BackendInterface(config=A2AConfig(), contexts=contexts) as backend:
        contexts.append(("b", "c"))
        live = AsyncMock()
        subscription = backend.subscribe(live)
        await backend._update_task("a", task())
        await backend._update_task("b", task())
        await backend._update_task("a", {**task(), "id": "other", "contextId": "outside"})
        await backend._update_task("a", {**task(), "id": "two", "contextId": "second"})
        await backend._connection_event({"agent": "a", "taskId": "t", "status": "connected"})
        await backend._connection_event({"agent": "b", "taskId": "t", "status": "connected"})
        await subscription.flush()
        assert len(live.call_args_list) == 5  # Two Tasks, two Artifacts, one connection.
        assert backend.snapshot("a", "t") is not None
        assert backend.snapshot("a", "two") is not None
        assert backend.snapshot("b", "t") is None
        assert backend.snapshot("a", "other") is None
        replay = AsyncMock()
        replay_subscription = backend.subscribe(replay)
        await replay_subscription.flush()
        assert replay.call_args_list == live.call_args_list
        removed = {**task(), "artifacts": []}
        await backend._update_task("a", removed)
        await subscription.flush()
        assert isinstance(live.call_args.args[0], ArtifactUpdated)
        assert live.call_args.args[0].artifact is None
        assert backend.contexts == frozenset({("a", "c"), ("a", "second")})


@pytest.mark.parametrize("kind", ["task", "message"])
async def test_new_context_joins_scope_but_explicit_ids_and_queries_do_not(kind):
    async with BackendInterface(config=A2AConfig(), contexts=[]) as backend:
        result = {"kind": kind, kind: task() if kind == "task" else {"contextId": "c"}}
        connection = AsyncMock()
        connection.command.return_value = result
        backend._registry.connection = AsyncMock(return_value=connection)
        events = AsyncMock()
        subscription = backend.subscribe(events)
        await backend.send_message("a", "continue", context_id="c")
        await backend.send_message("a", "continue", task_id="t")
        await subscription.flush()
        assert backend.contexts == frozenset()
        events.assert_not_called()
        assert await backend.send_message("a", "new work") == result
        await subscription.flush()
        assert backend.contexts == frozenset({("a", "c")})
        assert isinstance(events.call_args.args[0], OperationResolved)
        events.reset_mock()
        connection.command.return_value = {
            "kind": "task",
            "task": {**task(), "id": "foreign", "contextId": "foreign"},
        }
        reply = await backend.get_task("a", "foreign")
        await subscription.flush()
        assert reply["task"]["id"] == "foreign"  # Explicit operation result remains available.
        assert backend.snapshot("a", "foreign") is None
        assert not backend.tracks_context("a", "foreign")
        events.assert_not_called()
        backend.track_context("a", "foreign")
        await backend.observe("a", "foreign")
        await subscription.flush()
        assert backend.snapshot("a", "foreign") is not None
        assert isinstance(events.call_args.args[0], OperationResolved)


async def test_scoped_operation_errors_do_not_cross_contexts():
    async with BackendInterface(config=A2AConfig(), contexts=[("a", "c")]) as backend:
        await backend._update_task("a", task())
        events = AsyncMock()
        subscription = backend.subscribe(events, replay=False)
        connection = AsyncMock()
        connection.command.side_effect = RuntimeError("offline")
        backend._registry.connection = AsyncMock(return_value=connection)
        for agent, context_id in [("a", "outside"), ("b", "c")]:
            with pytest.raises(RuntimeError):
                await backend.send_message(agent, "update", context_id=context_id)
        with pytest.raises(RuntimeError):
            await backend.get_task("a", "unknown")
        await subscription.flush()
        events.assert_not_called()
        with pytest.raises(RuntimeError):
            await backend.get_task("a", "t")
        with pytest.raises(RuntimeError):
            await backend.send_message("a", "new work")
        await subscription.flush()
        assert len(events.call_args_list) == 2
        assert all(call.args[0].error_type == "RuntimeError" for call in events.call_args_list)


@pytest.mark.parametrize("context", [("", "c"), ("a", " "), ("a", None)])
def test_context_scope_rejects_invalid_identifiers(context):
    with pytest.raises((TypeError, ValueError)):
        BackendInterface(config=A2AConfig(), contexts=[context])


async def test_task_identity_cannot_move_between_contexts():
    async with BackendInterface(config=A2AConfig()) as backend:
        original = task()
        await backend._update_task("a", original)
        with pytest.raises(ValueError, match="context changed"):
            await backend._update_task("a", {**original, "contextId": "other"})
        assert backend.snapshot("a", original["id"]) == original
        await backend._update_task("b", {**original, "contextId": "other"})
        other = backend.snapshot("b", original["id"])
        assert other is not None
        assert other["contextId"] == "other"


async def test_contextless_message_does_not_enroll_a_context():
    async with BackendInterface(config=A2AConfig(), contexts=[]) as backend:
        result = {"kind": "message", "message": {"parts": [{"text": "immediate reply"}]}}
        connection = AsyncMock()
        connection.command.return_value = result
        backend._registry.connection = AsyncMock(return_value=connection)
        assert await backend.send_message("a", "question") == result
        assert backend.contexts == frozenset()


@pytest.mark.parametrize("method", ["get_task", "cancel_task", "observe"])
async def test_task_operations_check_optional_context_without_enrollment(method):
    async with BackendInterface(config=A2AConfig(), contexts=[]) as backend:
        connection = AsyncMock()
        connection.command.return_value = {"kind": "task", "task": task()}
        backend._registry.connection = AsyncMock(return_value=connection)
        operation = getattr(backend, method)
        result = await operation("a", "t", context_id="c")
        assert result["task"]["contextId"] == "c"
        assert backend.contexts == frozenset()
        assert backend.snapshot("a", "t") is None
        with pytest.raises(ValueError, match="context does not match"):
            await operation("a", "t", context_id="wrong")
        assert backend.snapshot("a", "t") is None


async def test_cached_reference_rejects_mismatch_before_remote_operation():
    async with BackendInterface(config=A2AConfig()) as backend:
        await backend._update_task("a", task())
        backend._registry.connection = AsyncMock()
        assert backend.snapshot("a", "t", context_id="c") == task()
        with pytest.raises(ValueError, match="context does not match"):
            backend.snapshot("a", "t", context_id="wrong")
        with pytest.raises(ValueError, match="context does not match"):
            await backend.cancel_task("a", "t", context_id="wrong")
        backend._registry.connection.assert_not_awaited()
        assert backend.snapshot("a", "missing", context_id="c") is None


async def test_unobserve_checks_context_without_stopping_another_task():
    async with BackendInterface(config=A2AConfig()) as backend:
        connection = AsyncMock()
        connection.lock = asyncio.Lock()
        connection.snapshots = {"t": task()}
        connection.unobserved = set()
        worker = asyncio.create_task(asyncio.Event().wait())
        connection.workers = {"t": worker}
        backend._registry.connection = AsyncMock(return_value=connection)
        try:
            with pytest.raises(ValueError, match="context does not match"):
                await backend.unobserve("a", "t", context_id="wrong")
            assert not worker.cancelled()
            assert not connection.unobserved
            with pytest.raises(ValueError, match="Cannot verify context"):
                await backend.unobserve("a", "unknown", context_id="c")
            await backend.unobserve("a", "t", context_id="c")
            assert worker.cancelled()
            assert connection.unobserved == {"t"}
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)


@pytest.mark.parametrize("context_id", [None, 7, "   "])
async def test_invalid_optional_context_rejected_before_network(context_id):
    async with BackendInterface(config=A2AConfig()) as backend:
        backend._registry.connection = AsyncMock()
        with pytest.raises((ValueError, TypeError)):
            await backend.get_task("a", "t", context_id=context_id)
        backend._registry.connection.assert_not_awaited()


async def test_raw_message_ids_participate_in_scope_and_reference_checks():
    backend = BackendInterface(config=A2AConfig(), contexts=[])
    connection = AsyncMock()
    connection.command.return_value = {"kind": "task", "task": task()}
    backend._registry.connection = AsyncMock(return_value=connection)
    message = {
        "contextId": "c",
        "parts": [{"data": {"question": 1}, "mediaType": "application/json"}],
    }
    try:
        await backend.send_message("a", message)
        assert connection.command.call_args.kwargs["context_id"] == "c"
        assert backend.contexts == frozenset()
        assert backend.snapshot("a", "t") is None
        with pytest.raises(ValueError, match="Conflicting"):
            await backend.send_message("a", message, context_id="other")
    finally:
        await backend.close()


@pytest.mark.parametrize(
    ("message", "skill", "expected_metadata"),
    [
        ("Make a page", "chosen", {"skill": "chosen", "preparation": True, "trace": {"new": 1}}),
        (
            {
                "parts": [{"text": "Make a page"}],
                "metadata": {
                    "skill": "embedded",
                    "keep": "yes",
                    "trace": {"old": 2},
                    "conversation_language": "zh",
                },
            },
            "",
            {"skill": "embedded", "keep": "yes", "preparation": True, "trace": {"new": 1}},
        ),
    ],
)
async def test_send_message_merges_metadata_without_losing_skill(
    message: str | dict[str, Any], skill: str, expected_metadata: dict[str, Any]
) -> None:
    sent = []

    async def send(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content)
        sent.append(rpc["params"]["message"])
        return httpx.Response(
            200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": {"task": task("completed")}}
        )

    card = pb.AgentCard(
        name="Agent",
        supported_interfaces=[
            pb.AgentInterface(
                url="http://test/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
            )
        ],
    )
    config = A2AConfig()
    metadata = {
        "skill": "extra",
        "preparation": True,
        "trace": {"new": 1},
        "conversation_language": "en",
    }
    original_message = copy.deepcopy(message)
    original_metadata = copy.deepcopy(metadata)
    async with BackendInterface(config=config) as backend:
        http = httpx.AsyncClient(transport=httpx.MockTransport(send))
        backend._registry.connections["a"] = A2AConnection(
            "a", http, card, config, backend._update_task, backend._connection_event
        )
        await backend.send_message("a", message, skill=skill, metadata=metadata)
    assert sent[0]["metadata"] == {**expected_metadata, "conversation_language": "en"}
    assert sent[0]["parts"][0]["text"] == "Make a page"
    assert message == original_message
    assert metadata == original_metadata


async def test_late_submission_receipt_cannot_replace_a_queried_terminal_task():
    started = asyncio.Event()
    release = asyncio.Event()

    async def command(method: str, **kwargs):
        if method == "send_message":
            started.set()
            await release.wait()
            return {"kind": "task", "task": task("working")}
        return {"kind": "task", "task": task("failed")}

    async with BackendInterface(config=A2AConfig()) as backend:
        connection = AsyncMock()
        connection.command.side_effect = command
        backend._registry.connection = AsyncMock(return_value=connection)
        events = AsyncMock()
        subscription = backend.subscribe(events)
        pending = asyncio.create_task(backend.send_message("slides", "revise", task_id="t"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2)
            terminal = await backend.get_task("slides", "t")
        finally:
            release.set()
        assert await pending == terminal
        assert backend.snapshot("slides", "t") == terminal["task"]
        await subscription.flush()
        assert [
            c.args[0].task for c in events.call_args_list if isinstance(c.args[0], TaskUpdated)
        ] == [terminal["task"]]


async def test_stale_submission_over_http_does_not_reopen_a_finished_task() -> None:
    requests = []

    async def send(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content)
        requests.append(rpc["method"])
        if rpc["method"] == "GetTask":
            result = task("failed")
        else:
            result = {"task": task("working")}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": result})

    card = pb.AgentCard(
        name="Slides",
        supported_interfaces=[
            pb.AgentInterface(
                url="http://test/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
            )
        ],
    )
    config = A2AConfig()
    async with BackendInterface(config=config) as backend:
        http = httpx.AsyncClient(transport=httpx.MockTransport(send))
        backend._registry.connections["slides"] = A2AConnection(
            "slides", http, card, config, backend._update_task, backend._connection_event
        )
        terminal = await backend.get_task("slides", "t")
        receipt = await backend.send_message("slides", "revise", message_id="original")
        assert receipt == terminal
        assert backend.snapshot("slides", "t") == terminal["task"]
        assert requests == ["GetTask", "SendMessage"]
