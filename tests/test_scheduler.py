from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

from interax_work import (
    FileRef,
    SessionBusyError,
    StreamingAgent,
    StreamingEvent,
    TaskContext,
)
from interax_work.session import CodingSession
from interax_work.streaming import EventEmitter
from interax_work.testing import ScriptedModel, assistant_message

from .helpers import CallbackExecutor, add_plan, attach_session, create_session, item


@pytest.mark.asyncio
async def test_independent_items_overlap_and_dependents_wait_for_all(tmp_path: Path) -> None:
    session = create_session(
        tmp_path,
        plan_items=[
            item("left"),
            item("right"),
            item("join", depends_on=("left", "right")),
        ],
    )
    entered: set[str] = set()
    both_started = asyncio.Event()
    release = asyncio.Event()
    finished: set[str] = set()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        identity = context.item.id
        if identity == "join":
            assert finished == {"left", "right"}
        else:
            entered.add(identity)
            if len(entered) == 2:
                both_started.set()
            await release.wait()
            finished.add(identity)
        context.workspace.write_file(f"{identity}.py", f"def {identity}():\n    return True\n")
        await emit("text_delta", {"text": identity}, None)
        return identity

    agent = StreamingAgent(name="Coding", max_concurrency=2)
    attach_session(agent, session)
    task = asyncio.create_task(agent.run(executor=CallbackExecutor(execute)))
    try:
        await asyncio.wait_for(both_started.wait(), timeout=3)
        assert [plan.status for plan in session.snapshot().plan_items] == [
            "processing",
            "processing",
            "pending",
        ]
    finally:
        release.set()
    result = await asyncio.wait_for(task, timeout=3)
    assert result.completed
    assert all(plan.status == "done" for plan in result.status.plan_items)


@pytest.mark.asyncio
async def test_six_independent_items_start_in_one_scheduling_wave(tmp_path: Path) -> None:
    session = create_session(
        tmp_path,
        plan_items=[item(f"item-{index}") for index in range(6)],
    )
    entered: set[str] = set()
    all_started = asyncio.Event()
    release = asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        entered.add(context.item.id)
        if len(entered) == 6:
            all_started.set()
        await release.wait()
        return "done"

    agent = StreamingAgent(name="Six", max_concurrency=6)
    attach_session(agent, session)
    task = asyncio.create_task(agent.run(executor=CallbackExecutor(execute)))
    try:
        await asyncio.wait_for(all_started.wait(), timeout=3)
        assert {plan.status for plan in session.snapshot().plan_items} == {"processing"}
    finally:
        release.set()
    assert (await asyncio.wait_for(task, timeout=3)).completed


@pytest.mark.asyncio
@pytest.mark.parametrize("access", ["write", "read"])
async def test_same_file_writes_serialize_but_readers_overlap(tmp_path: Path, access: str) -> None:
    session = create_session(
        tmp_path,
        plan_items=[
            item(
                "first",
                files=[{"path": "shared.py", "access": access, "start_line": 1, "end_line": 1}],
            ),
            item(
                "second",
                files=[{"path": "shared.py", "access": access, "start_line": 9, "end_line": 9}],
            ),
        ],
    )
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    release = asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        if context.item.id == "first":
            first_started.set()
            await release.wait()
        else:
            second_started.set()
        return "done"

    agent = StreamingAgent(name="Coding")
    attach_session(agent, session)
    task = asyncio.create_task(agent.run(executor=CallbackExecutor(execute)))
    try:
        await asyncio.wait_for(first_started.wait(), timeout=3)
        if access == "read":
            await asyncio.wait_for(second_started.wait(), timeout=3)
        else:
            await asyncio.sleep(0.02)
            assert not second_started.is_set()
    finally:
        release.set()
    assert (await asyncio.wait_for(task, timeout=3)).completed


@pytest.mark.asyncio
async def test_failure_keeps_pending_blocks_descendants_but_not_independent_work(
    tmp_path: Path,
) -> None:
    session = create_session(
        tmp_path,
        plan_items=[
            item("bad"),
            item("dependent", depends_on=("bad",)),
            item("independent"),
        ],
    )

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        if context.item.id == "bad":
            raise ValueError("verification failed")
        assert context.item.id == "independent"
        return "verified"

    agent = StreamingAgent(name="Coding")
    attach_session(agent, session)
    result = await agent.run(executor=CallbackExecutor(execute))
    assert not result.completed
    assert result.status.run_state == "failed"
    assert [plan.status for plan in result.status.plan_items] == ["pending", "pending", "done"]
    assert "verification failed" in (result.status.plan_items[0].last_error or "")
    assert result.status.plan_items[1].attempts == 0
    failure = result.status.errors[-1]
    assert failure.plan_item_id == "bad"
    assert failure.error_code == "ValueError"
    assert failure.message == "verification failed"
    assert "bad: ValueError: verification failed" in (result.status.run_error or "")
    assert "dependent: waiting for bad" in (result.status.run_error or "")


@pytest.mark.asyncio
async def test_bounded_retry_and_timeout(tmp_path: Path) -> None:
    session = create_session(
        tmp_path,
        plan_items=[
            item("retry", max_attempts=2),
            item("timeout", timeout_seconds=0.02),
        ],
    )
    calls = 0

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        nonlocal calls
        if context.item.id == "timeout":
            await asyncio.Event().wait()
        calls += 1
        if calls == 1:
            raise RuntimeError("transient")
        return "done"

    agent = StreamingAgent(name="Coding")
    attach_session(agent, session)
    result = await asyncio.wait_for(
        agent.run(executor=CallbackExecutor(execute)),
        timeout=3,
    )
    assert result.status.plan_items[0].status == "done"
    assert result.status.plan_items[0].attempts == 2
    assert result.status.plan_items[1].status == "pending"
    assert "TimeoutError" in (result.status.plan_items[1].last_error or "")
    assert any(
        error.message == "Item exceeded 0.02s execution limit" for error in result.status.errors
    )


@pytest.mark.parametrize("needs_failed_dependency", [False, True])
async def test_followup_request_outcome_tracks_its_own_dependency_graph(
    tmp_path: Path, needs_failed_dependency: bool
) -> None:
    current = item("current", files=(), depends_on=("old",) if needs_failed_dependency else ())
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n' + json.dumps({"plan_item": entry.model_dump()})
                )
            ]
            for entry in (item("old", files=()), current)
        ]
    )
    agent = StreamingAgent(name="request-isolation", model=model, workspace_parent=tmp_path)
    session = create_session(tmp_path / "isolated")
    attach_session(agent, session)
    executed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        executed.append(context.item.id)
        if context.item.id == "old":
            raise ValueError("Previous request failure")
        return "Current answer"

    failed = await agent.run(request="Initial request", executor=CallbackExecutor(execute))
    assert not failed.completed
    assert failed.status.errors[-1].request_id == failed.status.request_history[0].request_id
    result = await agent.run(request="Explain the principle", executor=CallbackExecutor(execute))
    assert result.completed is (not needs_failed_dependency)
    assert result.status.request_history[-1].state == (
        "failed" if needs_failed_dependency else "completed"
    )
    old = result.status.plan_items[0]
    assert len(result.status.request_history) == 2
    assert result.status.request_history[0].state == "failed"
    assert old.status == "pending" and old.attempts == 1
    if needs_failed_dependency:
        assert "current: waiting for old" in (result.status.run_error or "")
        assert executed == ["old"]
    else:
        assert executed == ["old", "current"]
    model.assert_complete()


@pytest.mark.asyncio
async def test_stream_close_cancels_and_awaits_workers_with_a_full_queue(tmp_path: Path) -> None:
    session = create_session(tmp_path, plan_items=[item("a", max_attempts=3)])
    started = asyncio.Event()
    cleaned = asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        started.set()
        try:
            for number in range(100):
                await emit("text_delta", {"text": str(number)}, None)
            await asyncio.Event().wait()
        finally:
            cleaned.set()
        return "unreachable"

    agent = StreamingAgent(name="Coding", event_buffer_size=1)
    attach_session(agent, session)
    stream = agent.run_streamed(executor=CallbackExecutor(execute))
    await anext(stream)
    await asyncio.wait_for(started.wait(), timeout=3)
    await asyncio.wait_for(stream.aclose(), timeout=3)
    assert cleaned.is_set()
    assert session.snapshot().run_state == "cancelled"
    plan = session.snapshot().plan_items[0]
    assert plan.status == "pending" and plan.requires_retry
    assert plan.attempts == 1
    result = await agent.run(executor=CallbackExecutor(execute))
    assert result.status.plan_items[0].attempts == 1


@pytest.mark.asyncio
async def test_crash_recovery_requires_explicit_inspected_retry(tmp_path: Path) -> None:
    session = create_session(tmp_path, plan_items=[item("a")])
    session.start_item("a")
    agent = StreamingAgent(name="Coding")
    attach_session(agent, session)

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return "done"

    executor = CallbackExecutor(execute)
    with pytest.raises(RuntimeError, match="Interrupted"):
        await agent.run(executor=executor)
    session = CodingSession.open(tmp_path)
    session.recover_interrupted()
    assert not (await agent.run(executor=executor)).completed
    session.retry("a")
    assert (await agent.run(executor=executor)).completed
    assert session.snapshot().plan_items[0].attempts == 2


@pytest.mark.asyncio
async def test_live_plan_submission_while_keep_alive_and_graceful_stop(tmp_path: Path) -> None:
    session = CodingSession.create(tmp_path)
    completed = asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        completed.set()
        return "live task finished"

    agent = StreamingAgent(name="Coding")
    attach_session(agent, session)

    async def consume() -> None:
        async for _ in agent.run_streamed(
            executor=CallbackExecutor(execute),
            keep_alive=True,
            poll_interval=0.01,
        ):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.02)
    add_plan(CodingSession.open(tmp_path), [item("live")])
    await asyncio.wait_for(completed.wait(), timeout=3)
    session.request_stop()
    await asyncio.wait_for(task, timeout=3)
    assert session.snapshot().plan_items[0].status == "done"
    assert session.snapshot().run_state == "idle"


@pytest.mark.asyncio
async def test_exclusive_scheduler_lease_also_applies_across_processes(tmp_path: Path) -> None:
    session = CodingSession.create(tmp_path)
    with session.run_lease():
        with pytest.raises(SessionBusyError):
            with CodingSession.open(tmp_path).run_lease():
                pass
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "from interax_work.session import CodingSession; "
            "from interax_work import SessionBusyError; import sys; "
            "s = CodingSession.open(sys.argv[1]); "
            "\ntry:\n with s.run_lease(): sys.exit(9)"
            "\nexcept SessionBusyError: sys.exit(0)",
            str(tmp_path),
        )
        assert await asyncio.wait_for(process.wait(), timeout=15) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("resource_lock", [False, True])
async def test_writer_reader_and_explicit_resource_conflicts_serialize(
    tmp_path: Path, resource_lock: bool
) -> None:
    plans = [
        item("writer", resources=("database",) if resource_lock else ()),
        item(
            "reader",
            files=(FileRef(path="reader.py" if resource_lock else "writer.py"),),
            resources=("database",) if resource_lock else (),
        ),
    ]
    session = create_session(tmp_path, plan_items=plans)
    entered = asyncio.Event()
    release = asyncio.Event()
    reader_entered = asyncio.Event()

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        if context.item.id == "writer":
            entered.set()
            await release.wait()
        else:
            reader_entered.set()
        return "done"

    agent = StreamingAgent(name="Coding")
    attach_session(agent, session)
    task = asyncio.create_task(agent.run(executor=CallbackExecutor(execute)))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        await asyncio.sleep(0.02)
        assert not reader_entered.is_set()
    finally:
        release.set()
    assert (await asyncio.wait_for(task, timeout=3)).completed
    assert reader_entered.is_set()


@pytest.mark.asyncio
async def test_progress_is_persisted_before_emitting_and_errors_remain_pending(
    tmp_path: Path,
) -> None:
    session = create_session(tmp_path, plan_items=[item("progress")])

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        assert context.item.status == "processing" and context.item.attempts == 1
        await emit("text_delta", {"text": "Inspecting the function"}, None)
        await emit("tool_called", {"item_type": "tool_call_item"}, None)
        raise RuntimeError("test was not successful")

    events: list[StreamingEvent] = []
    agent = StreamingAgent(name="Coding")
    attach_session(agent, session)
    async for event in agent.run_streamed(executor=CallbackExecutor(execute)):
        events.append(event)
        if event.type == "text_delta":
            assert session.snapshot().plan_items[0].progress == "Inspecting the function"
    plan = session.snapshot().plan_items[0]
    assert plan.status == "pending"
    assert plan.progress == "Inspecting the function"
    assert plan.last_event == "plan_error"
    assert "test was not successful" in (plan.last_error or "")
    assert "plan_done" not in {event.type for event in events}


@pytest.mark.asyncio
async def test_text_delta_publication_avoids_per_event_status_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session = create_session(tmp_path, plan_items=[item("stream")])
    original_snapshot = session.snapshot
    snapshot_calls = 0

    def counted_snapshot():
        nonlocal snapshot_calls
        snapshot_calls += 1
        return original_snapshot()

    monkeypatch.setattr(session, "snapshot", counted_snapshot)

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        for index in range(80):
            await emit("text_delta", {"text": f"chunk-{index} "}, None)
        return "stream complete"

    agent = StreamingAgent(name="Streaming", progress_flush_interval=30)
    attach_session(agent, session)
    events = [event async for event in agent.run_streamed(executor=CallbackExecutor(execute))]

    assert sum(event.type == "text_delta" for event in events) == 80
    assert snapshot_calls < 12
    sequences = [event.status_seq for event in events]
    assert sequences == sorted(sequences)


@pytest.mark.asyncio
async def test_request_remains_active_until_visual_execution_finishes(tmp_path: Path) -> None:
    from interax_work import RenderboardOperation

    agent = StreamingAgent(
        name="Request lifecycle",
        workspace_parent=tmp_path,
        renderboard_planner=lambda _request, _status: (
            RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="result",
                content="<p>Ready</p>",
                title="Result",
            ),
        ),
    )
    observed: list[tuple[str, str | None, str | None]] = []

    async for event in agent.run_streamed(request="Create a visible result"):
        if event.type in {"plan_added", "plan_done", "request_finished"}:
            status = agent.read_status()
            request = status.request_history[-1]
            observed.append((event.type, request.state, status.active_request_id))

    assert observed[0][0] == "plan_added"
    assert observed[0][1] == "planning"
    assert observed[0][2] is not None
    assert observed[1] == ("plan_done", "processing", observed[0][2])
    assert observed[2] == ("request_finished", "completed", None)


@pytest.mark.asyncio
async def test_run_with_request_uses_one_request_lifecycle(tmp_path: Path) -> None:
    from interax_work import RenderboardOperation

    agent = StreamingAgent(
        name="Run lifecycle",
        workspace_parent=tmp_path,
        renderboard_planner=lambda _request, _status: (
            RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="summary",
                content="<p>Complete</p>",
                title="Summary",
            ),
        ),
    )
    result = await agent.run(request="Create the summary")

    assert result.completed
    assert result.status.request_history[-1].state == "completed"
    assert result.status.active_request_id is None
    assert result.status.renderboard.items[0].item_id == "summary"
