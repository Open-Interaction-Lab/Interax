from __future__ import annotations

import asyncio
import json
import threading
from contextlib import aclosing
from pathlib import Path
from typing import Any

import pytest

from interax_work import (
    Agent,
    FileChange,
    GuardrailFunctionOutput,
    OutputGuardrail,
    RunContextWrapper,
    Runner,
    SessionBusyError,
    StreamingAgent,
    TaskContext,
    Workspace,
    function_tool,
)
from interax_work.exceptions import UserError
from interax_work.session import CodingSession
from interax_work.testing import ScriptedModel, assistant_message, function_call

from .helpers import attach_session, create_session, item


@pytest.mark.asyncio
async def test_runner_streams_text_and_executes_native_tools(
    tmp_path: Path,
) -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    "write_file",
                    {
                        "path": "double.py",
                        "content": "def double(value):\n    return value * 2\n",
                    },
                    call_id="write-double",
                )
            ],
            [assistant_message("Implemented double.")],
        ]
    )
    agent = StreamingAgent(name="Coding", model=model)
    assert isinstance(agent, Agent)
    assert Runner.__module__ == "interax_work.run"
    session = create_session(tmp_path, plan_items=[item("double")])
    attach_session(agent, session)
    events = [event async for event in agent.run_streamed()]
    assert session.snapshot().run_state == "completed"
    assert (tmp_path / "double.py").read_text() == "def double(value):\n    return value * 2\n"
    assert (
        "".join(event.data["text"] for event in events if event.type == "text_delta")
        == "Implemented double."
    )
    assert {"tool_called", "tool_output", "plan_done"}.issubset(event.type for event in events)
    assert any(event.upstream_event is not None for event in events)
    assert all(json.loads(json.dumps(event.to_dict()))["type"] == event.type for event in events)
    assert all(call.streamed for call in model.calls)
    assert "instruction hierarchy" in (model.calls[0].system_instructions or "")
    assert "atomic_plan_item" in str(model.calls[0].input)
    assert session.snapshot().plan_items[0].changes[0].start_line == 1
    model.assert_complete()


@pytest.mark.asyncio
async def test_native_output_guardrail_failure_is_not_marked_done(tmp_path: Path) -> None:
    def reject_output(
        context: RunContextWrapper[TaskContext], agent: Agent[TaskContext], output: Any
    ) -> GuardrailFunctionOutput:
        return GuardrailFunctionOutput(output_info="Rejected", tripwire_triggered=True)

    model = ScriptedModel([[assistant_message("Unverified success")]])
    session = create_session(tmp_path, plan_items=[item("guarded")])
    agent = StreamingAgent(
        name="Coding",
        model=model,
        output_guardrails=[OutputGuardrail(guardrail_function=reject_output)],
    )
    attach_session(agent, session)
    events = [event async for event in agent.run_streamed()]
    plan = session.snapshot().plan_items[0]
    assert plan.status == "pending"
    assert "OutputGuardrailTripwireTriggered" in (plan.last_error or "")
    assert "plan_done" not in {event.type for event in events}
    model.assert_complete()


@pytest.mark.asyncio
async def test_native_max_turns_preserves_side_effect_but_does_not_mark_done(
    tmp_path: Path,
) -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    "write_file",
                    {"path": "limited.py", "content": "value = 1\n"},
                    call_id="limited",
                )
            ],
        ]
    )
    session = create_session(tmp_path, plan_items=[item("limited")])
    agent = StreamingAgent(name="Coding", model=model, max_turns=1)
    attach_session(agent, session)
    result = await agent.run()
    plan = result.status.plan_items[0]
    assert plan.status == "pending" and plan.changes
    assert "MaxTurnsExceeded" in (plan.last_error or "")
    assert (tmp_path / "limited.py").read_text() == "value = 1\n"
    model.assert_complete()


@pytest.mark.asyncio
async def test_native_tool_cancellation_is_awaited_before_releasing_lease(tmp_path: Path) -> None:
    entered = asyncio.Event()
    cleaned = asyncio.Event()

    @function_tool
    async def wait_for_release() -> str:
        """Wait until explicitly released by the host."""
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()
        return "unreachable"

    model = ScriptedModel([[function_call("wait_for_release", {}, call_id="wait")]])
    session = create_session(tmp_path, plan_items=[item("cancelled")])
    agent = StreamingAgent(name="Coding", model=model, tools=[wait_for_release])
    attach_session(agent, session)

    async def consume() -> None:
        async with aclosing(agent.run_streamed()) as events:
            async for _ in events:
                pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(entered.wait(), timeout=3)
    task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=3)
    assert cleaned.is_set()
    assert session.snapshot().run_state == "cancelled"
    assert session.snapshot().plan_items[0].requires_retry
    with CodingSession.open(tmp_path).run_lease():
        pass


@pytest.mark.asyncio
async def test_invalid_native_plan_is_not_partially_persisted(tmp_path: Path) -> None:
    proposed = [item("valid"), item("invalid", depends_on=("missing",))]
    model = ScriptedModel(
        [
            [
                assistant_message(
                    json.dumps(
                        {
                            "plan_items": [plan.model_dump(mode="json") for plan in proposed],
                        }
                    )
                )
            ]
            for _ in range(2)
        ]
    )
    session = CodingSession.create(tmp_path)
    with pytest.raises(ValueError, match="Unknown dependency"):
        agent = StreamingAgent(name="Coding", model=model, max_planning_retries=1)
        attach_session(agent, session)
        await agent.plan("Plan work")
    assert session.snapshot().plan_items == ()
    assert len(model.calls) == 2
    assert "Unknown dependency" in str(model.calls[1].input)


@pytest.mark.asyncio
async def test_native_planner_recovers_after_inspecting_missing_file(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    "inspect_project_file",
                    {"path": "visual.json", "start_line": 1, "end_line": 2},
                    call_id="inspect-missing",
                )
            ],
            [
                assistant_message(
                    '{"supersede":[]}\n{"plan_item":' + item("value").model_dump_json() + "}"
                )
            ],
        ]
    )
    session = CodingSession.create(tmp_path)
    agent = StreamingAgent(name="Coding", model=model)
    attach_session(agent, session)
    await agent.plan("Plan work")
    assert session.snapshot().plan_items[0].id == "value"
    assert "file_not_found" in str(model.calls[1].input)
    assert "project_tree" in str(model.calls[1].input)
    model.assert_complete()


@pytest.mark.asyncio
@pytest.mark.parametrize("path", [".env", ".env.local", "../outside"])
async def test_native_planner_inspection_rejects_private_or_escaping_paths(
    tmp_path: Path, path: str
) -> None:
    (tmp_path / ".env.local").write_text("synthetic-private-data")
    model = ScriptedModel(
        [
            [
                function_call(
                    "inspect_project_file",
                    {"path": path, "start_line": 1, "end_line": 2},
                    call_id="inspect",
                )
            ]
        ]
    )
    session = CodingSession.create(tmp_path)
    with pytest.raises(UserError, match="Error running tool inspect_project_file"):
        agent = StreamingAgent(name="Coding", model=model)
        attach_session(agent, session)
        await agent.plan("Inspect files")
    assert session.snapshot().plan_items == ()
    assert "synthetic-private-data" not in (tmp_path / "STATUS.md").read_text()


@pytest.mark.asyncio
async def test_cancel_waits_for_inflight_builtin_file_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    original = Workspace.write_file

    def blocked_write(workspace: Workspace, path: str, content: str) -> tuple[FileChange, ...]:
        entered.set()
        if not release.wait(timeout=5):
            raise TimeoutError("Test did not release file write")
        return original(workspace, path, content)

    monkeypatch.setattr(Workspace, "write_file", blocked_write)
    model = ScriptedModel(
        [
            [
                function_call(
                    "write_file",
                    {"path": "cancelled.py", "content": "value = 1\n"},
                    call_id="write",
                )
            ]
        ]
    )
    session = create_session(tmp_path, plan_items=[item("cancelled")])
    agent = StreamingAgent(name="Coding", model=model)
    attach_session(agent, session)

    async def consume() -> None:
        async with aclosing(agent.run_streamed()) as events:
            async for _ in events:
                pass

    task = asyncio.create_task(consume())
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        task.cancel()
        await asyncio.sleep(0.03)
        assert not task.done()
        with pytest.raises(SessionBusyError):
            with CodingSession.open(tmp_path).run_lease():
                pass
    finally:
        release.set()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=3)
    assert (tmp_path / "cancelled.py").read_text() == "value = 1\n"
    plan = session.snapshot().plan_items[0]
    assert plan.status == "pending" and plan.requires_retry and plan.changes


@pytest.mark.asyncio
async def test_native_tool_failures_do_not_become_successful_plan_items(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    "write_file", {"path": "undeclared.py", "content": "unsafe"}, call_id="bad"
                )
            ],
        ]
    )
    session = create_session(tmp_path, plan_items=[item("declared")])
    agent = StreamingAgent(name="Coding", model=model)
    attach_session(agent, session)
    result = await agent.run()
    assert not result.completed
    assert result.status.plan_items[0].status == "pending"
    assert not (tmp_path / "undeclared.py").exists()


@pytest.mark.asyncio
async def test_native_structured_planner_persists_atomic_dag(tmp_path: Path) -> None:
    proposal = {
        "plan_items": [
            plan.model_dump(mode="json")
            for plan in (
                item("implementation"),
                item("focused_test", kind="test", depends_on=("implementation",)),
            )
        ]
    }
    model = ScriptedModel([[assistant_message(json.dumps(proposal))]])
    session = CodingSession.create(tmp_path)
    agent = StreamingAgent(name="Coding", model=model)
    attach_session(agent, session)
    events = [event async for event in agent.plan_streamed("Implement and test one function")]
    assert sum(event.type == "plan_added" for event in events) == 1
    assert events[-1].type == "planning_finished"
    assert [plan.id for plan in CodingSession.open(tmp_path).snapshot().plan_items] == [
        "implementation",
        "focused_test",
    ]
    assert session.snapshot().plan_items[1].depends_on == ("implementation",)
    assert all(call.streamed for call in model.calls)
    model.assert_complete()
