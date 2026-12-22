from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest

from interax_work import (
    CodingAgent,
    QuickAgent,
    SessionAgent,
    StreamingAgent,
    TaskContext,
    function_tool,
)
from interax_work.delegation import delegate_coding_task
from interax_work.status import parse_status
from interax_work.streaming import EventEmitter
from interax_work.testing import ScriptedModel, assistant_message, function_call

from .helpers import CallbackExecutor, add_plan, internal_session, item
from .test_planning_stream import PausedPlanner, record


@pytest.mark.parametrize("agent_class", [StreamingAgent, CodingAgent])
async def test_text_sessions_publish_answers_and_clone_ownership(
    tmp_path: Path, agent_class: type[SessionAgent]
) -> None:
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("answer", files=()))],
            [assistant_message("The answer is 42.")],
        ]
    )
    agent = agent_class(name="text", model=model, workspace_parent=tmp_path)
    result = await agent.run(request="Answer the question")
    assert result.completed
    assert result.status.plan_items[0].abstract == "The answer is 42."
    assert agent.status_path.read().agent_type == agent.agent_type
    worker_input = json.loads(model.calls[1].input[0]["content"])
    worker_status = worker_input["session_status"]
    assert worker_status["session_id"] == result.status.session_id
    assert worker_status["plan_item"]["status"] == "processing"
    assert worker_status["request"]["input"] == "Answer the question"
    assert "plan_items" not in worker_status
    assert "request_history" not in worker_status
    assert "renderboard" not in worker_status
    assert not agent.status_path.read().renderboard.enabled
    assert not (agent.workspace_root / "renderboard").exists()
    cloned = agent.clone(name="independent")
    assert isinstance(cloned, agent_class)
    assert cloned.workspace_root != agent.workspace_root
    assert not cloned.read_status().plan_items
    payload = json.loads(model.calls[0].input[0]["content"])
    assert payload["request"] == "Answer the question"
    assert "renderboard_operation" in (model.calls[0].system_instructions or "")
    assert '"renderboard_only": false' in (model.calls[0].system_instructions or "")
    model.assert_complete()


async def test_coding_plans_fully_before_execution(tmp_path: Path) -> None:
    model = PausedPlanner('{"supersede":[]}\n' + record("first"), record("second"))
    agent = CodingAgent(name="deep", model=model, workspace_parent=tmp_path)
    observed: list[str] = []

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        assert model.release.is_set()
        return "Verified"

    async for event in agent.run_streamed(
        request="Solve two tasks", executor=CallbackExecutor(execute)
    ):
        observed.append(event.type)
        if event.type == "plan_added":
            assert "plan_started" not in observed
            model.release.set()
    assert observed.index("planning_finished") < observed.index("plan_started")
    assert not isinstance(agent, StreamingAgent)
    assert isinstance(agent, SessionAgent)


async def test_quick_agent_reuses_runner_tools() -> None:
    from interax_work import function_tool

    @function_tool
    def meaning() -> int:
        """Return the requested number."""
        return 42

    model = ScriptedModel(
        [
            [function_call("meaning", {}, call_id="meaning")],
            [assistant_message("42")],
        ]
    )
    agent = QuickAgent(name="quick", model=model, tools=[meaning])
    assert await agent.run("Get the number") == "42"
    assert all(call.streamed for call in model.calls)
    assert agent.model_settings.reasoning is not None
    assert agent.model_settings.reasoning.effort == "none"
    model.assert_complete()


async def test_nested_agents_own_status_and_handoff_selected_files(tmp_path: Path) -> None:
    grandchild_model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("value"))],
            [
                function_call(
                    "write_file",
                    {"path": "value.py", "content": "value = 42\n"},
                    call_id="write-value",
                )
            ],
            [assistant_message("Implemented value = 42.")],
        ]
    )
    child_model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("value"))],
            [
                function_call(
                    "delegate_coding_task",
                    {
                        "goal": "Implement value.py with value = 42",
                        "input_files": [],
                        "output_files": ["value.py"],
                    },
                    call_id="delegate-value",
                )
            ],
            [assistant_message("Verified the delegated value.")],
        ]
    )
    created: list[SessionAgent] = []

    def factory(**kwargs: Any) -> SessionAgent:
        kwargs["model"] = child_model if kwargs["child_depth"] == 1 else grandchild_model
        child = CodingAgent(**kwargs)
        created.append(child)
        return child

    parent = StreamingAgent(
        name="outer",
        workspace_parent=tmp_path,
        child_agent_factory=factory,
    )
    add_plan(internal_session(parent), [item("value")])

    async def execute(context: TaskContext, emit: EventEmitter) -> str:
        return await delegate_coding_task(
            parent,
            context,
            "Implement value.py using nested coding work",
            output_files=("value.py",),
            emit=emit,
        )

    result = await parent.run(executor=CallbackExecutor(execute))
    assert result.completed, result.status.run_error
    child, grandchild = created
    assert len({agent.workspace_root for agent in (parent, child, grandchild)}) == 3
    assert child.workspace_root.is_relative_to(parent.workspace_root / ".interax/children")
    assert grandchild.workspace_root.is_relative_to(child.workspace_root / ".interax/children")
    for agent in (parent, child, grandchild):
        assert (agent.workspace_root / "value.py").read_text() == "value = 42\n"
        assert agent.status_path.read().session_id == agent.read_status().session_id
        assert len(agent.read_status().plan_items) == 1
    record_data = parent.status_path.read().child_agents[0]
    assert record_data.state == "completed"
    assert parent.read_child_status(record_data.session_id).agent_type == "coding"
    assert parent.read_child_file(record_data.session_id, "value.py") == "value = 42\n"
    nested = parse_status(parent.read_child_file(record_data.session_id, "STATUS.md"))
    assert nested.child_agents[0].session_id == grandchild.read_status().session_id
    with pytest.raises(ValueError):
        parent.read_child_file(record_data.session_id, ".interax/state.json")
    with pytest.raises(ValueError):
        parent.read_child_file(record_data.session_id, "../STATUS.md")
    with pytest.raises(KeyError):
        parent.read_child_status(grandchild.read_status().session_id)
    with pytest.raises(ValueError, match="depth"):
        grandchild.create_child_agent(name="too deep")
    child_model.assert_complete()
    grandchild_model.assert_complete()


async def test_child_delegation_requires_declared_output_write_access(tmp_path: Path) -> None:
    parent = StreamingAgent(name="outer", workspace_parent=tmp_path)
    context = TaskContext(internal_session(parent), item("value"))
    with pytest.raises(PermissionError, match="requires write access"):
        await delegate_coding_task(
            parent,
            context,
            "Implement value.py",
            output_files=("undeclared.py",),
        )
    assert not (parent.workspace_root / ".interax" / "children").exists()


async def test_delegation_permission_failure_is_returned_to_the_parent_model(
    tmp_path: Path,
) -> None:
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("value"))],
            [
                function_call(
                    "delegate_coding_task",
                    {
                        "goal": "Implement undeclared.py",
                        "input_files": [],
                        "output_files": ["undeclared.py"],
                    },
                    call_id="undeclared",
                )
            ],
            [assistant_message("The delegation was rejected before starting child work.")],
        ]
    )
    agent = StreamingAgent(name="recover-delegation", model=model, workspace_parent=tmp_path)
    result = await agent.run(request="Recover from a rejected child output")

    assert result.completed, result.status.run_error
    assert len(model.calls) == 3
    assert "PermissionError" in str(model.calls[2].input)
    assert "requires write access" in str(model.calls[2].input)
    assert not (agent.workspace_root / ".interax" / "children").exists()
    model.assert_complete()


async def test_child_cancellation_propagates_and_preserves_ownership(tmp_path: Path) -> None:
    model = PausedPlanner('{"supersede":[]}\n' + record("value"), "")

    def factory(**kwargs: Any) -> SessionAgent:
        kwargs["model"] = model
        return CodingAgent(**kwargs)

    parent = StreamingAgent(
        name="outer",
        workspace_parent=tmp_path,
        child_agent_factory=factory,
    )
    context = TaskContext(internal_session(parent), item("value"))
    task = asyncio.create_task(delegate_coding_task(parent, context, "Implement value.py"))

    async def planner_started() -> None:
        while not model.calls:
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(planner_started(), 5)
        child_record = parent.status_path.read().child_agents[0]
        assert child_record.state == "running"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert parent.status_path.read().child_agents[0].state == "cancelled"
        assert (
            parent.read_child_status(child_record.session_id).session_id
            != parent.read_status().session_id
        )
        assert model.closed.is_set()
    finally:
        model.release.set()
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_failed_child_propagates_specific_error_to_parent_task(tmp_path: Path) -> None:
    child_model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("value"))],
            [
                function_call(
                    "write_file", {"path": "other.py", "content": "42"}, call_id="bad-write"
                )
            ],
            [
                function_call(
                    "write_file",
                    {"path": "value.py", "content": "value = 42\n"},
                    call_id="corrected-write",
                )
            ],
            [assistant_message("Detected the denied path and wrote the declared output.")],
        ]
    )
    parent_model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + record("value"))],
            [
                function_call(
                    "delegate_coding_task",
                    {"goal": "Implement value.py", "input_files": [], "output_files": ["value.py"]},
                    call_id="failed-child",
                )
            ],
            [assistant_message("The child completed the declared file after correcting its path.")],
        ]
    )

    def factory(**kwargs: Any) -> SessionAgent:
        kwargs["model"] = child_model
        return CodingAgent(**kwargs)

    parent = StreamingAgent(
        name="parent", model=parent_model, workspace_parent=tmp_path, child_agent_factory=factory
    )
    result = await parent.run(request="Delegate implementation")
    assert result.completed
    assert len(result.status.child_agents) == 1
    child = result.status.child_agents[0]
    assert child.state == "completed"
    assert not (parent.workspace_root / "other.py").exists()
    assert (parent.workspace_root / "value.py").read_text() == "value = 42\n"
    parent_model.assert_complete()
    child_model.assert_complete()


@pytest.mark.parametrize("failure", ["missing_output", "parent_conflict"])
async def test_child_import_failure_preserves_parent_files(tmp_path: Path, failure: str) -> None:
    parent = StreamingAgent(name="outer", workspace_parent=tmp_path)
    target = parent.workspace_root / "value.py"
    target.write_text("value = 1\n")

    @function_tool
    def concurrent_edit() -> str:
        """Simulate a host edit while the isolated child is working."""
        target.write_text("value = 99\n")
        return "Host edit completed"

    responses = [[assistant_message('{"supersede":[]}\n' + record("value"))]]
    if failure == "parent_conflict":
        responses.extend(
            [
                [
                    function_call(
                        "write_file",
                        {"path": "value.py", "content": "value = 42\n"},
                        call_id="child-write",
                    )
                ],
                [function_call("concurrent_edit", {}, call_id="host-edit")],
            ]
        )
    responses.append([assistant_message("Child work completed")])
    model = ScriptedModel(responses)

    def factory(**kwargs: Any) -> SessionAgent:
        kwargs["model"] = model
        kwargs["tools"] = [concurrent_edit]
        return CodingAgent(**kwargs)

    parent.child_agent_factory = factory
    context = TaskContext(internal_session(parent), item("value"))
    error_type = FileNotFoundError if failure == "missing_output" else ValueError
    with pytest.raises(error_type):
        await delegate_coding_task(
            parent, context, "Implement value.py", output_files=("value.py",)
        )
    assert target.read_text() == ("value = 1\n" if failure == "missing_output" else "value = 99\n")
    assert parent.status_path.read().child_agents[0].state == "failed"
    model.assert_complete()


def test_status_regex_extracts_single_line_records_with_escaped_content(tmp_path: Path) -> None:
    agent = CodingAgent(name="regex", workspace_parent=tmp_path)
    abstract = '引号 "、}、逗号，以及\n<!-- interax:planItem:end -->\n```json'
    add_plan(internal_session(agent), [item("value", abstract=abstract)])
    text = agent.status_path.read_text()
    section = re.search(
        r"^<!-- interax:planItem:begin -->\n[\s\S]*?^```json\n([\s\S]*?)\n```\n"
        r"<!-- interax:planItem:end -->$",
        text,
        re.M,
    )
    assert section is not None
    rows = re.findall(r"^\{[^\r\n]*\},?$", section.group(1), re.M)
    assert len(rows) == 1
    decoded = json.loads(rows[0].removesuffix(","))
    assert decoded["id"] == "value"
    assert decoded["abstract"] == agent.status_path.read().plan_items[0].abstract
    assert len(text) < 5000
