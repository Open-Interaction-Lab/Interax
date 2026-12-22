from __future__ import annotations

import json
from pathlib import Path

import pytest

from interax_work import (
    RenderboardOperation,
    RoutedWorkflow,
    StreamingAgent,
    StreamingWorkflow,
    Workflow,
    WorkflowContext,
)
from interax_work.testing import ScriptedModel, assistant_message

from .helpers import CallbackExecutor, item


async def test_workflow_routes_limits_and_restores_policy(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + json.dumps({"plan_item": item("first").model_dump(mode="json")})
                )
            ]
        ]
    )
    agent = StreamingAgent(name="workflow", model=model, workspace_parent=tmp_path)

    async def execute(*args: object) -> str:
        assert agent.max_concurrency == 1
        assert agent.max_plan_items == 2
        return "complete"

    class DomainWorkflow(RoutedWorkflow):
        async def select(self, context: WorkflowContext) -> Workflow:
            context.values["route"] = "focused"
            return StreamingWorkflow(
                granularity="One independently verifiable function per Item.",
                max_items=2,
                concurrency=1,
                executor_factory=lambda context: CallbackExecutor(execute),
            )

    context = WorkflowContext(agent, "Implement a function")
    events = [event async for event in DomainWorkflow().run(context)]
    assert events[-1].type == "request_finished"
    assert context.values["route"] == "focused"
    assert agent.max_concurrency == 6
    assert agent.max_plan_items == 64
    assert agent.planning_guidance == ""
    assert "One independently" in (model.calls[0].system_instructions or "")


async def test_nested_workflow_restores_outer_plan_validator(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + json.dumps({"plan_item": item("first").model_dump(mode="json")})
                )
            ],
            [],
        ]
    )
    agent = StreamingAgent(name="nested", model=model, workspace_parent=tmp_path)

    def outer_validator(proposal: object, document: object) -> None:
        return None

    agent.plan_validator = outer_validator

    async def execute(*args: object) -> str:
        return "complete"

    inner = StreamingWorkflow(executor_factory=lambda context: CallbackExecutor(execute))
    async for _ in inner.run(WorkflowContext(agent, "Inner")):
        pass

    assert agent.plan_validator is outer_validator


async def test_visual_workflow_rejects_incomplete_operation_before_admission(
    tmp_path: Path,
) -> None:
    malformed = json.dumps({"plan_item": item("missing-visual").model_dump(mode="json")})
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + malformed)],
            [assistant_message(malformed)],
        ]
    )
    agent = StreamingAgent(
        name="visual-policy", model=model, workspace_parent=tmp_path, max_planning_retries=1
    )
    workflow = StreamingWorkflow(renderboard_only=True)
    with pytest.raises(ValueError, match="requires a renderboard_operation"):
        async for _ in workflow.run(WorkflowContext(agent, "Build a visible page")):
            pass
    assert agent.read_status().plan_items == ()
    assert agent.renderboard_only is False
    assert agent.planning_guidance == ""


async def test_visual_planner_finishes_after_rejecting_redundant_verification(
    tmp_path: Path,
) -> None:
    content = item(
        "scene",
        files=(),
        resources=("renderboard",),
        renderboard_operation=RenderboardOperation(
            action="create_item", pageid=0, item_id="scene", content="<p>Ready</p>"
        ),
    )
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + json.dumps({"plan_item": content.model_dump(mode="json")})
                    + "\n"
                    + json.dumps({"plan_item": item("verify").model_dump(mode="json")})
                )
            ],
            [assistant_message('{"supersede":[]}')],
        ]
    )
    agent = StreamingAgent(name="visual", model=model, workspace_parent=tmp_path)
    workflow = StreamingWorkflow(renderboard_only=True)
    async for _ in workflow.run(WorkflowContext(agent, "Show one scene")):
        pass
    status = agent.read_status()
    assert status.run_state == "completed"
    assert [(entry.id, entry.status) for entry in status.plan_items] == [("scene", "done")]
    assert "repeat the committed supersede record" in str(model.calls[1].input)
    model.assert_complete()


async def test_workflow_item_limit_preserves_committed_work(tmp_path: Path) -> None:
    first = json.dumps({"plan_item": item("first").model_dump(mode="json")})
    second = json.dumps({"plan_item": item("second").model_dump(mode="json")})
    model = ScriptedModel(
        [
            [assistant_message('{"supersede":[]}\n' + first + "\n" + second)],
            [assistant_message(second)],
        ]
    )
    agent = StreamingAgent(
        name="limit", model=model, workspace_parent=tmp_path, max_planning_retries=1
    )

    async def execute(*args: object) -> str:
        return "complete"

    workflow = StreamingWorkflow(
        max_items=1, executor_factory=lambda context: CallbackExecutor(execute)
    )
    with pytest.raises(ValueError, match="at most 1"):
        async for _ in workflow.run(WorkflowContext(agent, "Implement two functions")):
            pass
    assert [plan.id for plan in agent.read_status().plan_items] == ["first"]
    assert agent.max_plan_items == 64


async def test_workflow_applies_and_restores_its_record_format(tmp_path: Path) -> None:
    """A workflow may define a compact planner record format for the duration of its run."""
    standard = item("first").model_dump(mode="json")
    model = ScriptedModel([[assistant_message('{"supersede":[]}\n{"compact":"first"}\n')]])
    agent = StreamingAgent(name="record-format", model=model, workspace_parent=tmp_path)

    def outer_normalizer(record: object, document: object) -> list[object]:
        return [record]

    agent.plan_record_normalizer = outer_normalizer
    agent.plan_record_schema = {"format": "outer"}

    async def execute(*args: object) -> str:
        return "complete"

    workflow = StreamingWorkflow(
        executor_factory=lambda context: CallbackExecutor(execute),
        record_normalizer=lambda record, document: (
            [{"plan_item": standard}]
            if isinstance(record, dict) and "compact" in record
            else [record]
        ),
        record_schema={"format": "NDJSON", "compact_record": {"compact": "id"}},
    )
    async for _ in workflow.run(WorkflowContext(agent, "Build first")):
        pass

    assert [entry.id for entry in agent.read_status().plan_items] == ["first"]
    assert '"compact_record"' in (model.calls[0].system_instructions or "")
    assert agent.plan_record_normalizer is outer_normalizer
    assert agent.plan_record_schema == {"format": "outer"}
