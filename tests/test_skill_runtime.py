from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from interax_work import RenderboardOperation, StreamingAgent
from interax_work.config import InteraxConfig, ProviderConfig
from interax_work.skill_runtime import load_skill_example
from interax_work.testing import ScriptedModel, assistant_message

from .helpers import add_plan, internal_renderboard, internal_session, item


def root_config() -> InteraxConfig:
    return InteraxConfig(
        default_provider="unit",
        providers={"unit": ProviderConfig(api_key_env="unit-test-key", model="unit-model")},
    )


@pytest.mark.parametrize("name", ["live-slides"])
async def test_skill_example_initializes_an_isolated_agent(name: str, tmp_path: Path) -> None:
    example = load_skill_example("skills", name, root_config(), workspace_parent=tmp_path)
    other = load_skill_example("skills", name, root_config(), workspace_parent=tmp_path)
    try:
        agent = example.initialize()
        sibling = other.initialize()
        assert example.initialize() is agent
        assert agent.workspace_root != sibling.workspace_root
        skill = agent.read_status().skill
        assert skill is not None
        assert skill.name == name
        assert agent.status_path.exists()
        assert example.workflow in str(agent.instructions)
        assert agent.model_settings.reasoning is not None
        assert agent.model_settings.reasoning.effort == "none"
        assert example.provider is not None
    finally:
        await example.close()
        await other.close()


@pytest.mark.parametrize("name", ["../live-slides", "/tmp", "live-slides/example", "missing"])
def test_skill_example_selection_stays_in_the_deployment_catalog(name: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_skill_example("skills", name, root_config(), workspace_parent=tmp_path)


async def test_agent_restore_item_creates_a_new_revision(tmp_path: Path) -> None:
    agent = StreamingAgent(name="restore", workspace_parent=tmp_path)
    board = internal_renderboard(agent)
    board.apply(RenderboardOperation(action="create_item", pageid=0, item_id="text", content="one"))
    original = agent.read_status().renderboard.items[0].active_revision
    board.apply(RenderboardOperation(action="update_item", pageid=0, item_id="text", content="two"))
    previous = agent.read_status().renderboard.items[0].active_revision
    active = await agent.restore_item(0, "text", original)
    assert active > previous
    restored = agent.read_status().renderboard.items[0]
    assert (agent.workspace_root / restored.html_path).read_text() == "one"
    assert len(restored.revisions) == 3


async def test_planner_replaces_waiting_work_and_receives_skill_workflow(tmp_path: Path) -> None:
    planned = item("new")
    model = ScriptedModel(
        [
            [
                assistant_message(
                    json.dumps(
                        {
                            "supersede": ["old", "dependent"],
                            "plan_items": [planned.model_dump(mode="json")],
                        }
                    )
                )
            ]
        ]
    )
    agent = StreamingAgent(name="adaptive", workspace_parent=tmp_path, model=model)
    agent.instructions = "Specialized skill workflow"
    add_plan(internal_session(agent), [item("old"), item("dependent", depends_on=("old",))])
    events = [event async for event in agent.plan_streamed("Replace the old goal")]
    status = agent.read_status()
    assert [plan.status for plan in status.plan_items] == ["superseded", "superseded", "pending"]
    assert "Specialized skill workflow" in (model.calls[0].system_instructions or "")
    assert "existing_plan_items" in str(model.calls[0].input)
    assert sum(event.type == "plan_added" for event in events) == 1
    assert events[-1].type == "planning_finished"
    model.assert_complete()


def test_replacing_work_preserves_dependency_integrity(tmp_path: Path) -> None:
    agent = StreamingAgent(name="adaptive", workspace_parent=tmp_path)
    session = internal_session(agent)
    add_plan(session, [item("old"), item("dependent", depends_on=("old",))])
    with pytest.raises(ValueError, match="dependent"):
        cast(Any, session)._revise_plan([item("new")], ["old"])
    assert [plan.status for plan in agent.read_status().plan_items] == ["pending", "pending"]


async def test_received_delegation_reuses_its_identity(tmp_path: Path) -> None:
    answer = item("review", kind="answer", files=(), abstract="There is no outstanding work.")
    plan = json.dumps({"plan_items": [answer.model_dump(mode="json")]})
    model = ScriptedModel([[assistant_message(plan)]])
    agent = StreamingAgent(name="received", workspace_parent=tmp_path, model=model)
    request_id = agent.receive_delegation("Review current work")
    assert agent.read_status().request_history[0].state == "received"
    async for _ in agent.run_streamed(request="Review current work", _request_id=request_id):
        pass
    status = agent.read_status()
    assert len(status.request_history) == 1
    assert status.request_history[0].request_id == request_id
    assert status.request_history[0].state == "completed"
    assert status.request_history[0].answer == "There is no outstanding work."
