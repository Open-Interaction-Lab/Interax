from __future__ import annotations

import asyncio
import json
import runpy
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import pytest

from interax_work import CodingAgent, StreamingAgent
from interax_work.config import load_config
from interax_work.skill_runtime import SessionExample, load_skill_example

ROOT = Path(__file__).resolve().parents[1]


async def consume_events(
    stream: AsyncIterator[Any], timings: dict[str, float], started: float
) -> None:
    async for event in stream:
        timings.setdefault(event.type, perf_counter() - started)


@pytest.mark.integration
@pytest.mark.parametrize("agent_type", ["streaming", "coding"])
async def test_deepseek_text_root_owns_answers_without_renderboard(
    tmp_path: Path, agent_type: str, record_property: Any
) -> None:
    example = SessionExample(
        load_config(ROOT / "interax.toml"), workspace_parent=tmp_path, agent_type=agent_type
    )
    agent = example.initialize()
    assert isinstance(agent, StreamingAgent if agent_type == "streaming" else CodingAgent)
    started = perf_counter()
    timings: dict[str, float] = {}
    try:
        await asyncio.wait_for(
            consume_events(
                example.delegate(
                    "Explain in one short sentence why 6 times 7 equals 42. "
                    "Give the answer as text."
                ),
                timings,
                started,
            ),
            timeout=90,
        )
        document = agent.read_status()
        record_property("latency", json.dumps({"agent_type": agent_type, **timings}))
        print(f"Text {agent_type}: {timings}")
        assert document.run_state == "completed", document.run_error
        assert "42" in " ".join(item.abstract for item in document.plan_items)
        assert not document.renderboard.enabled
        assert not (agent.workspace_root / "renderboard").exists()
        assert timings["plan_added"] < 8
        if agent_type == "coding":
            assert timings["planning_finished"] < timings["plan_started"]
    finally:
        await example.close()


@pytest.mark.integration
async def test_deepseek_nested_coding_handoff_and_status(
    tmp_path: Path, record_property: Any
) -> None:
    example = SessionExample(load_config(ROOT / "interax.toml"), workspace_parent=tmp_path)
    parent = example.initialize()
    parent.max_child_depth = 1
    parent.required_worker_tools = ("delegate_coding_task",)
    parent.required_output_files = ("solution.py",)
    parent.planning_guidance = (
        "Use one coherent PlanItem for child delegation and result observation. "
        "Declare solution.py with write access. Preserve the requested function contract."
    )
    parent.worker_instructions += (
        "\nFor the assigned heavy Python task, call delegate_coding_task exactly once. "
        "Ask the child to implement the requested function with no extra files or verbose report. "
        "Import solution.py as the output file. After the handoff, reply in at most two short "
        "sentences stating the child session ID and completion result."
    )
    started = perf_counter()
    timings: dict[str, float] = {}
    try:
        await asyncio.wait_for(
            consume_events(
                example.delegate(
                    "Use delegate_coding_task once to create solution.py. The child must implement "
                    "sum_squares(values), which returns the sum of squared values and returns 0 "
                    "for empty input. Ask for no other files and a one-sentence report. Declare "
                    "solution.py as parent write and child output. Reply with the child ID and "
                    "completion state in two sentences."
                ),
                timings,
                started,
            ),
            timeout=150,
        )
        document = parent.read_status()
        record_property("latency", json.dumps(timings))
        print(f"Nested CodingAgent: {timings}")
        assert document.run_state == "completed", document.run_error
        assert len(document.child_agents) == 1
        child = document.child_agents[0]
        assert child.state == "completed"
        observed = parent.read_child_status(child.session_id)
        assert observed.agent_type == "coding"
        assert observed.session_id != document.session_id
        assert observed.run_state == "completed"
        assert not observed.renderboard.enabled
        assert (
            parent.read_child_file(child.session_id, "solution.py")
            == (parent.workspace_root / "solution.py").read_text()
        )
        function = cast(
            Callable[[list[int]], int],
            runpy.run_path(str(parent.workspace_root / "solution.py"))["sum_squares"],
        )
        assert function([]) == 0
        assert function([-3, 0, 4]) == 25
        assert timings["plan_added"] < 8
        assert timings["plan_started"] - timings["plan_added"] < 0.5
        assert "child_event" in timings
    finally:
        await example.close()


@pytest.mark.integration
async def test_deepseek_agent_replaces_scene_and_restores_hidden_content(
    tmp_path: Path, record_property: Any
) -> None:
    example = load_skill_example(
        ROOT / "skills",
        "live-slides",
        load_config(ROOT / "interax.toml"),
        workspace_parent=tmp_path,
    )
    agent = example.initialize()
    metrics: list[dict[str, float]] = []

    async def delegate(goal: str) -> None:
        started = perf_counter()
        timings: dict[str, float] = {}
        await asyncio.wait_for(
            consume_events(example.delegate(goal), timings, started), timeout=120
        )
        metrics.append(timings)
        status = agent.read_status()
        assert status.run_state == "completed", status.run_error
        assert timings["plan_added"] < 8

    try:
        await delegate(
            "On the initialized Page create exactly one large stage Item named stage-one. "
            "Use the Skill stage bounds. Show 'Scene One' and a large blue circle. "
            "Keep HTML under 300 characters."
        )
        first = next(item for item in agent.read_status().renderboard.items if not item.deleted)
        source = first.active_revision
        await delegate(
            f"On Page {first.pageid} replace the scene with a new Item stage-two at the same "
            f"bounds as {first.item_id}. Show 'Scene Two' and a large red square. "
            f'Use replaces:["{first.item_id}"] for an atomic transition: keep the previous '
            "scene visible while generating and hide it when the new scene commits. "
            "Keep both Items and their revisions. Keep new HTML under 300 characters."
        )
        status = agent.read_status()
        old = next(item for item in status.renderboard.items if item.item_id == first.item_id)
        current = next(item for item in status.renderboard.items if item.item_id == "stage-two")
        assert old.hidden and not old.deleted
        assert not current.hidden and not current.deleted
        assert current.bounds == old.bounds
        assert any(
            plan.renderboard_operation and first.item_id in plan.renderboard_operation.replaces
            for plan in status.plan_items
        )
        revision = await agent.restore_item(first.pageid, first.item_id, source)
        restored = next(
            item for item in agent.read_status().renderboard.items if item.item_id == first.item_id
        )
        assert restored.hidden and revision > source
        assert "Scene One" in (agent.workspace_root / restored.html_path).read_text()
        record_property("latency", json.dumps(metrics))
        print(f"Agent scene replacement: {metrics}")
    finally:
        await example.close()
