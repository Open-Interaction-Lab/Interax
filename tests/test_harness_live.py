from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx2
import pytest
import uvicorn
from playwright.async_api import async_playwright

from interax_work.config import load_config
from interax_work.harness.http import create_app
from interax_work.harness.service import SessionService
from interax_work.skill_runtime import load_skill_example
from interax_work.status import parse_status

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
async def test_deepseek_decomposes_two_teaching_subjects_incrementally(
    tmp_path: Path, record_property: Any
) -> None:
    example = load_skill_example(
        ROOT / "skills",
        "live-slides",
        load_config(ROOT / "interax.toml"),
        workspace_parent=tmp_path,
    )
    agent = example.initialize()
    started = perf_counter()
    finished_components: list[float] = []
    first_plan = None

    async def consume() -> None:
        nonlocal first_plan
        async for event in example.delegate(
            "Create two separate interactive slides, one about projectile motion and one about "
            "Newton's second law. Show a diagram, the governing formula, and a concise explanation "
            "for each topic."
        ):
            elapsed = perf_counter() - started
            if event.type == "plan_added" and first_plan is None:
                first_plan = elapsed
            if event.type == "plan_done":
                finished_components.append(elapsed)

    try:
        await asyncio.wait_for(consume(), 180)
        total = perf_counter() - started
        document = agent.read_status()
        active_pages = [page for page in document.renderboard.pages if page.status == "active"]
        active_items = [
            item for item in document.renderboard.items if not item.deleted and not item.hidden
        ]
        record_property(
            "component_latency",
            json.dumps(
                {
                    "first_plan": first_plan,
                    "first_complete": finished_components[0] if finished_components else None,
                    "completed_updates": len(finished_components),
                    "total": total,
                }
            ),
        )
        assert document.run_state == "completed", document.run_error
        assert len(active_pages) >= 2
        assert len(active_items) >= 2
        assert all(
            sum(item.pageid == page.pageid for item in active_items)
            <= (page.canvas.max_items if page.canvas and page.canvas.max_items else 10)
            for page in active_pages
        )
        assert all(item.bounds is not None for item in active_items)
        assert all(
            plan.renderboard_operation is not None
            and plan.renderboard_operation.item_id is not None
            for plan in document.plan_items
        )
        assert first_plan is not None and first_plan < 8
        assert len(finished_components) >= len(active_pages)
        assert finished_components[0] < total
        assert finished_components[-1] - finished_components[0] >= 0.05
    finally:
        await example.close()


@pytest.mark.integration
async def test_deepseek_starts_work_during_multi_item_planning(
    tmp_path: Path, record_property: Any
) -> None:
    example = load_skill_example(
        ROOT / "skills",
        "live-slides",
        load_config(ROOT / "interax.toml"),
        workspace_parent=tmp_path,
    )
    agent = example.initialize()
    started = perf_counter()
    timings: dict[str, float] = {}
    additions = 0
    plans_at_start = 0

    async def consume() -> None:
        nonlocal additions, plans_at_start
        async for event in example.delegate(
            "Build six separately editable compact HTML Items on the existing Page, one Item "
            "per planet: Mercury, Venus, Earth, Mars, Jupiter, Saturn. Each shows its planet "
            "name and one short factual sentence. Plan and deliver each independently with a "
            "unique Item ID. Keep each final Item under 300 characters."
        ):
            elapsed = perf_counter() - started
            if event.type == "plan_added":
                additions += 1
                assert len(event.data["ids"]) == 1
                timings.setdefault("first_plan", elapsed)
            if event.type == "plan_started" and "first_start" not in timings:
                timings["first_start"] = elapsed
                plans_at_start = len(agent.read_status().plan_items)
            if event.type == "planning_finished":
                timings["planning_finished"] = elapsed
            if event.type == "plan_done":
                timings.setdefault("first_result", elapsed)
        timings["total"] = perf_counter() - started

    try:
        await asyncio.wait_for(consume(), 150)
        status = agent.read_status()
        record_property("latency", json.dumps(timings))
        print(f"DeepSeek planning pipeline: {timings}, plans_at_start={plans_at_start}")
        assert status.run_state == "completed", status.run_error
        assert additions == 6
        assert timings["first_plan"] < 8
        assert timings["first_start"] < timings["planning_finished"]
        assert timings["first_start"] - timings["first_plan"] < 0.5
        assert plans_at_start < additions
        assert timings["first_result"] < timings["total"]
        html = (agent.workspace_root / status.renderboard.pages[0].html_path).read_text()
        for planet in ("Mercury", "Venus", "Earth", "Mars", "Jupiter", "Saturn"):
            assert planet.lower() in html.lower()
        assert len(status.renderboard.items) == 6
    finally:
        await example.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    "skill,goal",
    [
        (
            "live-slides",
            "Create two concise slides about the solar system. First create the title slide, "
            "then a second page about Earth. Keep every Item under 600 characters.",
        ),
    ],
)
async def test_skill_http_deepseek_quality_and_latency(
    skill: str, goal: str, tmp_path: Path, record_property: Any
) -> None:
    skill_root = tmp_path / "skills"
    skill_source = ROOT / "skills" / skill
    shutil.copytree(skill_source, skill_root / skill)
    visual_path = skill_root / skill / "visual.json"
    visual = json.loads(visual_path.read_text())
    service = SessionService(
        load_config(ROOT / "interax.toml"), skill_root=skill_root, workspace_parent=tmp_path
    )
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(service), log_level="error", lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        for _ in range(200):
            if server.started:
                break
            await asyncio.sleep(0.01)
        client = httpx2.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=180)
        async with client:
            created = await client.post("/v1/sessions", json={"skill": skill})
            assert created.status_code == 201, created.text
            descriptor = created.json()
            initial = parse_status((await client.get(descriptor["statusUrl"])).text)
            snapshot = initial
            assert not any(item.kind == "renderboard/item" for item in initial.items)
            started = perf_counter()
            delegated = await client.post(
                f"/v1/sessions/{descriptor['sessionId']}/delegations", json={"goal": goal}
            )
            assert delegated.status_code == 202
            accepted = perf_counter() - started
            first_progress = None
            first_visual = None
            component_updates: list[float] = []
            observed: set[str] = set()
            first_plan = None
            visual_before_terminal = False
            placeholder_before_terminal = False
            status_bytes = 0
            items: list[Any] = []
            while perf_counter() - started < 150:
                response = await client.get(descriptor["statusUrl"])
                snapshot = parse_status(response.text)
                status_bytes = len(response.content)
                elapsed = perf_counter() - started
                if snapshot.active_request_id and snapshot.process_state in {
                    "planning",
                    "processing",
                }:
                    first_progress = first_progress or elapsed
                component_key = json.dumps(
                    [
                        snapshot.process_state,
                        [(plan.id, plan.status) for plan in snapshot.plan_items],
                        [
                            (item.id, item.active_revision)
                            for item in snapshot.items
                            if item.kind == "renderboard/item"
                        ],
                    ]
                )
                if component_key not in observed:
                    observed.add(component_key)
                    component_updates.append(elapsed)
                if snapshot.plan_items and first_plan is None:
                    first_plan = elapsed
                assert all(
                    key not in response.text
                    for key in ('"progress":', '"instruction":', '"result":', '"project_tree":')
                )
                items = [
                    item
                    for item in snapshot.items
                    if item.kind == "renderboard/item" and not item.deleted
                ]
                if items and snapshot.process_state in {"planning", "processing"}:
                    placeholder_before_terminal = True
                    if any(not item.abstract.startswith("Preparing") for item in items):
                        visual_before_terminal = True
                if (
                    any(
                        next(
                            (
                                revision.content
                                for revision in item.revisions
                                if revision.revision == item.active_revision
                            ),
                            None,
                        )
                        and not item.abstract.startswith("Preparing")
                        for item in items
                    )
                    and first_visual is None
                ):
                    first_visual = elapsed
                    ready = next(
                        (item for item in items if not item.abstract.startswith("Preparing")),
                        items[0],
                    )
                    revision = next(
                        (
                            revision
                            for revision in ready.revisions
                            if revision.revision == ready.active_revision
                        ),
                        None,
                    )
                    assert revision is not None and revision.content is not None
                    assert len(revision.content) > 20
                if snapshot.requests and snapshot.requests[-1].state in {
                    "completed",
                    "failed",
                }:
                    break
                await asyncio.sleep(0.05)
            duration = perf_counter() - started
            metrics = {
                "skill": skill,
                "acceptance": accepted,
                "first_progress": first_progress,
                "first_visual": first_visual,
                "duration": duration,
                "first_plan": first_plan,
                "component_updates": len(component_updates),
                "component_span": component_updates[-1] - component_updates[0],
                "status_bytes": status_bytes,
                "visual_before_terminal": visual_before_terminal,
                "placeholder_before_terminal": placeholder_before_terminal,
            }
            record_property("latency", json.dumps(metrics))
            print(json.dumps(metrics))
            assert snapshot.process_state == "completed", snapshot.model_dump_json()
            assert first_progress is not None and first_progress < 8, metrics
            assert accepted < 2, metrics
            assert first_plan is not None and first_plan < 8, metrics
            assert len(component_updates) >= 3, metrics
            assert component_updates[-1] - component_updates[0] >= 0.05, metrics
            assert first_visual is not None and first_visual < duration, metrics
            assert placeholder_before_terminal, metrics
            assert items
            if skill == "live-slides":
                assert visual_before_terminal, metrics
                assert (
                    len([page for page in snapshot.renderboard.pages if page.status == "active"])
                    >= 2
                )
            async with async_playwright() as playwright:
                launch: dict[str, Any] = {"headless": True}
                if os.environ.get("INTERAX_CHROMIUM"):
                    launch["executable_path"] = os.environ["INTERAX_CHROMIUM"]
                browser = await playwright.chromium.launch(**launch)
                try:
                    page = await browser.new_page()
                    errors: list[str] = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    target = next(
                        entry for entry in snapshot.renderboard.pages if entry.status == "active"
                    )
                    assert target.canvas is not None
                    await page.set_viewport_size(
                        {"width": target.canvas.width, "height": target.canvas.height}
                    )
                    await page.goto(
                        f"http://127.0.0.1:{port}/v1/sessions/"
                        f"{descriptor['sessionId']}/files/{target.html_path}"
                    )
                    assert target.canvas.width == visual["canvas"]["width"]
                    assert target.canvas.height == visual["canvas"]["height"]
                    assert await page.evaluate("innerWidth") == target.canvas.width
                    assert await page.evaluate(
                        "[document.body.clientWidth, document.body.clientHeight]"
                    ) == [target.canvas.width, target.canvas.height]
                    assert await page.evaluate(
                        "document.documentElement.scrollWidth <= innerWidth && "
                        "document.documentElement.scrollHeight <= innerHeight"
                    )
                    assert errors == []
                finally:
                    await browser.close()
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 15)
        sock.close()
