from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx2
import pytest
import uvicorn
from playwright.async_api import async_playwright, expect

from interax_work.config import load_config
from interax_work.harness.http import create_app
from interax_work.harness.service import SessionService
from interax_work.skill_runtime import load_skill_example
from interax_work.status import parse_status

from .live_support import live_server

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
async def test_deepseek_natural_platform_jumper(tmp_path: Path, record_property: Any) -> None:
    service = SessionService(
        load_config(ROOT / "interax.toml"), skill_root=ROOT / "skills", workspace_parent=tmp_path
    )
    async with live_server(create_app(service)) as address:
        client = httpx2.AsyncClient(base_url=address, timeout=180)
        async with client:
            created = await client.post("/v1/sessions", json={"skill": "mini-game"})
            assert created.status_code == 201, created.text
            descriptor = created.json()
            started = perf_counter()
            delegated = await client.post(
                f"/v1/sessions/{descriptor['sessionId']}/delegations",
                json={"goal": "做一个跳跳乐"},
            )
            assert delegated.status_code == 202
            metrics = {"accepted": perf_counter() - started}
            response = await client.get(descriptor["statusUrl"])
            snapshot = parse_status(response.text)
            observed: set[tuple[int, str, int]] = set()
            visible: list[Any] = []
            while perf_counter() - started < 150:
                response = await client.get(descriptor["statusUrl"])
                snapshot = parse_status(response.text)
                elapsed = perf_counter() - started
                if snapshot.plan_items:
                    metrics.setdefault("first_plan", elapsed)
                visible = [
                    item
                    for item in snapshot.items
                    if item.kind == "renderboard/item" and not item.deleted
                ]
                if any(
                    next(
                        (
                            revision.content
                            for revision in item.revisions
                            if revision.revision == item.active_revision
                        ),
                        None,
                    )
                    for item in visible
                ):
                    metrics.setdefault("first_visual", elapsed)
                for item in visible:
                    revision = next(
                        (
                            entry
                            for entry in item.revisions
                            if entry.revision == item.active_revision
                        ),
                        None,
                    )
                    if revision is None or revision.content is None:
                        continue
                    if item.pageid is None:
                        continue
                    identity = (item.pageid, item.id, item.active_revision)
                    if "<canvas" in revision.content.lower() and identity not in observed:
                        observed.add(identity)
                        metrics.setdefault("first_arena", perf_counter() - started)
                if snapshot.requests and snapshot.requests[-1].state in {
                    "completed",
                    "failed",
                    "cancelled",
                }:
                    break
                await asyncio.sleep(0.05)
            metrics["total"] = perf_counter() - started
            record_property("latency", json.dumps(metrics))
            print(f"Natural platform jumper: {metrics}; workspace={tmp_path}")
            assert snapshot.run_state == "completed", response.text
            assert all(plan.status == "done" for plan in snapshot.plan_items)
            assert visible
            assert metrics["accepted"] < 2
            assert metrics["first_plan"] < 8
            assert metrics["first_visual"] < metrics["total"]
            assert metrics["first_arena"] < metrics["total"]
            target = next(page for page in snapshot.renderboard.pages if page.status == "active")
            assert target.canvas is not None
            for item in visible:
                if item.pageid == target.pageid and not item.deleted:
                    assert item.bounds is not None
                    assert item.bounds.y + item.bounds.height <= (
                        target.canvas.height - target.canvas.padding
                    )
            async with async_playwright() as playwright:
                launch: dict[str, Any] = {"headless": True}
                if os.environ.get("INTERAX_CHROMIUM"):
                    launch["executable_path"] = os.environ["INTERAX_CHROMIUM"]
                browser = await playwright.chromium.launch(**launch)
                try:
                    page = await browser.new_page(
                        viewport={"width": target.canvas.width, "height": target.canvas.height}
                    )
                    errors: list[str] = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    await page.add_init_script(
                        "window.gameEvents=[]; addEventListener('message', event => {"
                        "if(event.data?.type==='interax-component-event') "
                        "window.gameEvents.push(event.data); });"
                    )
                    await page.goto(
                        f"{address}/v1/sessions/{descriptor['sessionId']}/files/{target.html_path}"
                    )
                    await page.wait_for_load_state("networkidle")
                    await page.screenshot(path=str(tmp_path / "jump-game.png"))
                    frames = page.frames[1:]
                    arena = None
                    for frame in frames:
                        if await frame.locator("canvas").count():
                            arena = frame
                            break
                    assert arena is not None
                    canvas = arena.locator("canvas").first
                    await expect(canvas).to_be_visible()
                    await page.wait_for_function(
                        "() => gameEvents.some(event => event.topic==='score:update' && "
                        "event.payload.score===0)"
                    )
                    start = arena.get_by_role(
                        "button", name=re.compile(r"开始游戏|开始挑战|开始|Start|Play", re.I)
                    )
                    if await start.count() and await start.first.is_visible():
                        await start.first.click()
                    await arena.locator("body").click(position={"x": 600, "y": 300})
                    before = await canvas.screenshot()
                    await page.evaluate("window.gameEvents=[]")
                    await page.keyboard.down("ArrowRight")
                    await page.keyboard.press("Space")
                    try:
                        await page.wait_for_timeout(800)
                        assert await canvas.screenshot() != before
                    finally:
                        await page.keyboard.up("ArrowRight")
                    controls, direction_button = arena, arena.locator('[data-control="left"]').first
                    assert await direction_button.count()
                    await page.evaluate("window.gameEvents=[]")
                    before_control = await canvas.screenshot()
                    await direction_button.hover()
                    await page.mouse.down()
                    try:
                        await page.wait_for_timeout(250)
                        assert await canvas.screenshot() != before_control
                    finally:
                        await page.mouse.up()
                    restart = controls.locator('[data-control="restart"]')
                    await expect(restart.first).to_be_visible()
                    await page.evaluate("window.gameEvents=[]")
                    await restart.first.click()
                    await page.wait_for_function(
                        "() => gameEvents.some(event => event.topic==='score:update' && "
                        "event.payload.score===0)"
                    )
                    await page.screenshot(path=str(tmp_path / "jump-game-restarted.png"))
                    assert errors == []
                finally:
                    await browser.close()


@pytest.mark.integration
async def test_deepseek_decomposes_two_teaching_subjects_incrementally(
    tmp_path: Path, record_property: Any
) -> None:
    example = load_skill_example(
        ROOT / "skills",
        "animation",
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
            "Teach projectile motion and Newton's second law as separate interactive lessons. "
            "Show a diagram, the governing formula, and a concise explanation for each topic."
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
        (
            "mini-game",
            "Create one small runnable HTML click game. A Star button increases a visible score "
            "initially zero. Use inline JavaScript and one Item.",
        ),
        (
            "animation",
            "Create one small HTML Item containing an animated bouncing ball using inline CSS "
            "keyframes. Use CSS animation for this request.",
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
                    if skill == "mini-game":
                        label = "Star"
                        component = None
                        for frame in page.frames[1:]:
                            button = frame.get_by_role(
                                "button", name=re.compile(rf"\b{label}\b", re.I)
                            )
                            if await button.count():
                                component = frame
                                break
                        assert component is not None, (
                            f"{skill} produced no Item with a {label} button"
                        )
                        await expect(component.locator("body")).to_contain_text("0")
                        await component.get_by_role(
                            "button", name=re.compile(rf"\b{label}\b", re.I)
                        ).click()
                        await expect(component.locator("body")).to_contain_text("1")
                    elif skill == "animation":
                        running = [
                            await frame.evaluate(
                                "document.getAnimations().some(animation => "
                                "animation.playState === 'running')"
                            )
                            for frame in page.frames[1:]
                        ]
                        assert any(running)
                    else:
                        solar_found = False
                        for frame in page.frames[1:]:
                            if await frame.get_by_text(re.compile("Solar", re.I)).count():
                                solar_found = True
                                break
                        assert solar_found, "live-slides produced no visible Solar content"
                    assert errors == []
                finally:
                    await browser.close()
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 15)
        sock.close()
