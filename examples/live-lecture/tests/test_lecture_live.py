from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx2
import pytest
from playwright.async_api import async_playwright, expect

from interax_work.config import load_config
from interax_work.harness.http import create_app
from interax_work.harness.service import SessionService
from interax_work.status import parse_status
from tests.live_support import live_server

ROOT = Path(__file__).resolve().parents[3]
APP_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = re.compile(r'<script type="application/json" id="lecture-script">(.*?)</script>', re.S)
SPEECH_CHARS_PER_SECOND = 4.5


def spoken_steps(snapshot: Any) -> list[tuple[int, str]]:
    """(pageid, narration) for every finished slide, in Page order."""
    steps: list[tuple[int, str]] = []
    pages = sorted(
        (page for page in snapshot.renderboard.pages if page.status == "active"),
        key=lambda page: (page.index, page.pageid),
    )
    for page in pages:
        slide = next(
            (
                item
                for item in snapshot.items
                if item.pageid == page.pageid and item.contract_kind == "slide" and not item.deleted
            ),
            None,
        )
        if slide is None:
            continue
        content = next(
            (
                revision.content
                for revision in slide.revisions
                if revision.revision == slide.active_revision
            ),
            None,
        )
        match = SCRIPT.search(content or "")
        if match is None:
            continue
        steps.extend(
            (page.pageid, step["say"])
            for step in json.loads(match.group(1))["steps"]
            if step["say"]
        )
    return steps


@pytest.mark.integration
async def test_live_lecture_opens_fast_and_stays_ahead_of_the_voice(
    tmp_path: Path, record_property: Any
) -> None:
    """The title page is audible within seconds and no later page keeps the voice waiting."""
    service = SessionService(
        load_config(ROOT / "interax.toml"),
        skill_root=APP_ROOT / "skills",
        workspace_parent=tmp_path,
    )
    ready_at: dict[int, float] = {}
    async with live_server(create_app(service)) as address:
        async with httpx2.AsyncClient(base_url=address, timeout=240) as client:
            created = await client.post("/v1/sessions", json={"skill": "live-lecture"})
            assert created.status_code == 201, created.text
            descriptor = created.json()
            started = perf_counter()
            delegated = await client.post(
                f"/v1/sessions/{descriptor['sessionId']}/delegations",
                json={"goal": "我是成年人，只是好奇，没有基础，直接给我讲讲为什么会有四季"},
            )
            assert delegated.status_code == 202, delegated.text
            first_step_at: float | None = None
            steps_before_terminal = 0
            snapshot = parse_status((await client.get(descriptor["statusUrl"])).text)
            while perf_counter() - started < 180:
                snapshot = parse_status((await client.get(descriptor["statusUrl"])).text)
                now = perf_counter() - started
                steps = spoken_steps(snapshot)
                for pageid, _ in steps:
                    ready_at.setdefault(pageid, now)
                if steps and first_step_at is None:
                    first_step_at = now
                if snapshot.requests[-1].state in {"completed", "failed", "cancelled"}:
                    break
                steps_before_terminal = len(steps)
                await asyncio.sleep(0.05)

    assert snapshot.run_state == "completed", snapshot.requests[-1].error
    steps = spoken_steps(snapshot)
    pages = list(dict.fromkeys(pageid for pageid, _ in steps))
    assert first_step_at is not None and first_step_at < 5
    assert steps_before_terminal > 0
    assert 4 <= len(pages) <= 12
    assert all(2 <= len(say) <= 160 for _, say in steps)
    assert any(item.contract_kind == "figure" and not item.deleted for item in snapshot.items)

    # Play the lecture back at speaking pace: a page must be ready when the voice reaches it.
    clock = first_step_at
    waits: dict[int, float] = {}
    for pageid, say in steps:
        waits.setdefault(pageid, max(0.0, ready_at[pageid] - clock))
        clock = max(clock, ready_at[pageid]) + len(say) / SPEECH_CHARS_PER_SECOND
    assert max(waits.values()) < 1.0, waits
    record_property(
        "lecture_latency",
        json.dumps(
            {
                "first_step": round(first_step_at, 2),
                "pages_ready": {page: round(value, 2) for page, value in ready_at.items()},
                "voice_waits": {page: round(value, 2) for page, value in waits.items()},
                "spoken_seconds": round(clock - first_step_at, 1),
            }
        ),
    )


@pytest.mark.integration
async def test_live_lecture_preview_reveals_each_step_as_it_is_narrated(tmp_path: Path) -> None:
    """In the workbench the page follows the narration and manual browsing shows everything."""
    from demo.server import create_demo

    service = SessionService(
        load_config(ROOT / "interax.toml"),
        skill_root=APP_ROOT / "skills",
        workspace_parent=tmp_path,
    )
    errors: list[str] = []
    async with live_server(create_app(service)) as backend:
        async with live_server(create_demo(backend)) as frontend:
            async with async_playwright() as playwright:
                launch: dict[str, Any] = {"headless": True}
                if os.environ.get("INTERAX_CHROMIUM"):
                    launch["executable_path"] = os.environ["INTERAX_CHROMIUM"]
                browser = await playwright.chromium.launch(**launch)
                page = await browser.new_page(viewport={"width": 1440, "height": 1050})
                page.on("pageerror", lambda error: errors.append(str(error)))
                try:
                    await page.goto(f"{frontend}/")
                    await expect(page.locator("#connection")).to_contain_text("后端在线")
                    await page.select_option("#skill", "live-lecture")
                    await page.locator("#create").click()
                    await expect(page.locator("#send")).to_be_enabled(timeout=20_000)
                    await page.fill(
                        "#goal",
                        "我是高中生，学过百分数。用三页讲清楚什么是复利，第二页用分步的方式",
                    )
                    await page.locator("#send").click()
                    await expect(page.locator("#lecture")).to_be_visible(timeout=30_000)
                    await expect(page.locator("#state")).to_contain_text(
                        "completed", timeout=120_000
                    )
                    await page.uncheck("#lecture-voice")
                    slide = page.frame_locator("#canvas").frame_locator(
                        'iframe[data-item-id="slide"]'
                    )

                    await page.locator("#lecture-play").click()
                    await expect(page.locator("#pages")).to_have_value("0")
                    await expect(page.locator("#lecture-caption")).not_to_be_empty()
                    opening = await page.locator("#lecture-caption").inner_text()

                    # Step forward until a page with several reveal steps is on screen.
                    for _ in range(12):
                        await page.locator("#lecture-forward").click()
                        if await slide.locator("[data-step]").count() >= 3:
                            break
                    assert await slide.locator("[data-step]").count() >= 3
                    await expect(slide.locator(".is-hidden")).not_to_have_count(0)
                    assert await page.locator("#lecture-caption").inner_text() != opening
                    assert await page.input_value("#pages") != "0"

                    await page.locator("#previous").click()
                    await expect(page.locator("#lecture-play")).to_contain_text("讲课")
                    await expect(slide.locator(".is-hidden")).to_have_count(0)
                finally:
                    await browser.close()
    assert errors == []


@pytest.mark.integration
async def test_live_lecture_asks_who_the_learner_is_then_teaches_to_them(tmp_path: Path) -> None:
    """A bare request is met with questions; the reply starts a lecture fitted to the learner."""
    service = SessionService(
        load_config(ROOT / "interax.toml"),
        skill_root=APP_ROOT / "skills",
        workspace_parent=tmp_path,
    )

    async def delegate(client: httpx2.AsyncClient, descriptor: dict[str, Any], goal: str) -> Any:
        accepted = await client.post(
            f"/v1/sessions/{descriptor['sessionId']}/delegations", json={"goal": goal}
        )
        assert accepted.status_code == 202, accepted.text
        started = perf_counter()
        while perf_counter() - started < 180:
            snapshot = parse_status((await client.get(descriptor["statusUrl"])).text)
            if snapshot.requests[-1].state in {"completed", "failed", "cancelled"}:
                return snapshot
            await asyncio.sleep(0.1)
        raise AssertionError("the delegation did not finish")

    async with live_server(create_app(service)) as address:
        async with httpx2.AsyncClient(base_url=address, timeout=240) as client:
            created = await client.post("/v1/sessions", json={"skill": "live-lecture"})
            descriptor = created.json()
            asked = await delegate(client, descriptor, "给我讲讲牛顿第二定律")
            taught = await delegate(
                client, descriptor, "我高一，学过力和加速度的概念，正在学这一章"
            )

    assert asked.run_state == "completed", asked.requests[-1].error
    question = asked.requests[-1].answer or ""
    assert len(question) >= 10 and not spoken_steps(asked)
    assert taught.run_state == "completed", taught.requests[-1].error
    assert len({pageid for pageid, _ in spoken_steps(taught)}) >= 5
    opening = next(
        item for item in taught.items if item.contract_kind == "slide" and not item.deleted
    )
    content = next(
        revision.content
        for revision in opening.revisions
        if revision.revision == opening.active_revision
    )
    match = SCRIPT.search(content or "")
    assert match is not None
    learner = json.loads(match.group(1))["learner"]
    assert learner["style"] in {"framework", "theory"} and learner["audience"]
