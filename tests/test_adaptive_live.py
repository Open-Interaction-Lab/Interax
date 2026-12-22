from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from collections.abc import AsyncIterator
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx2
import pytest
from playwright.async_api import FrameLocator, Page, async_playwright, expect

from interax_work.config import load_config
from interax_work.harness.http import create_app
from interax_work.harness.service import SessionService
from interax_work.skill_runtime import load_skill_example

from .live_support import click_scaled_frame, live_server, prefixed_proxy

ROOT = Path(__file__).resolve().parents[1]


async def submit(page: Page, goal: str) -> None:
    await page.locator("#goal").fill(goal)
    async with page.expect_response(
        lambda response: response.request.method == "POST" and response.url.endswith("/delegations")
    ) as pending:
        await page.locator("#send").click()
    assert (await pending.value).status == 202


async def completed(page: Page) -> None:
    await expect(page.locator("#state")).to_have_text("completed", timeout=150_000)
    await expect(page.locator("#send")).to_be_enabled(timeout=150_000)


@pytest.mark.integration
@pytest.mark.parametrize("agent_type", ["streaming", "coding"])
async def test_real_generic_session_writes_then_renders_existing_document(
    tmp_path: Path, agent_type: str, record_property: Any
) -> None:
    spec = importlib.util.spec_from_file_location("interax_generic_demo", ROOT / "demo/server.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = load_config(ROOT / "interax.toml")
    service = SessionService(config, skill_root=ROOT / "skills", workspace_parent=tmp_path)
    metrics: list[dict[str, float]] = []
    errors: list[str] = []
    goals = [
        "把下面的申请书保存到 party_application_letter.md，按 Markdown 格式写文件：\n"
        "# 入党申请书\n敬爱的党组织：\n我志愿加入中国共产党。\n"
        "我愿认真学习理论知识，在学习、工作和生活中服务群众，接受组织教育和考验。\n"
        "请党组织在实践中考验我。\n此致\n敬礼！\n申请人：【姓名】\n日期：【日期】",
        "把入党申请书渲染出来",
        "6乘7是多少？用一句文字回答。",
    ]
    async with live_server(create_app(service)) as backend:
        async with live_server(module.create_demo(backend)) as frontend:
            async with prefixed_proxy(frontend, "/workspace/vscode_proxy/8080") as address:
                async with async_playwright() as playwright:
                    launch: dict[str, Any] = {"headless": True}
                    if os.environ.get("INTERAX_CHROMIUM"):
                        launch["executable_path"] = os.environ["INTERAX_CHROMIUM"]
                    browser = await playwright.chromium.launch(**launch)
                    page = await browser.new_page(viewport={"width": 1440, "height": 1050})
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    try:
                        await page.goto(f"{address}/")
                        await expect(page.locator("#connection")).to_contain_text("后端在线")
                        await page.select_option("#skill", "")
                        await page.select_option("#agent-type", agent_type)
                        await page.locator("#create").click()
                        await expect(page.locator("#send")).to_be_enabled()
                        identity = await page.locator("#identity").inner_text()
                        root = next(tmp_path.glob("interax-agent-*"))
                        initial = await service.status(identity)
                        assert not initial.renderboard.enabled
                        status = initial
                        plans = list(initial.plan_items)
                        source = ""
                        for index, goal in enumerate(goals):
                            before = await service.status(identity)
                            started = perf_counter()
                            await submit(page, goal)
                            timing = {"accepted": perf_counter() - started}
                            while perf_counter() - started < 150:
                                status = await service.status(identity)
                                request = status.request_history[-1]
                                plans = [
                                    entry
                                    for entry in status.plan_items
                                    if entry.request_id == request.request_id
                                ]
                                if plans:
                                    timing.setdefault("first_plan", perf_counter() - started)
                                if index == 1 and status.renderboard.items:
                                    timing.setdefault("first_placeholder", perf_counter() - started)
                                    board_page = status.renderboard.pages[0]
                                    assert (
                                        await service.render_file(identity, board_page.html_path)
                                    ).is_file()
                                    if (
                                        await page.frame_locator("#canvas")
                                        .locator("iframe[data-item-id]")
                                        .count()
                                    ):
                                        timing.setdefault("first_visible", perf_counter() - started)
                                if any(entry.status == "done" for entry in plans):
                                    timing.setdefault("first_result", perf_counter() - started)
                                if request.state in {"completed", "failed", "cancelled"}:
                                    break
                                await asyncio.sleep(0.025)
                            timing["total"] = perf_counter() - started
                            metrics.append(timing)
                            assert status.run_state == "completed", status.run_error
                            await completed(page)
                            assert timing["first_plan"] < 8
                            assert timing["accepted"] < 2
                            if index == 0:
                                assert not status.renderboard.enabled
                                assert all(entry.renderboard_operation is None for entry in plans)
                                assert not (root / "renderboard").exists()
                                source = (root / "party_application_letter.md").read_text()
                                assert "请党组织在实践中考验我" in source
                            elif index == 1:
                                assert status.renderboard.enabled and status.renderboard.items
                                assert any(entry.renderboard_operation for entry in plans)
                                assert timing["first_placeholder"] < timing["total"]
                                assert timing["first_visible"] < timing["total"]
                                expected_text = (
                                    "入党申请书",
                                    "我志愿加入中国共产党",
                                    "请党组织在实践中考验我",
                                    "【姓名】",
                                )
                                frames: list[FrameLocator] = []
                                for entry in status.renderboard.items:
                                    if not entry.hidden and not entry.deleted:
                                        iframe = page.frame_locator("#canvas").locator(
                                            f'iframe[data-item-id="{entry.item_id}"]'
                                        )
                                        await expect(iframe).to_have_attribute(
                                            "data-item-revision", str(entry.active_revision)
                                        )
                                        frame = page.frame_locator("#canvas").frame_locator(
                                            f'iframe[data-item-id="{entry.item_id}"]'
                                        )
                                        await expect(frame.locator("body")).to_be_visible()
                                        frames.append(frame)
                                deadline = perf_counter() + 5
                                while True:
                                    texts = [
                                        await frame.locator("body").inner_text() for frame in frames
                                    ]
                                    rendered_text = " ".join(texts)
                                    if all(text in rendered_text for text in expected_text):
                                        break
                                    if perf_counter() >= deadline:
                                        break
                                    await asyncio.sleep(0.025)
                                for expected in expected_text:
                                    assert expected in rendered_text
                            else:
                                assert status.renderboard == before.renderboard
                                assert all(entry.renderboard_operation is None for entry in plans)
                                await expect(page.locator("#answer")).to_contain_text("42")
                                assert (root / "party_application_letter.md").read_text() == source
                        assert not errors, errors
                    finally:
                        await browser.close()
    reopened = SessionService(config, skill_root=ROOT / "skills", workspace_parent=tmp_path)
    try:
        assert (await reopened.status(identity)).renderboard == status.renderboard
    finally:
        await reopened.close()
    record_property("latency", json.dumps({"agent_type": agent_type, "requests": metrics}))
    print(f"Generic document→render→answer {agent_type}: {metrics}")


class ObservedStream(httpx2.AsyncByteStream):
    def __init__(self, source: httpx2.AsyncByteStream, record: dict[str, Any]) -> None:
        self.source = source
        self.record = record

    async def __aiter__(self) -> AsyncIterator[bytes]:
        buffered = b""
        async for chunk in self.source:
            buffered += chunk
            while b"\n" in buffered:
                line, buffered = buffered.split(b"\n", 1)
                if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                    payload: dict[str, Any] = json.loads(line[5:])
                    for choice in payload.get("choices", []):
                        self.record["reasoning_chars"] += len(
                            choice.get("delta", {}).get("reasoning_content") or ""
                        )
                    usage: dict[str, Any] = payload.get("usage") or {}
                    details: dict[str, Any] = usage.get("completion_tokens_details") or {}
                    if "reasoning_tokens" in details:
                        self.record["reasoning_tokens"] = details["reasoning_tokens"]
            yield chunk

    async def aclose(self) -> None:
        await self.source.aclose()


@pytest.mark.integration
async def test_real_visual_session_answers_edits_and_mixed_goals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    calls: list[dict[str, Any]] = []
    original_send = httpx2.AsyncClient.send

    async def observe(
        client: httpx2.AsyncClient, request: httpx2.Request, **kwargs: Any
    ) -> httpx2.Response:
        response = await original_send(client, request, **kwargs)
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            record = {key: body.get(key) for key in ("model", "stream", "thinking")}
            record["input_chars"] = len(json.dumps(body["messages"]))
            record["reasoning_chars"] = 0
            record["inspected_source"] = any(
                message.get("role") == "tool" for message in body["messages"]
            )
            calls.append(record)
            assert isinstance(response.stream, httpx2.AsyncByteStream)
            response.stream = ObservedStream(response.stream, record)
        return response

    monkeypatch.setattr(httpx2.AsyncClient, "send", observe)
    spec = importlib.util.spec_from_file_location("interax_adaptive_demo", ROOT / "demo/server.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = load_config(ROOT / "interax.toml")
    service = SessionService(
        config,
        skill_root=ROOT / "skills",
        workspace_parent=tmp_path,
    )
    metrics: list[dict[str, Any]] = []
    errors: list[str] = []
    goals = [
        "创建一个计数器，恰好一个 Item，id 为 counter。初始值0，数值元素用 id=count。"
        "两个按钮“加一”和“重置”，每次加1，重置到0。使用中文，完整交互放在这个 Item 内。",
        "这个 session 使用的 skill 名称是什么？只需要一句中文文字回答。",
        "请读取 counter 的实际 HTML 源码，用一句中文回答：计数值初始化是多少，"
        "加一按钮每次增加多少？回答写入计划摘要。",
        "将 counter 改成每次加2，按钮文字改为“加二”，保留重置和 id=count。",
        "先用一句文字回答：当前加二按钮每次增加多少？然后把 counter 的加二按钮文字"
        "改为“增加2”，保留当前加2行为和重置、id=count。文字回答放在独立的计划摘要。",
    ]
    async with live_server(create_app(service)) as backend:
        async with live_server(module.create_demo(backend)) as frontend:
            async with prefixed_proxy(frontend, "/workspace/vscode_proxy/8080") as address:
                async with async_playwright() as playwright:
                    launch: dict[str, Any] = {"headless": True}
                    if os.environ.get("INTERAX_CHROMIUM"):
                        launch["executable_path"] = os.environ["INTERAX_CHROMIUM"]
                    browser = await playwright.chromium.launch(**launch)
                    page = await browser.new_page(viewport={"width": 1440, "height": 1050})
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    try:
                        await page.goto(f"{address}/")
                        await expect(page.locator("#connection")).to_contain_text("后端在线")
                        await page.select_option("#skill", "mini-game")
                        await page.locator("#create").click()
                        await expect(page.locator("#send")).to_be_enabled()
                        identity = await page.locator("#identity").inner_text()
                        status = await service.status(identity)
                        plans = list(status.plan_items)
                        for index, goal in enumerate(goals):
                            before = await service.status(identity)
                            first_call = len(calls)
                            started = perf_counter()
                            await submit(page, goal)
                            timing: dict[str, Any] = {"accepted": perf_counter() - started}
                            while perf_counter() - started < 120:
                                status = await service.status(identity)
                                request = status.request_history[-1]
                                plans = [
                                    entry
                                    for entry in status.plan_items
                                    if entry.request_id == request.request_id
                                ]
                                if plans:
                                    timing.setdefault("first_plan", perf_counter() - started)
                                if any(entry.status == "done" for entry in plans):
                                    timing.setdefault("first_result", perf_counter() - started)
                                if request.state in {"completed", "failed", "cancelled"}:
                                    break
                                await asyncio.sleep(0.025)
                            assert status.run_state == "completed", status.run_error
                            await completed(page)
                            timing["total"] = perf_counter() - started
                            timing["calls"] = len(calls) - first_call
                            metrics.append(timing)
                            assert timing["first_plan"] < 8
                            assert timing["accepted"] < 2
                            component = page.frame_locator("#canvas").frame_locator(
                                'iframe[data-item-id="counter"]'
                            )
                            if index in {1, 2}:
                                assert all(entry.renderboard_operation is None for entry in plans)
                                assert status.renderboard == before.renderboard
                                await expect(component.locator("#count")).to_have_text("1")
                                answer = page.locator("#answer")
                                await expect(answer).to_be_visible()
                                if index == 1:
                                    await expect(answer).to_contain_text("mini-game")
                                    assert timing["calls"] == 1
                                else:
                                    assert any(
                                        call["inspected_source"] for call in calls[first_call:]
                                    )
                                    await expect(answer).to_contain_text("0")
                                    await expect(answer).to_contain_text("1")
                            else:
                                label = {0: "加一", 3: "加二", 4: "增加2"}[index]
                                await expect(
                                    component.get_by_role("button", name=label)
                                ).to_be_visible()
                                await click_scaled_frame(
                                    page, component.get_by_role("button", name=label)
                                )
                                await expect(component.locator("#count")).to_have_text(
                                    "1" if index == 0 else "2"
                                )
                            if index == 4:
                                assert any(entry.renderboard_operation for entry in plans)
                                assert any(entry.renderboard_operation is None for entry in plans)
                                await expect(page.locator("#answer")).to_contain_text("2")
                        assert not errors, errors
                    finally:
                        await browser.close()
    reopened = SessionService(
        config,
        skill_root=ROOT / "skills",
        workspace_parent=tmp_path,
    )
    try:
        restored = await reopened.status(identity)
        assert restored.plan_items == status.plan_items
        assert restored.renderboard == status.renderboard
    finally:
        await reopened.close()
    assert calls and all(call["stream"] for call in calls)
    assert all(call["thinking"] == {"type": "disabled"} for call in calls)
    assert all(call["reasoning_chars"] == 0 for call in calls)
    assert all(call.get("reasoning_tokens", 0) == 0 for call in calls)
    record_property("latency", json.dumps(metrics))
    record_property("wire", json.dumps(calls))
    print(f"Adaptive Session latency: {metrics}; DeepSeek wire: {calls}")


@pytest.mark.integration
@pytest.mark.parametrize("skill", ["animation", "mini-game", "live-slides"])
async def test_real_builtin_skill_answers_preserve_board(tmp_path: Path, skill: str) -> None:
    example = load_skill_example(
        ROOT / "skills", skill, load_config(ROOT / "interax.toml"), workspace_parent=tmp_path
    )
    agent = example.initialize()
    before = agent.read_status().renderboard
    started = perf_counter()
    try:
        async for _ in example.delegate(
            "这个 session 的 skill 名称是什么？只需要一句中文文字回答。"
        ):
            pass
        status = agent.read_status()
        assert status.run_state == "completed", status.run_error
        assert status.renderboard == before
        answer = " ".join(entry.abstract for entry in status.plan_items)
        assert skill.casefold() in answer.casefold()
        assert all(entry.renderboard_operation is None for entry in status.plan_items)
        assert perf_counter() - started < 8
    finally:
        await example.close()
