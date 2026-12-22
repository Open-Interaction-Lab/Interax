from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx2
import pytest

import interax_work.web_tools as web_tools
from interax_work.config import build_agent, build_web_runtime, load_config
from interax_work.harness.http import create_app
from interax_work.harness.service import SessionService
from interax_work.status import parse_status

from .live_support import live_server

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
def test_deepseek_native_search_and_fetch() -> None:
    config = load_config(ROOT / "interax.toml")
    provider = config.providers[config.default_provider]
    runtime = build_web_runtime(config.default_provider, provider)
    assert runtime is not None

    search = web_tools.search_web(runtime, "DeepSeek API 官方文档 Search Fetch", count=5)
    assert search["count"] >= 1
    source = next(
        result for result in search["results"] if "api-docs.deepseek.com" in str(result.get("url"))
    )
    page = web_tools.fetch_web_page(runtime, str(source["url"]), max_chars=4000)

    assert page["provider"] == "DeepSeek Fetch"
    assert page["content_chars"] > 0
    assert page["content"].strip()


@pytest.mark.integration
async def test_live_slides_searches_and_fetches_official_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    wire_calls: list[dict[str, Any]] = []
    original_post = web_tools.requests.post

    def observe_post(url: str, **kwargs: Any) -> Any:
        operation = str(url).rstrip("/").rsplit("/", 1)[-1]
        if operation in {"search", "fetch"}:
            payload = kwargs.get("json")
            wire_calls.append(
                {
                    "operation": operation,
                    "url": str(url),
                    "payload": payload if isinstance(payload, dict) else {},
                }
            )
        return original_post(url, **kwargs)

    monkeypatch.setattr(web_tools.requests, "post", observe_post)
    service = SessionService(
        load_config(ROOT / "interax.toml"), skill_root=ROOT / "skills", workspace_parent=tmp_path
    )
    async with live_server(create_app(service)) as address:
        client = httpx2.AsyncClient(base_url=address, timeout=240)
        async with client:
            created = await client.post("/v1/sessions", json={"skill": "live-slides"})
            assert created.status_code == 201, created.text
            descriptor = created.json()
            started = perf_counter()
            delegated = await client.post(
                f"/v1/sessions/{descriptor['sessionId']}/delegations",
                json={
                    "goal": (
                        "制作一张中文事实幻灯片，主题是 DeepSeek Web 工具参数。"
                        "必须先用 web_search 搜索 DeepSeek 官方 Search 与 Fetch 文档，"
                        "再用 web_fetch 打开官方页面。页面中写出 Search API 默认 count 为 10、"
                        "Fetch API URL 最大为 8192 字符，并附上实际抓取来源的 URL。"
                    )
                },
            )
            assert delegated.status_code == 202, delegated.text

            snapshot = parse_status((await client.get(descriptor["statusUrl"])).text)
            first_plan_at: float | None = None
            first_visible_at: float | None = None
            while perf_counter() - started < 180:
                snapshot = parse_status((await client.get(descriptor["statusUrl"])).text)
                terminal = snapshot.requests and snapshot.requests[-1].state in {
                    "completed",
                    "failed",
                    "cancelled",
                }
                if not terminal:
                    if snapshot.plan_items and first_plan_at is None:
                        first_plan_at = perf_counter() - started
                    if first_visible_at is None and any(
                        item.kind == "renderboard/item" and not item.deleted
                        for item in snapshot.items
                    ):
                        first_visible_at = perf_counter() - started
                if terminal:
                    break
                await asyncio.sleep(0.1)

            record_property("web_research", json.dumps(wire_calls, ensure_ascii=False))
            assert snapshot.run_state == "completed", json.dumps(wire_calls, ensure_ascii=False)
            assert first_plan_at is not None
            assert first_visible_at is not None
            assert first_plan_at < first_visible_at
            record_property(
                "web_research_latency",
                json.dumps(
                    {"first_plan": first_plan_at, "first_visible": first_visible_at},
                    ensure_ascii=False,
                ),
            )
            operations = {call["operation"] for call in wire_calls}
            assert {"search", "fetch"} <= operations
            assert any(
                "DeepSeek" in str(call["payload"].get("query", ""))
                for call in wire_calls
                if call["operation"] == "search"
            )
            assert any(
                "api-docs.deepseek.com" in str(call["payload"].get("url", ""))
                for call in wire_calls
                if call["operation"] == "fetch"
            )

            html = "\n".join(
                revision.content
                for item in snapshot.items
                if item.kind == "renderboard/item" and not item.deleted
                for revision in item.revisions
                if revision.revision == item.active_revision and revision.content
            )
            visible = re.sub(r"<style\b[^>]*>.*?</style>", " ", html, flags=re.DOTALL | re.I)
            visible = re.sub(r"<[^>]+>", " ", visible)
            text = " ".join(visible.split())
            assert "DeepSeek" in text
            assert "count" in text.lower()
            assert "10" in text
            assert "8192" in text.replace(",", "")
            assert "api-docs.deepseek.com" in html


@pytest.mark.integration
async def test_live_quick_searches_and_fetches_official_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    wire_calls: list[dict[str, Any]] = []
    original_post = web_tools.requests.post

    def observe_post(url: str, **kwargs: Any) -> Any:
        operation = str(url).rstrip("/").rsplit("/", 1)[-1]
        if operation in {"search", "fetch"}:
            payload = kwargs.get("json")
            wire_calls.append(
                {
                    "operation": operation,
                    "url": str(url),
                    "payload": payload if isinstance(payload, dict) else {},
                }
            )
        return original_post(url, **kwargs)

    monkeypatch.setattr(web_tools.requests, "post", observe_post)
    service = SessionService(
        load_config(ROOT / "interax.toml"), skill_root=ROOT / "skills", workspace_parent=tmp_path
    )
    events: list[dict[str, Any]] = []
    async with live_server(create_app(service)) as address:
        client = httpx2.AsyncClient(base_url=address, timeout=180)
        async with client:
            async with client.stream(
                "POST",
                "/v1/quick-session",
                json={
                    "goal": (
                        "Call web_search for the official DeepSeek Search and Fetch API docs, "
                        "then call web_fetch on the most relevant official page. Answer with "
                        "the Search API default count, the maximum Fetch URL length in "
                        "characters, and the fetched source URL."
                    )
                },
            ) as response:
                assert response.status_code == 200, response.text
                async for line in response.aiter_lines():
                    if line:
                        events.append(json.loads(line))

    record_property("quick_web_research", json.dumps(wire_calls, ensure_ascii=False))
    assert events[-1]["type"] == "completed", events[-1]
    tool_names = {
        str(event.get("data", {}).get("tool_name"))
        for event in events
        if event.get("type") == "tool_called"
    }
    assert {"web_search", "web_fetch"} <= tool_names
    operations = {call["operation"] for call in wire_calls}
    assert operations == {"search", "fetch"}
    output = str(events[-1]["output"])
    assert "10" in output
    assert "8192" in output.replace(",", "")
    assert "api-docs.deepseek.com" in output


@pytest.mark.integration
async def test_live_quick_adapts_research_for_a_current_person(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    wire_calls: list[dict[str, Any]] = []
    original_post = web_tools.requests.post

    def observe_post(url: str, **kwargs: Any) -> Any:
        operation = str(url).rstrip("/").rsplit("/", 1)[-1]
        if operation in {"search", "fetch"}:
            payload = kwargs.get("json")
            wire_calls.append(
                {
                    "operation": operation,
                    "url": str(url),
                    "payload": payload if isinstance(payload, dict) else {},
                }
            )
        return original_post(url, **kwargs)

    monkeypatch.setattr(web_tools.requests, "post", observe_post)
    service = SessionService(
        load_config(ROOT / "interax.toml"), skill_root=ROOT / "skills", workspace_parent=tmp_path
    )
    events: list[dict[str, Any]] = []
    async with live_server(create_app(service)) as address:
        client = httpx2.AsyncClient(base_url=address, timeout=180)
        async with client:
            async with client.stream(
                "POST",
                "/v1/quick-session",
                json={
                    "goal": (
                        "请查证 DeepSeek 现在的 CEO 是谁。用一句中文给出答案，"
                        "附上你实际打开的权威来源网页链接，并说明该页面中的证据。"
                    )
                },
            ) as response:
                assert response.status_code == 200, response.text
                async for line in response.aiter_lines():
                    if line:
                        events.append(json.loads(line))

    record_property("adaptive_quick_research", json.dumps(wire_calls, ensure_ascii=False))
    assert events[-1]["type"] == "completed", events[-1]
    tool_names = {
        str(event.get("data", {}).get("tool_name"))
        for event in events
        if event.get("type") == "tool_called"
    }
    assert "web_search" in tool_names
    assert "search" in {call["operation"] for call in wire_calls}
    assert wire_calls[0]["payload"].get("need_content") is True
    if "web_fetch" in tool_names:
        assert "fetch" in {call["operation"] for call in wire_calls}
    output = str(events[-1]["output"])
    assert "梁文锋" in output
    assert "https://" in output


@pytest.mark.integration
async def test_live_coding_agent_searches_and_fetches_official_docs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property: Any
) -> None:
    wire_calls: list[dict[str, Any]] = []
    original_post = web_tools.requests.post

    def observe_post(url: str, **kwargs: Any) -> Any:
        operation = str(url).rstrip("/").rsplit("/", 1)[-1]
        if operation in {"search", "fetch"}:
            payload = kwargs.get("json")
            wire_calls.append(
                {
                    "operation": operation,
                    "url": str(url),
                    "payload": payload if isinstance(payload, dict) else {},
                }
            )
        return original_post(url, **kwargs)

    monkeypatch.setattr(web_tools.requests, "post", observe_post)
    config = load_config(ROOT / "interax.toml")
    agent, provider = build_agent(config, "coding", workspace_parent=tmp_path)
    agent.required_worker_tools = ("web_search", "web_fetch")
    started = perf_counter()
    try:
        result = await agent.run(
            request=(
                "Research the official DeepSeek Search and Fetch API documentation. "
                "Call web_search first, then web_fetch the strongest official page. "
                "Answer with the Search API default count, the maximum Fetch URL length in "
                "characters, and the fetched source URL."
            )
        )
    finally:
        await provider.aclose()

    record_property("coding_web_research", json.dumps(wire_calls, ensure_ascii=False))
    assert result.completed, result.status.run_error
    assert perf_counter() - started < 120
    operations = {call["operation"] for call in wire_calls}
    assert {"search", "fetch"} <= operations
    assert any(
        "api-docs.deepseek.com" in str(call["payload"].get("url", ""))
        for call in wire_calls
        if call["operation"] == "fetch"
    )
    answer = " ".join(item.abstract for item in result.status.plan_items)
    assert "10" in answer
    assert "8192" in answer.replace(",", "")
    assert "api-docs.deepseek.com" in answer
