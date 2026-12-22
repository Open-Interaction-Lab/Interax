from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from interax_work import FunctionTool
from interax_work.config import InteraxConfig, ProviderConfig, build_agent
from interax_work.task_agents import CodingAgent, QuickAgent
from interax_work.testing import ScriptedModel, assistant_message, function_call
from interax_work.tools_extra import external_tools, fetch_research_topic
from interax_work.web_tools import (
    WebToolRuntime,
    deepseek_web_fetch_tool,
    deepseek_web_search_tool,
    fetch_web_page,
    search_web,
    web_research_instructions,
)


class _Response:
    def __init__(
        self,
        payload: dict[str, Any],
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self.reason = "OK" if status_code < 400 else "Error"

    @property
    def text(self) -> str:
        return json.dumps(self.payload, ensure_ascii=False)

    def json(self) -> dict[str, Any]:
        return self.payload


def _runtime() -> WebToolRuntime:
    return WebToolRuntime(api_key="secret", base_url="https://api.deepseek.com/v1")


def test_search_web_uses_official_endpoint_and_normalizes_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        seen["url"] = url
        seen.update(kwargs)
        return _Response(
            {
                "results": [
                    {
                        "rerank_score": 2.4,
                        "title": "DeepSeek V4",
                        "url": "https://example.com/deepseek?from=search#section",
                        "snippet": "Short",
                        "summary": "Long summary",
                        "content": "Full content",
                        "site_name": "Example",
                        "site_icon": "https://example.com/favicon.ico",
                        "date": "2026-06-01T00:00:00+00:00",
                        "authority": 3,
                    }
                ]
            }
        )

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    result = search_web(_runtime(), "DeepSeek V4", count=3)

    assert seen["url"] == "https://api.deepseek.com/v1/tools/search"
    assert seen["headers"]["Authorization"] == "Bearer secret"
    assert seen["json"] == {"query": "DeepSeek V4", "count": 3, "need_content": False}
    assert result["count"] == 1
    assert result["results"][0]["authority"] == 3
    assert result["results"][0]["site_icon"] == "https://example.com/favicon.ico"
    assert result["results"][0]["url"] == "https://example.com/deepseek?from=search"
    assert result["results"][0]["quality"] == "high"
    assert result["high_quality_count"] == 1
    assert result["content_included"] is False
    assert "content" not in result["results"][0]


def test_search_web_uses_official_default_count(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        seen.update(kwargs["json"])
        return _Response({"results": []})

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    search_web(_runtime(), "DeepSeek")

    assert seen["count"] == 10


def test_search_web_passes_optional_content_and_original_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        seen.update(kwargs)
        return _Response(
            {
                "results": [
                    {
                        "title": "Docs",
                        "url": "https://example.com/docs",
                        "content": "Long page body\n\n## Section\n\nSecond paragraph.",
                    }
                ]
            }
        )

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    result = search_web(
        _runtime(),
        "  latest   API  ",
        count=2,
        need_content=True,
        ori_question="What is current?",
    )

    assert seen["json"] == {
        "query": "latest API",
        "count": 2,
        "need_content": True,
        "ori_question": "What is current?",
    }
    assert result["results"][0]["content"].endswith("Second paragraph.")
    assert "\n\n## Section\n\n" in result["results"][0]["content"]
    assert result["results"][0]["content_truncated"] is False


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.deepseek.com",
        "https://api.deepseek.com/v1/",
        "https://api.deepseek.com/beta",
    ],
)
def test_official_tool_endpoint_ignores_provider_version_path(
    base_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        seen.append(url)
        return _Response({"results": []})

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    search_web(
        WebToolRuntime(api_key="secret", base_url=base_url),
        "DeepSeek",
    )

    assert seen == ["https://api.deepseek.com/v1/tools/search"]


def test_fetch_web_page_returns_bounded_markdown(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        seen["url"] = url
        seen.update(kwargs)
        return _Response({"title": "Docs", "content": "A" * 2500})

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    result = fetch_web_page(_runtime(), "https://example.com/docs#section", max_chars=1000)

    assert seen["url"] == "https://api.deepseek.com/v1/tools/fetch"
    assert seen["json"] == {"url": "https://example.com/docs"}
    assert len(result["content"]) == 1000
    assert result["content_truncated"] is True
    assert result["content_chars"] == 2500


def test_search_web_deduplicates_clean_urls_and_marks_low_quality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(url: str, **kwargs: Any) -> _Response:
        return _Response(
            {
                "results": [
                    {
                        "title": "Primary",
                        "url": "https://example.com/page#first",
                        "rerank_score": 2.2,
                    },
                    {
                        "title": "Duplicate",
                        "url": "https://example.com/page#second",
                        "rerank_score": 2.0,
                    },
                    {
                        "title": "Weak",
                        "url": "https://example.com/weak",
                        "rerank_score": 0.8,
                    },
                ]
            }
        )

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    result = search_web(_runtime(), "query")

    assert result["count"] == 2
    assert result["high_quality_count"] == 1
    assert [entry["quality"] for entry in result["results"]] == ["high", "low"]
    assert result["results"][0]["url"] == "https://example.com/page"


def test_search_web_strips_tracking_parameters_and_reports_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_post(url: str, **kwargs: Any) -> _Response:
        return _Response(
            {
                "results": [
                    {
                        "title": "Official",
                        "url": "https://example.com/docs?utm_source=newsletter&lang=zh#intro",
                        "content": "Official documentation",
                        "rerank_score": 2.1,
                    },
                    {
                        "title": "Duplicate",
                        "url": "https://example.com/docs?lang=zh",
                        "content": "Duplicate copy",
                        "rerank_score": 2.0,
                    },
                ]
            }
        )

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    result = search_web(_runtime(), "docs", need_content=True)

    assert result["count"] == 1
    assert result["content_included"] is True
    assert result["content_count"] == 1
    assert result["results"][0]["url"] == "https://example.com/docs?lang=zh"


def test_search_web_explains_missing_content(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(url: str, **kwargs: Any) -> _Response:
        return _Response(
            {
                "results": [
                    {
                        "title": "Source",
                        "url": "https://example.com/source",
                        "summary": "Summary",
                        "rerank_score": 2.0,
                    }
                ]
            }
        )

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    result = search_web(_runtime(), "query", need_content=True)

    assert result["content_included"] is False
    assert result["content_count"] == 0
    assert "web_fetch" in str(result["hint"])


def test_search_and_fetch_tools_use_content_first_defaults() -> None:
    search = deepseek_web_search_tool(_runtime())
    fetch = deepseek_web_fetch_tool(_runtime())

    assert search.params_json_schema["properties"]["count"]["default"] == 6
    assert search.params_json_schema["properties"]["need_content"]["default"] is True
    assert fetch.params_json_schema["properties"]["max_chars"]["default"] == 12000


def test_fetch_web_page_rejects_credentials_and_invalid_scheme() -> None:
    with pytest.raises(ValueError, match="credentials"):
        fetch_web_page(_runtime(), "https://user:pass@example.com/page")
    with pytest.raises(ValueError, match="HTTP or HTTPS"):
        fetch_web_page(_runtime(), "file:///tmp/page")
    with pytest.raises(ValueError, match="8192"):
        fetch_web_page(_runtime(), "https://example.com/" + "a" * 8192)


def test_web_tool_error_surfaces_provider_message(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_post(*args: Any, **kwargs: Any) -> _Response:
        nonlocal calls
        calls += 1
        return _Response(
            {"error": {"message": "'count' must be between 1 and 50"}},
            status_code=400,
        )

    monkeypatch.setattr(
        "interax_work.web_tools.requests.post",
        fake_post,
    )
    with pytest.raises(RuntimeError, match="between 1 and 50"):
        search_web(_runtime(), "query")
    assert calls == 1


@pytest.mark.parametrize("retry_status", [408, 429, 500, 502, 504])
def test_web_tool_retries_transient_errors(
    retry_status: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    statuses = iter((retry_status, retry_status, 200))
    calls = 0

    def fake_post(*args: Any, **kwargs: Any) -> _Response:
        nonlocal calls
        calls += 1
        status = next(statuses)
        return _Response({"results": []}, status_code=status)

    def no_sleep(seconds: float) -> None:
        return None

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    monkeypatch.setattr("interax_work.web_tools.time.sleep", no_sleep)

    assert search_web(_runtime(), "query")["count"] == 0
    assert calls == 3


def test_search_web_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="query"):
        search_web(_runtime(), "   ")
    with pytest.raises(ValueError, match="between 1 and 50"):
        search_web(_runtime(), "query", count=0)


def test_search_web_truncates_official_text_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        seen.update(kwargs["json"])
        return _Response({"results": []})

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    search_web(_runtime(), "q" * 140, ori_question="p" * 140)

    assert len(seen["query"]) == 128
    assert len(seen["ori_question"]) == 128


def test_external_tools_binds_deepseek_search_fetch_and_research() -> None:
    tools = external_tools(
        {"web_search", "web_fetch", "research_topic"},
        web_runtime=_runtime(),
    )
    assert all(isinstance(tool, FunctionTool) for tool in tools)
    assert [tool.name for tool in tools] == ["web_search", "web_fetch", "research_topic"]


def test_deepseek_research_uses_search_and_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_search(runtime: WebToolRuntime, query: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "results": [
                {
                    "title": "Primary",
                    "url": "https://example.com/source",
                    "summary": "Search summary",
                }
            ]
        }

    def fake_fetch(runtime: WebToolRuntime, url: str, max_chars: int) -> dict[str, Any]:
        return {
            "title": "Primary source",
            "content": "Fetched source detail",
        }

    monkeypatch.setattr(
        "interax_work.tools_extra.search_web",
        fake_search,
    )
    monkeypatch.setattr(
        "interax_work.tools_extra.fetch_web_page",
        fake_fetch,
    )
    result = json.loads(fetch_research_topic("tides", "en", web_runtime=_runtime()))

    assert result["provider"] == "DeepSeek Search + Fetch"
    assert result["notes"][0]["extract"] == "Fetched source detail"
    assert result["sources"] == [{"title": "Primary", "url": "https://example.com/source"}]


def test_deepseek_research_uses_search_content_without_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_search(runtime: WebToolRuntime, query: str, **kwargs: Any) -> dict[str, Any]:
        assert kwargs["need_content"] is True
        return {
            "results": [
                {
                    "title": "Primary",
                    "url": "https://example.com/source",
                    "content": "Content returned by Search",
                    "summary": "Search summary",
                }
            ]
        }

    def unexpected_fetch(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("Search content should avoid a Fetch request")

    monkeypatch.setattr("interax_work.tools_extra.search_web", fake_search)
    monkeypatch.setattr("interax_work.tools_extra.fetch_web_page", unexpected_fetch)
    result = json.loads(fetch_research_topic("tides", "en", web_runtime=_runtime()))

    assert result["provider"] == "DeepSeek Search"
    assert result["notes"][0]["extract"] == "Content returned by Search"


def test_deepseek_research_prioritizes_source_intent_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_queries: list[str] = []

    def fake_search(runtime: WebToolRuntime, query: str, **kwargs: Any) -> dict[str, Any]:
        seen_queries.append(query)
        official = "official documentation" in query
        return {
            "results": [
                {
                    "title": "Official" if official else "Third party",
                    "url": "https://docs.example.com/search"
                    if official
                    else "https://pypi.org/pkg",
                    "content": "Official documentation" if official else "Package documentation",
                }
            ]
        }

    monkeypatch.setattr("interax_work.tools_extra.search_web", fake_search)
    result = json.loads(
        fetch_research_topic("DeepSeek Web Search API", "en", web_runtime=_runtime())
    )

    assert len(seen_queries) == 2
    assert result["notes"][0]["title"] == "Official"
    assert result["sources"][0]["url"] == "https://docs.example.com/search"


def test_deepseek_research_keeps_a_general_topic_query_focused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_queries: list[str] = []

    def fake_search(runtime: WebToolRuntime, query: str, **kwargs: Any) -> dict[str, Any]:
        seen_queries.append(query)
        return {
            "results": [
                {
                    "title": "潮汐原理",
                    "url": "https://example.com/tides",
                    "content": "潮汐由月球和太阳引力形成。",
                    "rerank_score": 2.1,
                }
            ]
        }

    monkeypatch.setattr("interax_work.tools_extra.search_web", fake_search)
    result = json.loads(fetch_research_topic("潮汐 原理", "zh", web_runtime=_runtime()))

    assert seen_queries == ["潮汐 原理"]
    assert result["notes"][0]["title"] == "潮汐原理"


def test_build_agent_attaches_web_runtime_for_deepseek(tmp_path: Any) -> None:
    config = InteraxConfig(
        default_provider="deepseek",
        providers={
            "deepseek": ProviderConfig(
                api_key="secret",
                base_url="https://api.deepseek.com",
                api="chat_completions",
                model="deepseek-flash",
            )
        },
    )
    agent, _ = build_agent(config, workspace_parent=tmp_path / "workspaces")
    assert agent.web_runtime is not None
    assert agent.web_runtime.api_key == "secret"
    assert {"web_search", "web_fetch"} <= {tool.name for tool in agent.tools}


def test_coding_and_quick_agents_attach_native_web_tools(tmp_path: Any) -> None:
    runtime = _runtime()
    coding = CodingAgent(name="web-coding", web_runtime=runtime, workspace_parent=tmp_path)
    child = coding.create_child_agent(name="web-child")
    quick = QuickAgent(
        name="web-quick",
        model=ScriptedModel([[assistant_message("answer")]]),
        web_runtime=runtime,
    )

    for agent in (coding, child):
        assert {"web_search", "web_fetch"} <= {tool.name for tool in agent.tools}
        instructions = web_research_instructions({tool.name for tool in agent.tools}, role="worker")
        assert "`web_search`" in instructions
        assert "`web_fetch`" in instructions
    assert {"web_search", "web_fetch"} <= {tool.name for tool in quick.tools}
    assert "`web_search`" in quick.instructions
    assert "`web_fetch`" in quick.instructions
    assert child.web_runtime is runtime


def test_web_research_instructions_follow_available_tools() -> None:
    both = web_research_instructions({"web_search", "web_fetch"}, role="planning")
    search_only = web_research_instructions({"web_search"}, role="worker")
    fetch_only = web_research_instructions({"web_fetch"}, role="quick")

    assert "`web_search`" in both and "`web_fetch`" in both
    assert "`ori_question`" in both
    assert "`content`" in both
    assert "`rerank_score`" in both
    assert "Today is" in both
    assert "worker_tools" in both
    assert "`web_search`" in search_only and "`web_fetch`" not in search_only
    assert "`web_fetch`" in fetch_only and "`web_search`" not in fetch_only
    assert web_research_instructions({"weather"}, role="worker") == ""


async def test_coding_agent_planner_receives_native_web_instructions(tmp_path: Any) -> None:
    model = ScriptedModel(
        [
            [
                assistant_message(
                    '{"supersede":[]}\n'
                    + json.dumps(
                        {
                            "plan_item": {
                                "id": "answer",
                                "kind": "answer",
                                "abstract": "Research is available.",
                                "acceptance": ["Research capability is available"],
                            }
                        }
                    )
                )
            ]
        ]
    )
    agent = CodingAgent(
        name="web-planner",
        model=model,
        web_runtime=_runtime(),
        workspace_parent=tmp_path,
    )

    result = await agent.run(request="What is current?")

    assert result.completed, result.status.run_error
    instructions = model.calls[0].system_instructions or ""
    assert "`web_search`" in instructions
    assert "`web_fetch`" in instructions
    assert "worker_tools" in instructions
    model.assert_complete()


async def test_web_tool_failure_returns_to_the_quick_model() -> None:
    model = ScriptedModel(
        [
            [
                function_call(
                    "web_search",
                    {"query": "query", "count": 0},
                    call_id="bad-search",
                )
            ],
            [assistant_message("Search unavailable")],
        ]
    )
    agent = QuickAgent(name="quick-web-error", model=model, web_runtime=_runtime())

    assert await agent.run("Search the web") == "Search unavailable"
    assert "between 1 and 50" in str(model.calls[1].input)
    assert "DeepSeek Web" in str(model.calls[1].input)
    model.assert_complete()


async def test_native_web_search_and_fetch_run_in_parallel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = threading.Lock()
    active = 0
    maximum = 0

    def fake_post(url: str, **kwargs: Any) -> _Response:
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        if str(url).endswith("/search"):
            return _Response(
                {
                    "results": [
                        {"title": "Docs", "url": "https://example.com/docs", "summary": "Source"}
                    ]
                }
            )
        return _Response({"title": "Docs", "content": "Fetched source"})

    monkeypatch.setattr("interax_work.web_tools.requests.post", fake_post)
    model = ScriptedModel(
        [
            [
                function_call(
                    "web_search",
                    {"query": "DeepSeek docs"},
                    call_id="search",
                ),
                function_call(
                    "web_fetch",
                    {"url": "https://example.com/docs"},
                    call_id="fetch",
                ),
            ],
            [assistant_message("Grounded answer")],
        ]
    )
    agent = QuickAgent(name="parallel-web", model=model, web_runtime=_runtime())

    assert await agent.run("Research both sources") == "Grounded answer"
    assert maximum == 2
    model.assert_complete()
