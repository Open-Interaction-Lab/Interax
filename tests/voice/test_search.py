import pytest

pytest.importorskip("pipecat")

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Any, cast

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
from loguru import logger
from pipecat.frames.frames import Frame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.services.llm_service import FunctionCallParams

from interax_voice.search import (
    RESULTS_CHARS,
    SEARCH_TOOL,
    SNIPPET_CHARS,
    SearchConfig,
    WebSearch,
    format_results,
)
from interax_voice.trace import SessionTrace

TODAY = date(2026, 11, 2)


def result(index: int, snippet: str = "上海今天多云，12 到 18 度。") -> dict[str, Any]:
    return {
        "title": f"上海天气 {index}",
        "site_name": "中国天气网",
        "site_icon": "https://cdn.example.com/icon.png",
        "authority": -1,
        "rerank_score": 1.2,
        "date": "2026-11-02T08:00:00+00:00",
        "url": f"https://weather.example.com/{index}",
        "summary": "# 上海天气\n\n" + snippet * 5,
        "snippet": snippet,
        "content": "",
    }


class FakeSearch:
    """Search API stand-in: answers with ``results``, ``status`` or not at all."""

    def __init__(
        self, results: list[dict[str, Any]], *, status: int = 200, delay_s: float = 0.0
    ) -> None:
        self.results = results
        self.status = status
        self.delay_s = delay_s
        self.requests: list[tuple[dict[str, Any], str]] = []
        self.started = asyncio.Event()

    async def search(self, request: web.Request) -> web.Response:
        self.requests.append((await request.json(), request.headers["Authorization"]))
        self.started.set()
        await asyncio.sleep(self.delay_s)
        if self.status != 200:
            return web.json_response({"error": {"message": "boom"}}, status=self.status)
        return web.json_response({"results": self.results})


class Call:
    """One ``web_search`` call: what the handler pushed and handed back."""

    def __init__(self, query: str):
        self.pushed: list[tuple[Frame, FrameDirection]] = []
        self.results: list[Any] = []
        self.params = FunctionCallParams(
            function_name="web_search",
            tool_call_id="call-1",
            arguments={"query": query},
            llm=cast(Any, self),
            pipeline_worker=cast(Any, None),
            context=LLMContext(),
            result_callback=self.on_result,
        )

    async def push_frame(self, frame: Frame, direction: FrameDirection) -> None:
        self.pushed.append((frame, direction))

    async def on_result(self, result: Any, *, properties: Any = None) -> None:
        self.results.append(result)

    def message(self) -> dict[str, Any]:
        [(frame, direction)] = self.pushed
        assert isinstance(frame, RTVIServerMessageFrame)
        assert direction == FrameDirection.UPSTREAM
        return frame.data


@asynccontextmanager
async def searching(
    fake: FakeSearch,
    *,
    timeout_s: float = 3.0,
    question: str = "今天上海天气怎么样",
    base_url: str | None = None,
) -> AsyncIterator[tuple[WebSearch, SessionTrace]]:
    app = web.Application()
    app.router.add_post("/v1/tools/search", fake.search)
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        url = base_url or str(server.make_url(""))
        config = SearchConfig(base_url=url, count=3, timeout_s=timeout_s)
        user, _ = LLMContextAggregatorPair(LLMContext())
        trace = SessionTrace()
        trace.subscribe(True)
        search = WebSearch(config, "search-key", http, user, trace)
        await search.on_user_turn_stopped(
            user, None, UserTurnStoppedMessage(content=question, timestamp="")
        )
        yield search, trace


def searches(trace: SessionTrace) -> list[dict[str, Any]]:
    return [e.to_dict() for e in trace.drain() if e.track == "search"]


def test_the_tool_asks_for_a_query() -> None:
    assert SEARCH_TOOL.name == "web_search"
    assert SEARCH_TOOL.required == ["query"]
    assert "天气" in SEARCH_TOOL.description


async def test_results_reach_the_llm_as_short_lines_without_urls() -> None:
    fake = FakeSearch([result(1), result(2)])
    call = Call("上海 今天 天气")
    async with searching(fake) as (search, trace):
        await search.handle(call.params)

    [(body, authorization)] = fake.requests
    assert body == {"query": "上海 今天 天气", "count": 3, "ori_question": "今天上海天气怎么样"}
    assert authorization == "Bearer search-key"
    [text] = call.results
    lines = text.splitlines()
    assert lines[0].startswith(f"今天是 {date.today().isoformat()}。")
    assert lines[1:] == [
        f"上海天气 {i} — 中国天气网（2026-11-02）：上海今天多云，12 到 18 度。" for i in (1, 2)
    ]
    assert "http" not in text
    assert call.message() == {
        "type": "web-search",
        "tool_call_id": "call-1",
        "outcome": "ok",
        "num_results": 2,
    }
    [event] = searches(trace)
    assert (event["kind"], event["attrs"]) == ("query", {"outcome": "ok", "num_results": 2})
    assert event["end"] >= event["start"]


def test_long_results_are_cut_to_the_limits() -> None:
    text = format_results([result(i, "很长的摘要。" * 100) for i in range(20)], "ok", TODAY)
    lines = text.splitlines()
    assert len(text) <= RESULTS_CHARS + len(lines)
    assert 1 < len(lines) < 21
    assert all(len(line.split("：", 1)[1]) <= SNIPPET_CHARS for line in lines[1:])
    assert "很长的摘要" * 5 not in format_results([], "empty", TODAY)


def test_a_result_without_a_date_says_so() -> None:
    undated = {**result(1), "date": None}
    assert "（日期未知）" in format_results([undated], "ok", TODAY)


@pytest.mark.parametrize(
    ("fake", "timeout_s", "outcome", "reason"),
    [
        (FakeSearch([]), 3.0, "empty", "没有结果"),
        (FakeSearch([result(1)], delay_s=1.0), 0.2, "timeout", "搜索超时"),
        (FakeSearch([result(1)], status=500), 3.0, "failed", "搜索出错"),
    ],
)
async def test_no_results_tell_the_llm_it_found_nothing(
    fake: FakeSearch, timeout_s: float, outcome: str, reason: str
) -> None:
    call = Call("上海 今天 天气")
    async with searching(fake, timeout_s=timeout_s) as (search, trace):
        await search.handle(call.params)

    [text] = call.results
    assert text.startswith(f"没有查到相关结果（{reason}）")
    assert call.message()["outcome"] == outcome
    assert [e["attrs"] for e in searches(trace)] == [{"outcome": outcome, "num_results": 0}]


@pytest.mark.parametrize("body", [[], {"results": None}, {"results": "x"}])
async def test_a_malformed_response_is_a_failure(body: Any) -> None:
    app = web.Application()

    async def answer(request: web.Request) -> web.Response:
        return web.json_response(body)

    app.router.add_post("/v1/tools/search", answer)
    call = Call("上海 今天 天气")
    async with TestServer(app) as server, aiohttp.ClientSession() as http:
        user, _ = LLMContextAggregatorPair(LLMContext())
        config = SearchConfig(base_url=str(server.make_url("")))
        await WebSearch(config, "search-key", http, user).handle(call.params)

    assert call.message()["outcome"] == "failed"


async def test_an_interruption_cancels_the_search() -> None:
    fake = FakeSearch([result(1)], delay_s=5.0)
    call = Call("上海 今天 天气")
    async with searching(fake) as (search, trace):
        task = asyncio.create_task(search.handle(call.params))
        await fake.started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert call.results == []
    assert call.pushed == []
    assert [e["attrs"] for e in searches(trace)] == [{"outcome": "cancelled", "num_results": 0}]


async def test_long_queries_and_questions_are_cut_to_the_api_limit() -> None:
    fake = FakeSearch([result(1)])
    call = Call("天气" * 100)
    async with searching(fake, question="上海" * 100) as (search, _):
        await search.handle(call.params)

    [(body, _)] = fake.requests
    assert len(body["query"]) == 128
    assert len(body["ori_question"]) == 128


async def test_an_empty_query_searches_nothing() -> None:
    fake = FakeSearch([result(1)])
    call = Call("  ")
    async with searching(fake) as (search, _):
        await search.handle(call.params)

    assert fake.requests == []
    assert call.message()["outcome"] == "empty"


async def test_the_search_goes_through_the_environment_proxy(monkeypatch: pytest.MonkeyPatch):
    fake = FakeSearch([result(1)])
    call = Call("上海 今天 天气")
    app = web.Application()
    app.router.add_post("/v1/tools/search", fake.search)
    async with TestServer(app) as proxy:
        monkeypatch.setenv("http_proxy", str(proxy.make_url("")))
        monkeypatch.setenv("no_proxy", "localhost")
        # Only the proxy can answer for this host.
        async with searching(FakeSearch([]), base_url="http://search.invalid") as (search, _):
            await search.handle(call.params)

    assert len(fake.requests) == 1
    assert call.message()["outcome"] == "ok"


async def test_no_proxy_hosts_are_searched_directly(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    fake = FakeSearch([result(1)])
    call = Call("上海 今天 天气")
    async with searching(fake) as (search, _):
        await search.handle(call.params)

    assert call.message()["outcome"] == "ok"


async def test_a_failed_search_logs_no_key():
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="WARNING")
    try:
        async with searching(FakeSearch([], status=401)) as (search, _):
            await search.handle(Call("上海 今天 天气").params)
    finally:
        logger.remove(sink)

    assert any("failed: ClientResponseError HTTP 401" in line for line in lines)
    assert not any("search-key" in line for line in lines)
