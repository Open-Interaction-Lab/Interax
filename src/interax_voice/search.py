"""The ``web_search`` tool: one DeepSeek Search API call per LLM tool call."""

import asyncio
import time
import urllib.request
from datetime import date
from typing import Annotated, Any
from urllib.parse import urlsplit

import aiohttp
from loguru import logger
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.processors.aggregators.llm_response_universal import UserTurnStoppedMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import RTVIServerMessageFrame
from pipecat.services.llm_service import FunctionCallParams
from pydantic import Field

from interax_voice.services import NO_AUTH_API_KEY, ApiKeyConfig, LLMConfig
from interax_voice.trace import SessionTrace

# The Search API's limit for both query and ori_question.
MAX_QUERY_CHARS = 128
# What the LLM gets of each result, and of all of them.
SNIPPET_CHARS = 200
RESULTS_CHARS = 1500

SEARCH_TOOL = FunctionSchema(
    name="web_search",
    description=(
        "联网搜索一次，用来回答需要实时、近期或本地信息的问题，例如天气、新闻、价格、比分、"
        "营业时间、某个地方附近的店。闲聊、你已经知道的常识、制作幻灯片这类长任务不要调用。"
        "问题依赖用户所在位置而对话里没有提到时，先问用户在哪，不要直接搜索。"
    ),
    properties={
        "query": {
            "type": "string",
            "description": "搜索词，简短具体，写明地点和时间，例如「上海 今天 天气」。",
        }
    },
    required=["query"],
)


SEARCH_TOOL_EN = FunctionSchema(
    name="web_search",
    description="Search once for current or local facts. Ask for a missing location first.",
    properties={
        "query": {"type": "string", "description": "A short query including place and time."}
    },
    required=["query"],
)


class SearchConfig(ApiKeyConfig):
    """``[search]``: the Search API; without its own key it uses ``[llm]``'s on the same host."""

    enabled: bool = True
    base_url: str = "https://api.deepseek.com"
    count: Annotated[int, Field(ge=1, le=10)] = 5
    timeout_s: Annotated[float, Field(gt=0, le=30)] = 3.0

    def resolve_key(self, llm: LLMConfig) -> str | None:
        """The key to search with: this section's, else ``llm``'s when it serves the same host;
        None when there is none."""
        own = (self.api_key is not None and self.api_key.get_secret_value()) or self.api_key_env
        if not own and urlsplit(llm.base_url).hostname != urlsplit(self.base_url).hostname:
            return None
        try:
            key = (self if own else llm).resolve_api_key()
        except ValueError:
            return None
        return None if key == NO_AUTH_API_KEY else key


def format_results(
    results: list[dict[str, Any]], outcome: str, today: date, language: str = "zh"
) -> str:
    """The text the LLM answers from: one line per result, without URLs or page content."""
    english = language == "en"
    if not results:
        if english:
            return f"No results ({outcome}). Say you couldn't find an answer."
        reason = {"empty": "没有结果", "timeout": "搜索超时", "failed": "搜索出错"}[outcome]
        return f"没有查到相关结果（{reason}）。如实告诉用户这次没查到，不要编造。"
    lines = [
        f"Today is {today.isoformat()}. Use these results as evidence. Check dates and omit URLs."
        if english
        else f"今天是 {today.isoformat()}。以下是搜索结果，只用来回答用户的问题，"
        "不要逐条念出，也不要念网址；注意每条的日期，旧的信息不要说成今天的。"
    ]
    total = len(lines[0])
    for result in results:
        published = (result.get("date") or "")[:10] or ("date unknown" if english else "日期未知")
        snippet = " ".join(str(result.get("snippet") or "").split())[:SNIPPET_CHARS]
        source = f"{result.get('title', '')} — {result.get('site_name', '')}"
        line = (
            f"{source} ({published}): {snippet}"
            if english
            else f"{source}（{published}）：{snippet}"
        )
        if total + len(line) > RESULTS_CHARS:
            break
        lines.append(line)
        total += len(line)
    return "\n".join(lines)


class WebSearch:
    """Answers ``web_search`` calls with the Search API's results, as text for the LLM.

    The user's last turn goes along as ``ori_question``. A timeout, an HTTP error or no results
    give the LLM a "found nothing" result, so the turn goes on; an interruption cancels the
    request with the call. Each call is traced on the ``search`` track with its outcome and
    number of results; the query, question and results go in its ``content``, for the session
    recording only. The page gets a ``web-search`` server message with the outcome, never the
    results.
    """

    def __init__(
        self,
        config: SearchConfig,
        api_key: str,
        http: aiohttp.ClientSession,
        user_aggregator: FrameProcessor,
        trace: SessionTrace | None = None,
        *,
        language: str = "zh",
    ):
        self.language = language
        self.config = config
        self.api_key = api_key
        self.http = http
        self.trace = trace or SessionTrace()
        self.question = ""
        user_aggregator.add_event_handler("on_user_turn_stopped", self.on_user_turn_stopped)

    async def on_user_turn_stopped(
        self, aggregator: FrameProcessor, strategy: Any, message: UserTurnStoppedMessage
    ) -> None:
        self.question = (message.content or "").strip()

    async def search(self, query: str) -> list[dict[str, Any]]:
        body: dict[str, Any] = {"query": query, "count": self.config.count}
        if self.question:
            body["ori_question"] = self.question[:MAX_QUERY_CHARS]
        url = f"{self.config.base_url.rstrip('/')}/v1/tools/search"
        # The shared session ignores HTTP(S)_PROXY; honour it and NO_PROXY as the LLM client does.
        parts = urlsplit(url)
        bypass = not parts.hostname or urllib.request.proxy_bypass(parts.hostname)
        proxy = None if bypass else urllib.request.getproxies().get(parts.scheme)
        async with self.http.post(
            url,
            json=body,
            headers={"Authorization": f"Bearer {self.api_key}"},
            proxy=proxy,
            timeout=aiohttp.ClientTimeout(total=self.config.timeout_s),
        ) as response:
            response.raise_for_status()
            data = await response.json()
        results = data.get("results") if isinstance(data, dict) else None
        if not isinstance(results, list):
            raise ValueError("search response without a results list")
        return [result for result in results if isinstance(result, dict)]

    async def handle(self, params: FunctionCallParams) -> None:
        """Handle a ``web_search`` call."""
        query = str(params.arguments.get("query", "")).strip()[:MAX_QUERY_CHARS]
        started = time.time()
        turn = self.trace.turn
        content: dict[str, Any] = {"query": query, "ori_question": self.question}
        results: list[dict[str, Any]] = []
        try:
            results = await self.search(query) if query else []
            outcome = "ok" if results else "empty"
        except asyncio.CancelledError:
            self.trace.record(
                "search",
                "query",
                started,
                time.time(),
                turn=turn,
                content=content,
                outcome="cancelled",
                num_results=0,
            )
            raise
        except TimeoutError:
            logger.warning(f"Web search for {query!r} timed out after {self.config.timeout_s}s")
            outcome = "timeout"
        except (aiohttp.ClientError, ValueError) as error:
            # Not the error itself: its repr carries the request headers, key included.
            status = (
                f" HTTP {error.status}" if isinstance(error, aiohttp.ClientResponseError) else ""
            )
            logger.warning(f"Web search for {query!r} failed: {type(error).__name__}{status}")
            outcome = "failed"
        content["results"] = [
            {key: result.get(key) for key in ("title", "site_name", "date", "url", "snippet")}
            for result in results
        ]
        self.trace.record(
            "search",
            "query",
            started,
            time.time(),
            turn=turn,
            content=content,
            outcome=outcome,
            num_results=len(results),
        )
        # Upstream keeps the message off the TTS; RTVIObserver sends it either way.
        await params.llm.push_frame(
            RTVIServerMessageFrame(
                data={
                    "type": "web-search",
                    "tool_call_id": params.tool_call_id,
                    "outcome": outcome,
                    "num_results": len(results),
                }
            ),
            FrameDirection.UPSTREAM,
        )
        await params.result_callback(format_results(results, outcome, date.today(), self.language))
