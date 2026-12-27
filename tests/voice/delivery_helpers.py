"""Loopback A2A and Chromium delivery seams shared by framework and application tests."""

import asyncio
import json
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("pipecat")

import httpx
from a2a.types import a2a_pb2 as pb
from google.protobuf.json_format import ParseDict
from playwright.async_api import Page, expect

from a2a_adapters.extensions import ArtifactPublisher
from a2a_adapters.server import create_app
from interax_voice.backend.client import A2AConnection
from interax_voice.backend.config import A2AConfig, AgentConfig
from interax_voice.backend.interface import BackendInterface
from interax_voice.backend.protocol import TERMINAL, state_name
from interax_voice.backend.renderable_html import HTML_EXTENSION, RenderableHtml
from interax_voice.backend.ui import RtviBackendBridge
from interax_voice.trace import SessionTrace
from interax_work.harness import SessionService
from tests.test_a2a_adapter import MemoryBackend, patch_memory_snapshots, serve
from tests.voice.test_interaction import make_processor, params


@asynccontextmanager
async def serve_delivery(
    service: SessionService,
    database: Path,
    *,
    application: str,
    artifact_publishers: tuple[ArtifactPublisher, ...] = (),
) -> AsyncIterator[A2AConfig]:
    """Serve a real Work deployment over HTTP using a temporary SQLite store."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        app = create_app(
            service,
            database=database,
            public_url=url,
            application=application,
            allow_quick_answer=False,
            poll_interval=0.01,
            artifact_publishers=artifact_publishers,
        )
        async with serve(app, listener):
            yield A2AConfig(agents={"interax": AgentConfig(url=url)}, poll_interval_s=0.02)


async def deliver_to_browser(page: Page, message: dict[str, Any]) -> None:
    """Feed a server message through the real frontend's registered RTVI callback."""
    await page.evaluate("message => callbacks.onServerMessage(message)", message)


@asynccontextmanager
async def browser_delivery(
    backend: BackendInterface,
    emit: Callable[[dict[str, Any]], Awaitable[None]],
    *,
    separate_extensions: tuple[str, ...] = (),
) -> AsyncIterator[None]:
    """Forward the real Task and HTML projections to a browser or recorder."""
    html = RenderableHtml(backend)
    bridge = RtviBackendBridge(
        backend, html=html, emit=emit, separate_extensions=separate_extensions
    )
    await html.start()
    try:
        await bridge.start()
        yield
    finally:
        await bridge.close()
        await html.close()


async def completed_task(backend: BackendInterface, agent: str, task_id: str) -> dict[str, Any]:
    """Wait for the terminal snapshot on the frontend subscription."""
    async with asyncio.timeout(10):
        while (snapshot := backend.snapshot(agent, task_id)) is None or (
            state_name(snapshot) not in TERMINAL
        ):
            await asyncio.sleep(0.02)
    assert state_name(snapshot) == "completed", snapshot["status"]
    return snapshot


async def check_board_recovery(page: Page) -> None:
    """Exercise the bridge and the mounted board beyond the browser's 400-body cache."""
    board = page.locator("#html-board iframe")
    body = board.content_frame.locator("p")
    pages = [
        {"id": str(index), "title": f"Page {index}", "html": f"<p>Body {index}</p>"}
        for index in range(401)
    ]
    async with BackendInterface(config=A2AConfig()) as backend:
        async with browser_delivery(backend, partial(deliver_to_browser, page)):
            for version, selection in [(1, pages), (2, pages[-1:]), (3, pages[:1])]:
                collection = {"htmlId": "deck", "htmlVersion": version, "pages": selection}
                await backend._update_task(
                    "slides",
                    {
                        "id": "task",
                        "contextId": "ctx",
                        "status": {"state": "TASK_STATE_WORKING"},
                        "artifacts": [
                            {
                                "artifactId": "deck",
                                "extensions": [HTML_EXTENSION],
                                "parts": [{"mediaType": "application/json", "data": collection}],
                            }
                        ],
                    },
                )
                await expect(body).to_have_text("Body 400" if version == 2 else "Body 0")

    async def show(version: int, selection: list[dict[str, str]]) -> None:
        await deliver_to_browser(
            page,
            {
                "type": "renderable_html",
                "agent": "slides",
                "taskId": "task",
                "artifactId": "deck",
                "data": {"htmlId": "deck", "htmlVersion": version, "pages": selection},
            },
        )

    await show(4, [pages[2], {"id": "missing", "title": "Lost", "htmlKey": "absent"}])
    await expect(page.get_by_text("Missing HTML for a page in this update").first).to_be_visible()
    await expect(body).to_have_text("Body 0")
    await show(4, pages[3:4])
    await expect(body).to_have_text("Body 3")
    await show(2, pages[:1])
    await expect(body).to_have_text("Body 3")
    await show(5, [])
    await expect(board).to_have_count(0)


async def check_submission_cards(page: Page, tool: str) -> None:
    """Buffered tool callbacks and independent backend receipts can arrive in either order."""
    await page.evaluate(
        """tool => {
          const start = id => callbacks.onLLMFunctionCallInProgress({
            function_name: tool, tool_call_id: id, arguments: {message: id, request: id},
          });
          const receipt = (id, result) => callbacks.onServerMessage({
            type: "a2a_submission", toolCallId: id, result,
          });
          const stop = (id, result) => callbacks.onLLMFunctionCallStopped({
            function_name: tool, tool_call_id: id, result,
          });
          const task = (id, state) => callbacks.onServerMessage({
            type: "a2a_task", agent: "board", task: {id, status: {state}},
          });
          const rejection = {
            agent: "board", status: "error", task_id: "t1", task_state: "rejected"
          };
          receipt("denied", rejection);
          start("denied");
          stop("denied", rejection);
          start("timeout");
          const unknown = {agent: "board", status: "error", request_id: "same-message"};
          receipt("timeout", unknown);
          stop("timeout", unknown);
          start("late");
          task("t2", "TASK_STATE_COMPLETED");
          const stale = {agent: "board", status: "accepted", task_id: "t2", task_state: "working"};
          receipt("late", stale);
          stop("late", stale);
          start("failed");
          receipt("failed", {agent: "board", status: "error", task_id: "t3", task_state: "failed"});
          stop("failed", {...stale, task_id: "t3"});
          start("followup");
          stop("followup", {...unknown, task_id: "t4"});
          task("t4", "TASK_STATE_COMPLETED");
          receipt("buffered", {...rejection, task_id: "t5"});
          receipt("buffered", {...stale, task_id: "t5"});
          start("buffered");
        }""",
        tool,
    )
    badges = page.locator("#transcript .delegation-card .state")
    states = [text[1:] for text in await badges.all_text_contents()]
    assert states == [
        "已拒绝",
        "未确认",
        "已完成",
        "失败",
        "已完成",
        "已拒绝",
    ], states


async def check_unconfirmed_submission(
    page: Page, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str, tool: str
) -> None:
    """Lose the first receipt at storage or on the way back from the real A2A endpoint."""
    patch_memory_snapshots(monkeypatch)
    service = MemoryBackend()
    app = create_app(
        cast(SessionService, service), database=tmp_path / "tasks.sqlite3", public_url="http://test"
    )
    asgi = httpx.ASGITransport(app=app)
    wire_ids = []

    async def send(request: httpx.Request) -> httpx.Response:
        response = await asgi.handle_async_request(request)
        if request.method == "POST":
            wire_ids.append(json.loads(request.content)["params"]["message"]["messageId"])
            if fault == "disconnected":
                await response.aclose()
                raise httpx.RemoteProtocolError("Connection lost after acceptance", request=request)
        return response

    trace = SessionTrace()
    trace.subscribe(True)
    processor, _ = await make_processor(trace=trace)
    backend = processor.backend
    callback = AsyncMock()
    receipts = []

    async def emit(message: dict[str, Any]) -> None:
        if message["type"] == "a2a_submission":
            receipts.append(message["result"])
        await deliver_to_browser(page, message)

    async with app.router.lifespan_context(app):
        if fault == "storage":
            monkeypatch.setattr(
                app.state.a2a_runtime.store, "remember", AsyncMock(side_effect=OSError("disk full"))
            )
        http = httpx.AsyncClient(transport=httpx.MockTransport(send), base_url="http://test")
        card = ParseDict((await http.get("/.well-known/agent-card.json")).json(), pb.AgentCard())
        backend._registry.connections["a"] = A2AConnection(
            "a", http, card, A2AConfig(), backend._update_task, backend._connection_event
        )
        bridge = RtviBackendBridge(backend, emit=emit)
        await bridge.start()
        try:
            await page.evaluate(
                """tool => callbacks.onLLMFunctionCallInProgress({
                  function_name: tool, tool_call_id: 'c1', arguments: {message: 'Slides'}
                })""",
                tool,
            )
            await processor.handle_tool(
                params("send_message", {"agent": "a", "message": "Slides"}, callback)
            )
            await bridge.flush()
            result = callback.call_args.args[0]
            assert len(service.submissions) == (1 if fault == "disconnected" else 0)
            assert len(wire_ids) == 1 and wire_ids[0]
            assert result["status"] == "error"
            assert result.get("request_id") == wire_ids[0], result
            assert result["acceptance"] == "unconfirmed"
            assert result["error_type"] == (
                "A2AClientError" if fault == "disconnected" else "InternalError"
            )
            assert receipts == [result]
            (submit,) = [e for e in trace.drain() if e.track == "delegation" and e.kind == "submit"]
            assert submit.attrs["outcome"] == "unconfirmed"
            badge = page.locator("#transcript .delegation-card .state")
            await expect(badge).to_contain_text("未确认")
            await page.evaluate(
                "result => callbacks.onLLMFunctionCallStopped({tool_call_id: 'c1', result})", result
            )
            await expect(badge).to_contain_text("未确认")
        finally:
            await bridge.close()
            await processor.cleanup()
