from __future__ import annotations

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load_demo_module(name: str, filename: str) -> Any:
    path = ROOT / "demo" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_a2a_client_discovers_card_streams_and_reuses_context() -> None:
    recorded: list[dict[str, Any]] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/.well-known/agent-card.json":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps({"name": "Interax Work", "skills": [{"id": "live-slides"}]}).encode(
                        "utf-8"
                    )
                )
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            assert self.headers.get("A2A-Version") == "1.0"
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded.append(req)
            method = req["method"]
            if method == "SendStreamingMessage":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                event = {
                    "jsonrpc": "2.0",
                    "id": req["id"],
                    "result": {
                        "task": {
                            "id": "task-1",
                            "contextId": "ctx-99",
                            "status": {"state": "TASK_STATE_COMPLETED"},
                        }
                    },
                }
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                return
            if method == "CancelTask":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": req["id"],
                            "result": {"id": req["params"]["id"], "status": {"state": "CANCELED"}},
                        }
                    ).encode("utf-8")
                )
                return
            self.send_response(400)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        mod = _load_demo_module("a2a_client", "a2a_client.py")
        client = mod.InteraxA2AClient(f"http://127.0.0.1:{port}")
        card = client.agent_card()
        assert card["skills"][0]["id"] == "live-slides"

        events = list(client.stream_message("制作两页太阳系", skill_hint="live-slides"))
        assert len(events) == 1
        task_id, context_id = mod._extract_ids(events[0])
        assert (task_id, context_id) == ("task-1", "ctx-99")

        follow_events = list(client.stream_message("补充火星细节", context_id=context_id))
        assert len(follow_events) == 1
        assert recorded[1]["params"]["message"]["contextId"] == "ctx-99"

        canceled = client.cancel_task("task-1")
        assert canceled["result"]["status"]["state"] == "CANCELED"
    finally:
        server.shutdown()
        server.server_close()


def test_llm_a2a_bridge_executes_tool_calls_and_returns_reply() -> None:
    a2a_mod = _load_demo_module("a2a_client", "a2a_client.py")
    bridge_mod = _load_demo_module("llm_a2a_bridge", "llm_a2a_bridge.py")

    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeA2A(a2a_mod.InteraxA2AClient):
        def send_message(
            self,
            query: str,
            *,
            skill_hint: str | None = None,
            context_id: str | None = None,
            task_id: str | None = None,
            return_immediately: bool = True,
        ) -> dict[str, Any]:
            calls.append(("send_message", {"query": query, "skill_hint": skill_hint}))
            return {"result": {"task": {"id": "task-7", "contextId": "ctx-7"}}}

    turn = 0

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            nonlocal turn
            turn += 1
            if turn == 1:
                tc = SimpleNamespace(
                    id="call-1",
                    function=SimpleNamespace(
                        name="send_message",
                        arguments=json.dumps({"query": "画光路图", "skill_hint": "live-slides"}),
                    ),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content="已提交后台任务 task-7。", tool_calls=[])
                    )
                ]
            )

    fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    bridge = bridge_mod.LLMA2ABridge(fake_llm, FakeA2A(), model="deepseek-flash")
    reply = bridge.run_turn("帮我做一页光路图")

    assert reply == "已提交后台任务 task-7。"
    assert calls == [("send_message", {"query": "画光路图", "skill_hint": "live-slides"})]
