#!/usr/bin/env python3
"""Minimal zero-voice-dependency A2A 1.0 client for the Interax Work backend.

Demonstrates Agent Card discovery, streaming task submission (SendStreamingMessage),
multi-turn follow-up via contextId, task polling (GetTask), and cancellation (CancelTask).
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from collections.abc import Iterator
from typing import Any, cast
from urllib.request import Request, urlopen

A2A_VERSION = "1.0"
DEFAULT_EXTENSIONS = "urn:interax:notification-timeline:v1,urn:interax:renderable-html:v1"


class InteraxA2AClient:
    """Lightweight JSON-RPC + SSE client for ``a2a_adapters``."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8766",
        *,
        token: str | None = None,
        extensions: str = DEFAULT_EXTENSIONS,
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token or os.environ.get("INTERAX_TOKEN") or None
        self.extensions = extensions
        self.timeout_s = timeout_s
        self._rpc_id = 0

    def _headers(self, *, accept: str = "application/json") -> dict[str, str]:
        headers = {
            "Accept": accept,
            "Content-Type": "application/json",
            "A2A-Version": A2A_VERSION,
        }
        if self.extensions:
            headers["A2A-Extensions"] = self.extensions
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def agent_card(self) -> dict[str, Any]:
        req = Request(
            f"{self.base_url}/.well-known/agent-card.json",
            headers=self._headers(),
            method="GET",
        )
        with urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _build_message_params(
        self,
        query: str,
        *,
        skill_hint: str | None = None,
        context_id: str | None = None,
        task_id: str | None = None,
        return_immediately: bool = False,
        message_id: str | None = None,
    ) -> dict[str, Any]:
        data: dict[str, Any] = {"query": query}
        if skill_hint:
            data["skill_hint"] = skill_hint
        message: dict[str, Any] = {
            "messageId": message_id or f"msg-{uuid.uuid4().hex[:12]}",
            "role": "ROLE_USER",
            "parts": [{"data": data, "mediaType": "application/json"}],
        }
        if context_id:
            message["contextId"] = context_id
        if task_id:
            message["taskId"] = task_id
        params: dict[str, Any] = {"message": message}
        if return_immediately:
            params["configuration"] = {"returnImmediately": True}
        return params

    def rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": self._next_id(), "method": method, "params": params}
        ).encode("utf-8")
        req = Request(
            f"{self.base_url}/a2a",
            data=payload,
            headers=self._headers(),
            method="POST",
        )
        with urlopen(req, timeout=self.timeout_s) as resp:
            body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        if "error" in body:
            raise RuntimeError(f"A2A {method} failed: {body['error']}")
        return body

    def send_message(
        self,
        query: str,
        *,
        skill_hint: str | None = None,
        context_id: str | None = None,
        task_id: str | None = None,
        return_immediately: bool = True,
    ) -> dict[str, Any]:
        params = self._build_message_params(
            query,
            skill_hint=skill_hint,
            context_id=context_id,
            task_id=task_id,
            return_immediately=return_immediately,
        )
        return self.rpc("SendMessage", params)

    def stream_message(
        self,
        query: str,
        *,
        skill_hint: str | None = None,
        context_id: str | None = None,
        task_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        params = self._build_message_params(
            query,
            skill_hint=skill_hint,
            context_id=context_id,
            task_id=task_id,
        )
        payload = json.dumps(
            {
                "jsonrpc": "2.0",
                "id": self._next_id(),
                "method": "SendStreamingMessage",
                "params": params,
            }
        ).encode("utf-8")
        req = Request(
            f"{self.base_url}/a2a",
            data=payload,
            headers=self._headers(accept="text/event-stream"),
            method="POST",
        )
        with urlopen(req, timeout=self.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                text = line[5:].strip()
                if not text:
                    continue
                yield json.loads(text)

    def get_task(self, task_id: str) -> dict[str, Any]:
        return self.rpc("GetTask", {"id": task_id})

    def cancel_task(self, task_id: str) -> dict[str, Any]:
        return self.rpc("CancelTask", {"id": task_id})


def _as_dict(value: Any) -> dict[str, Any] | None:
    return cast(dict[str, Any], value) if isinstance(value, dict) else None


def _as_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _extract_ids(event: dict[str, Any]) -> tuple[str | None, str | None]:
    result = _as_dict(event.get("result"))
    if result is None:
        return None, None
    task = _as_dict(result.get("task"))
    if task is not None:
        return _as_str(task.get("id")), _as_str(task.get("contextId"))
    status_update = _as_dict(result.get("statusUpdate"))
    if status_update is not None:
        return _as_str(status_update.get("taskId")), _as_str(status_update.get("contextId"))
    return _as_str(result.get("id")), _as_str(result.get("contextId"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Call Interax Work over A2A 1.0 (no voice needed)."
    )
    parser.add_argument("--url", default="http://127.0.0.1:8766", help="A2A adapter base URL")
    parser.add_argument("--token", default=None, help="Optional Bearer token (or INTERAX_TOKEN)")
    parser.add_argument("--skill", default="live-slides", help="Agent Card skill_hint")
    parser.add_argument("--query", default="制作两页太阳系科普幻灯片", help="Initial user request")
    parser.add_argument(
        "--followup", default="", help="Optional follow-up sent to the same context"
    )
    parser.add_argument("--cancel", action="store_true", help="Cancel the task right after submit")
    args = parser.parse_args(argv)

    client = InteraxA2AClient(args.url, token=args.token)
    card = client.agent_card()
    raw_skills = card.get("skills")
    skills: list[str] = []
    if isinstance(raw_skills, list):
        for entry in cast(list[Any], raw_skills):
            entry_dict = _as_dict(entry)
            skill_id = _as_str(entry_dict.get("id")) if entry_dict is not None else None
            if skill_id is not None:
                skills.append(skill_id)
    print(f"Connected to {card.get('name', 'Interax')} | skills: {skills}")

    if args.cancel:
        submitted = client.send_message(args.query, skill_hint=args.skill, return_immediately=True)
        task_id, context_id = _extract_ids(submitted)
        print(f"Submitted task={task_id} context={context_id}")
        if task_id:
            canceled = client.cancel_task(task_id)
            print("Cancel result:", json.dumps(canceled.get("result"), ensure_ascii=False))
        return 0

    context_id: str | None = None
    for event in client.stream_message(args.query, skill_hint=args.skill):
        _, cid = _extract_ids(event)
        context_id = cid or context_id
        print(json.dumps(event.get("result", event), ensure_ascii=False)[:240])

    if args.followup and context_id:
        print(f"\nSending follow-up on context={context_id}...")
        for event in client.stream_message(args.followup, context_id=context_id):
            print(json.dumps(event.get("result", event), ensure_ascii=False)[:240])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
