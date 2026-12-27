#!/usr/bin/env python3
"""Minimal bridge letting any OpenAI-compatible LLM drive Interax Work over A2A 1.0.

Demonstrates how an external text/chat LLM (DeepSeek, OpenAI, vLLM, etc.) can delegate
visual pages, animations, or follow-up edits to Interax Work via function calling.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, cast

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2a_client import InteraxA2AClient  # noqa: E402

A2A_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": (
                "Delegate a visual or multi-step task to the Interax Work A2A backend, "
                "or steer an existing conversation by passing context_id."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Task or follow-up instruction"},
                    "skill_hint": {
                        "type": "string",
                        "description": "Optional Agent Card skill id (e.g. live-slides, animation)",
                    },
                    "context_id": {
                        "type": "string",
                        "description": "Existing A2A contextId for follow-up edits",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_task",
            "description": "Inspect the current status and artifacts of an Interax A2A task.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_task",
            "description": "Cancel an active Interax A2A task.",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "string"}},
                "required": ["task_id"],
            },
        },
    },
]


class LLMA2ABridge:
    """Connects an OpenAI-compatible chat model to an Interax A2A backend."""

    def __init__(
        self,
        llm_client: Any,
        a2a_client: InteraxA2AClient,
        *,
        model: str,
        system_prompt: str | None = None,
    ) -> None:
        self.llm = llm_client
        self.a2a = a2a_client
        self.model = model
        self.messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": system_prompt
                or (
                    "You are a helpful assistant connected to an Interax Work A2A backend. "
                    "Use send_message to create or revise slides, diagrams, or demos, "
                    "get_task to check progress, and cancel_task when asked to stop."
                ),
            }
        ]

    def dispatch_tool(self, name: str, raw_arguments: str) -> str:
        try:
            args = json.loads(raw_arguments or "{}")
            if name == "send_message":
                result = self.a2a.send_message(
                    str(args["query"]),
                    skill_hint=args.get("skill_hint"),
                    context_id=args.get("context_id"),
                    return_immediately=True,
                )
            elif name == "get_task":
                result = self.a2a.get_task(str(args["task_id"]))
            elif name == "cancel_task":
                result = self.a2a.cancel_task(str(args["task_id"]))
            else:
                return json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)
            return json.dumps(result.get("result", result), ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            return json.dumps({"error": str(exc)}, ensure_ascii=False)

    def run_turn(self, user_text: str, *, max_tool_rounds: int = 4) -> str:
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(max_tool_rounds):
            response = self.llm.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=A2A_TOOLS,
            )
            msg = response.choices[0].message
            raw_calls = getattr(msg, "tool_calls", None)
            tool_calls: list[Any] = cast(list[Any], raw_calls) if raw_calls else []
            if not tool_calls:
                reply = str(msg.content or "")
                self.messages.append({"role": "assistant", "content": reply})
                return reply
            self.messages.append(
                {
                    "role": "assistant",
                    "content": str(msg.content or ""),
                    "tool_calls": [
                        {
                            "id": str(tc.id),
                            "type": "function",
                            "function": {
                                "name": str(tc.function.name),
                                "arguments": str(tc.function.arguments),
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                output = self.dispatch_tool(str(tc.function.name), str(tc.function.arguments))
                self.messages.append(
                    {"role": "tool", "tool_call_id": str(tc.id), "content": output}
                )
        return "Reached max tool rounds without a final assistant reply."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Drive Interax Work A2A from any OpenAI-compatible LLM."
    )
    parser.add_argument("--a2a-url", default="http://127.0.0.1:8766", help="A2A adapter URL")
    parser.add_argument(
        "--llm-base-url",
        default=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com"),
        help="OpenAI-compatible base URL",
    )
    parser.add_argument("--model", default="deepseek-flash", help="Chat model ID")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY") or "",
        help="LLM API key (defaults to DEEPSEEK_API_KEY or OPENAI_API_KEY)",
    )
    parser.add_argument("--prompt", required=True, help="User prompt to send to the LLM")
    args = parser.parse_args(argv)

    llm_client = OpenAI(base_url=args.llm_base_url, api_key=args.api_key or "missing-key")
    a2a_client = InteraxA2AClient(args.a2a_url)
    bridge = LLMA2ABridge(llm_client, a2a_client, model=args.model)
    print(bridge.run_turn(args.prompt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
