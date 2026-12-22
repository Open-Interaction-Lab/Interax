from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import httpx2
import pytest

from interax_work.config import load_config
from interax_work.harness.http import create_app
from interax_work.harness.service import SessionService

from .live_support import live_server

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.integration
async def test_real_quick_tools_and_incremental_http_delivery(
    tmp_path: Path, record_property: Any
) -> None:
    service = SessionService(
        load_config(ROOT / "interax.toml"), skill_root=ROOT / "skills", workspace_parent=tmp_path
    )
    async with live_server(create_app(service)) as backend:
        client = httpx2.AsyncClient(base_url=backend, timeout=120)
        async with client:
            started = perf_counter()
            events: list[dict[str, Any]] = []
            arrivals: list[float] = []
            async with client.stream(
                "POST",
                "/v1/quick-session",
                json={
                    "goal": "Use write_file to save note.txt containing INTERAX-QUICK-2718, "
                    "then use "
                    "read_file to read it. Include the exact file content in your answer, "
                    "then give 20 short numbered tips about incremental streaming."
                },
            ) as response:
                assert response.status_code == 200
                async for line in response.aiter_lines():
                    if line:
                        event = json.loads(line)
                        events.append(event)
                        if event["type"] == "text_delta":
                            arrivals.append(perf_counter() - started)
            metrics = {
                "first_text": arrivals[0],
                "incremental_span": arrivals[-1] - arrivals[0],
                "total": perf_counter() - started,
                "text_events": len(arrivals),
            }
            print(json.dumps(metrics))
            record_property("quick_latency", json.dumps(metrics))
            assert events[-1]["type"] == "completed", events[-1]
            assert "INTERAX-QUICK-2718" in events[-1]["output"]
            assert sum(event["type"] == "tool_called" for event in events) >= 2
            assert len(arrivals) >= 2
            assert metrics["first_text"] < 8
            assert metrics["incremental_span"] > 0.05
            assert list(tmp_path.iterdir()) == []
