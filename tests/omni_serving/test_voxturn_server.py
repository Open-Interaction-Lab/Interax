from __future__ import annotations

import base64
import importlib.util
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("numpy")
pytest.importorskip("fastapi")
pytest.importorskip("huggingface_hub")

import numpy as np
from fastapi.testclient import TestClient

SERVER = Path(__file__).parents[2] / "src" / "omni_serving" / "voxturn_server.py"
spec = importlib.util.spec_from_file_location("omni_voxturn_server", SERVER)
assert spec is not None and spec.loader is not None
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, Any]], tuple[str, ...]]] = []

    def predict_batch(
        self, items: list[dict[str, Any]], questions: tuple[str, ...]
    ) -> list[dict[str, dict[str, float]]]:
        self.calls.append((items, questions))
        return [{"eot": {"yes": 0.9, "no": 0.1}} for _ in items]


def pcm(seconds: float) -> str:
    return base64.b64encode(np.zeros(int(16000 * seconds), "<i2").tobytes()).decode()


def test_turn_forces_chinese_prompts_and_passes_speaker_and_text() -> None:
    model = FakeModel()
    client = TestClient(server.create_app(model, {"model": "fake"}))

    response = client.post(
        "/v1/turn",
        json={
            "items": [{"audio": pcm(0.5)}, {"audio": pcm(1.0), "speaker": "agent", "text": "不对"}]
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["results"] == [{"eot": {"yes": 0.9, "no": 0.1}}] * 2
    assert body["latency_ms"] >= 0
    items, questions = model.calls[0]
    assert questions == server.QUESTIONS
    assert [it["lang"] for it in items] == ["zh", "zh"]
    assert [it["speaker"] for it in items] == ["user", "agent"]
    assert [it["text"] for it in items] == [None, "不对"]
    assert len(items[1]["audio"]) == 16000
    assert items[1]["audio"].dtype == np.float32


def test_turn_rejects_bad_requests() -> None:
    client = TestClient(server.create_app(FakeModel(), {}))

    assert client.post("/v1/turn", json={"items": []}).status_code == 422
    too_many = {"items": [{"audio": pcm(0.1)}] * (server.MAX_BATCH + 1)}
    assert client.post("/v1/turn", json=too_many).status_code == 422
    bad_speaker = {"items": [{"audio": pcm(0.1), "speaker": "bot"}]}
    assert client.post("/v1/turn", json=bad_speaker).status_code == 422


def test_health_reports_the_model() -> None:
    client = TestClient(server.create_app(FakeModel(), {"model": "AustinXiao/voxturn"}))

    assert client.get("/health").json() == {"ok": True, "model": "AustinXiao/voxturn"}
