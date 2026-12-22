"""VoxTurn turn-taking model behind a local HTTP API for the voice frontend.

    .venv-omni/bin/python src/omni_serving/voxturn_server.py --port 8007

GET /health reports the model; POST /v1/turn answers every question for each audio window.
See README "VoxTurn" for the one-time weight download.
"""

import argparse
import asyncio
import base64
import importlib.util
import threading
import time
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import uvicorn
from fastapi import FastAPI
from huggingface_hub import snapshot_download
from pydantic import BaseModel, ConfigDict, Field

MODEL_REPO = "AustinXiao/voxturn"
MODEL_REVISION = "fe3d4a319c4e74279544188bd0e8292325852dbc"  # v1, as evaluated
QUESTIONS = ("eot", "state4", "intent", "invalid", "resume")
# Every evaluation used the Chinese prompts; the model code defaults to English ones.
LANG = "zh"
MAX_BATCH = 4


class TurnModel(Protocol):
    def predict_batch(
        self, items: list[dict[str, Any]], questions: tuple[str, ...]
    ) -> list[dict[str, dict[str, float]]]: ...


class TurnItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Base64 little-endian 16-bit mono PCM at 16 kHz; the model hears the last 8 s.
    audio: str
    # "agent": the assistant is speaking now, the context of barge-in questions.
    speaker: Literal["user", "agent"] = "user"
    # Transcript of the user's words so far.
    text: str | None = None


class TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[TurnItem] = Field(min_length=1, max_length=MAX_BATCH)


def decode_audio(data: str) -> np.ndarray:
    """Base64 PCM16 -> float32 samples in [-1, 1]."""
    return np.frombuffer(base64.b64decode(data), dtype="<i2").astype(np.float32) / 32768


def create_app(model: TurnModel, info: dict[str, Any]) -> FastAPI:
    """The API around ``model``; calls run one at a time (the model replays shared CUDA graphs)."""
    lock = threading.Lock()
    app = FastAPI()

    def predict(items: list[dict[str, Any]]) -> tuple[list[dict[str, dict[str, float]]], float]:
        with lock:
            started = time.perf_counter()
            results = model.predict_batch(items, QUESTIONS)
            return results, (time.perf_counter() - started) * 1000

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True, **info}

    @app.post("/v1/turn")
    async def turn(request: TurnRequest) -> dict[str, Any]:
        items = [
            {"audio": decode_audio(it.audio), "lang": LANG, "speaker": it.speaker, "text": it.text}
            for it in request.items
        ]
        results, latency_ms = await asyncio.to_thread(predict, items)
        return {"results": results, "latency_ms": latency_ms}

    return app


def load_model() -> tuple[TurnModel, dict[str, Any]]:
    """VoxTurn from the pinned snapshot in the local HF cache, with its CUDA graphs captured."""
    path = Path(snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_files_only=True))
    # The model code ships inside the snapshot and is loaded from there, not copied into this repo.
    spec = importlib.util.spec_from_file_location("voxturn", path / "voxturn.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.VoxTurn.from_pretrained(str(path), device="cuda", fast=True)
    silence = np.zeros(16000, np.float32)
    # A transcript adds up to 64 tokens, which can move the sequence into the next length bucket.
    for size in range(1, MAX_BATCH + 1):
        for text in (None, "好" * 30, "好" * 90):
            items = [{"audio": silence, "lang": LANG, "speaker": "agent", "text": text}] * size
            model.predict_batch(items, QUESTIONS)
    info = {
        "model": MODEL_REPO,
        "revision": MODEL_REVISION,
        "questions": QUESTIONS,
        "lang": LANG,
        "device": str(model.head.weight.device),
    }
    return model, info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8007)
    args = parser.parse_args()
    model, info = load_model()
    uvicorn.run(create_app(model, info), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
