import pytest

pytest.importorskip("pipecat")

import asyncio
import base64
import json
import subprocess
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import aiohttp
import uvicorn
from aiohttp import web
from aiohttp.test_utils import TestServer
from fastapi import FastAPI, WebSocket
from loguru import logger
from pydantic import SecretStr
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from interax_voice import __main__ as voice_main
from interax_voice import server
from interax_voice.audio_debug import AudioCapture
from interax_voice.config import (
    A2AConfig,
    AgentConfig,
    ConversationConfig,
    LogConfig,
    RecordingConfig,
    TurnConfig,
    VoiceConfig,
)
from interax_voice.conversations import (
    Conversation,
    ConversationRecorder,
    ConversationStore,
    Turn,
    is_conversation_id,
)
from interax_voice.services import (
    DeepSeekLLMConfig,
    OpenAIASRConfig,
    OpenAILiveLLMConfig,
    OpenAITTSConfig,
    Qwen3TTSConfig,
    QwenRealtimeASRConfig,
)
from tests.voice.fakes import closed_port_url
from voice_mem.config import MemoryConfig


@pytest.fixture(autouse=True)
def in_tmp_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the default data directories, whose recordings startup purges, out of the real
    working directory; subprocesses inherit it too."""
    monkeypatch.chdir(tmp_path)


class FakeInterax:
    """A2A discovery and model-service health stand-in."""

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_get("/health", self.health)
        app.router.add_post("/v1/realtime/sessions", self.create_session)
        app.router.add_delete("/v1/realtime/sessions/probe", self.health)
        app.router.add_get("/.well-known/agent-card.json", self.health)
        return app

    async def create_session(self, request: web.Request) -> web.Response:
        return web.json_response({"session_id": "probe"})

    async def health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ready"})


async def test_audio_duplex_health_does_not_require_asr_or_tts() -> None:
    config = VoiceConfig(
        asr=QwenRealtimeASRConfig(health_url=closed_port_url()),
        tts=Qwen3TTSConfig(health_url=closed_port_url()),
        llm=OpenAILiveLLMConfig(api_key_env="OPENAI_API_KEY", use_external_asr=False),
    )

    async with aiohttp.ClientSession() as http:
        health = await server.check_upstreams(config, http)

    assert health["asr"]["checked"] is False
    assert health["tts"]["checked"] is False


@asynccontextmanager
async def serving(app: FastAPI) -> AsyncIterator[str]:
    """Run ``app`` on a free port, preserving process-wide logging configuration."""
    uvicorn_server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None, log_level=None)
    )
    task = asyncio.create_task(uvicorn_server.serve())
    while not uvicorn_server.started:
        assert not task.done(), "uvicorn exited during startup"
        await asyncio.sleep(0.01)
    port = uvicorn_server.servers[0].sockets[0].getsockname()[1]
    try:
        yield f"127.0.0.1:{port}"
    finally:
        uvicorn_server.should_exit = True
        await task


@asynccontextmanager
async def frontend(interax: FakeInterax) -> AsyncIterator[str]:
    """Frontend whose ASR is up (served by the fake), TTS down and Interax faked."""
    async with TestServer(interax.app()) as interax_server:
        interax_url = str(interax_server.make_url("")).rstrip("/")
        config = VoiceConfig(
            asr=QwenRealtimeASRConfig(
                url=f"{interax_url}/v1/realtime/sessions", health_url=f"{interax_url}/health"
            ),
            tts=Qwen3TTSConfig(health_url=f"{closed_port_url()}/health"),
            a2a=A2AConfig(agents={"interax": AgentConfig(url=interax_url)}),
            turn=TurnConfig(voxturn_url=closed_port_url()),
        )
        async with serving(server.create_app(config)) as address:
            yield address


async def test_health_reports_each_upstream():
    async with frontend(FakeInterax()) as address, aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/health") as response:
            assert response.status == 503
            body = await response.json()

    assert body["ok"] is False
    assert body["status"] == "error"
    assert body["upstreams"]["asr"]["ok"] is True
    assert body["upstreams"]["a2a:interax"]["ok"] is True
    assert body["upstreams"]["tts"]["ok"] is False
    assert body["upstreams"]["tts"]["url"].endswith("/health")
    assert "error" in body["upstreams"]["tts"]
    assert body["upstreams"]["llm"] == {"url": None, "ok": None, "checked": False}


async def test_health_ok_when_all_upstreams_up():
    async with TestServer(FakeInterax().app()) as upstream:
        url = str(upstream.make_url("")).rstrip("/")
        config = VoiceConfig(
            asr=QwenRealtimeASRConfig(
                url=f"{url}/v1/realtime/sessions", health_url=f"{url}/health"
            ),
            tts=Qwen3TTSConfig(health_url=f"{url}/health"),
            a2a=A2AConfig(agents={"interax": AgentConfig(url=url)}),
            turn=TurnConfig(voxturn_url=closed_port_url()),
        )
        async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
            async with http.get(f"http://{address}/health") as response:
                assert response.status == 200
                body = await response.json()

    assert body["ok"] is True
    assert body["status"] == "unchecked"
    assert body["unchecked"] == ["llm"]
    assert {name: result["ok"] for name, result in body["upstreams"].items()} == {
        "asr": True,
        "tts": True,
        "llm": None,
        "a2a:interax": True,
    }


@pytest.mark.parametrize("voxturn", ["up", "down", "unused"])
async def test_health_reports_voxturn_without_affecting_ok(voxturn: str):
    async with TestServer(FakeInterax().app()) as upstream:
        url = str(upstream.make_url("")).rstrip("/")
        turn = {
            "up": TurnConfig(voxturn_url=url),
            "down": TurnConfig(voxturn_url=closed_port_url()),
            "unused": TurnConfig(eot="smartturn", barge_in="lexicon"),
        }[voxturn]
        config = VoiceConfig(
            asr=QwenRealtimeASRConfig(
                url=f"{url}/v1/realtime/sessions", health_url=f"{url}/health"
            ),
            tts=Qwen3TTSConfig(health_url=f"{url}/health"),
            a2a=A2AConfig(agents={"interax": AgentConfig(url=url)}),
            turn=turn,
        )
        async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
            async with http.get(f"http://{address}/health") as response:
                assert response.status == 200
                body = await response.json()

    assert body["ok"] is True
    assert (body["voxturn"]["checked"], body["voxturn"]["ok"]) == {
        "up": (True, True),
        "down": (True, False),
        "unused": (False, None),
    }[voxturn]


async def test_health_skips_tts_without_health_url():
    async with TestServer(FakeInterax().app()) as upstream:
        url = str(upstream.make_url("")).rstrip("/")
        config = VoiceConfig(
            asr=QwenRealtimeASRConfig(
                url=f"{url}/v1/realtime/sessions", health_url=f"{url}/health"
            ),
            tts=OpenAITTSConfig(base_url="https://tts.invalid/v1", model="tts", voice="v"),
            a2a=A2AConfig(agents={"interax": AgentConfig(url=url)}),
            turn=TurnConfig(voxturn_url=closed_port_url()),
        )
        async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
            async with http.get(f"http://{address}/health") as response:
                assert response.status == 200
                body = await response.json()

    assert body["ok"] is True
    assert body["upstreams"]["tts"] == {"url": None, "ok": None, "checked": False}
    assert body["upstreams"]["asr"]["checked"] is True


async def test_health_fails_when_a_probed_service_is_down():
    async with TestServer(FakeInterax().app()) as upstream:
        url = str(upstream.make_url("")).rstrip("/")
        config = VoiceConfig(
            asr=QwenRealtimeASRConfig(health_url=f"{closed_port_url()}/health"),
            tts=Qwen3TTSConfig(health_url=None),
            a2a=A2AConfig(agents={"interax": AgentConfig(url=url)}),
            turn=TurnConfig(voxturn_url=closed_port_url()),
        )
        async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
            async with http.get(f"http://{address}/health") as response:
                assert response.status == 503
                body = await response.json()

    assert body["upstreams"]["asr"]["ok"] is False
    assert "ClientConnectorError" in body["upstreams"]["asr"]["error"]


async def test_startup_reports_missing_api_key_without_values(monkeypatch: pytest.MonkeyPatch):
    secret = "sk-test-secret-value"
    monkeypatch.delenv("INTERAX_VOICE_TEST_TTS_KEY", raising=False)
    monkeypatch.setenv("INTERAX_VOICE_TEST_LLM_KEY", secret)
    config = VoiceConfig(
        tts=OpenAITTSConfig(
            base_url="https://tts.invalid/v1",
            model="tts",
            voice="v",
            api_key_env="INTERAX_VOICE_TEST_TTS_KEY",
        ),
        llm=DeepSeekLLMConfig(api_key_env="INTERAX_VOICE_TEST_LLM_KEY"),
    )
    messages: list[tuple[str, str]] = []
    sink = logger.add(
        lambda message: messages.append((message.record["level"].name, str(message))),
        level="DEBUG",
    )
    try:
        async with serving(server.create_app(config)):
            pass
    finally:
        logger.remove(sink)

    errors = [text for level, text in messages if level == "ERROR"]
    assert len(errors) == 1
    assert (
        "tts API key is missing: set api_key in interax.toml or INTERAX_VOICE_TEST_TTS_KEY"
        in errors[0]
    )
    assert not [text for _, text in messages if secret in text]


async def test_startup_reports_missing_memory_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("INTERAX_VOICE_TEST_MEMORY_KEY", raising=False)
    monkeypatch.setattr(server, "MemoryStore", FakeMemoryStore)
    config = VoiceConfig(
        asr=QwenRealtimeASRConfig(health_url=None),
        tts=Qwen3TTSConfig(health_url=None),
        llm=DeepSeekLLMConfig(api_key_env=None),
        memory=MemoryConfig(enabled=True, api_key_env="INTERAX_VOICE_TEST_MEMORY_KEY"),
    )
    errors: list[str] = []
    sink = logger.add(lambda message: errors.append(str(message)), level="ERROR")
    try:
        async with serving(server.create_app(config)):
            pass
    finally:
        logger.remove(sink)

    [error] = errors
    assert (
        "Memory will be unavailable: API key is missing: set api_key in interax.toml or "
        "INTERAX_VOICE_TEST_MEMORY_KEY" in error
    )


async def test_startup_logs_unavailable_upstream():
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        async with frontend(FakeInterax()):
            pass
    finally:
        logger.remove(sink)

    unavailable = [m for m in messages if "unavailable" in m]
    assert len(unavailable) == 1
    assert "Upstream tts is unavailable" in unavailable[0]


@pytest.mark.parametrize("path", ["sdk/interax.js", "v1/sessions/s1/STATUS.md", "v1/sessions"])
async def test_native_proxy_is_not_exposed(path: str):
    async with frontend(FakeInterax()) as address, aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/interax/{path}") as response:
            assert response.status == 404


async def test_ws_client_reaches_run_session(monkeypatch: pytest.MonkeyPatch):
    sessions: list[VoiceConfig] = []

    async def fake_run_session(
        websocket: WebSocket,
        config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        assert isinstance(http, aiohttp.ClientSession)
        sessions.append(config)
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="INFO")
    try:
        async with frontend(FakeInterax()) as address:
            async with connect(f"ws://{address}/ws-client") as websocket:
                assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
                await websocket.send("bye")
    finally:
        logger.remove(sink)

    assert len(sessions) == 1
    assert any("Voice session ended" in message for message in messages)


async def test_index_explains_missing_build(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(server, "WEB_DIST", tmp_path / "dist")
    async with frontend(FakeInterax()) as address, aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/") as response:
            assert response.status == 503
            assert "npm run build" in await response.text()


async def test_serves_built_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    (tmp_path / "index.html").write_text("<!doctype html><title>voice</title>")
    (tmp_path / "main.js").write_text("console.log('voice');")
    monkeypatch.setattr(server, "WEB_DIST", tmp_path)
    async with frontend(FakeInterax()) as address, aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/") as response:
            assert response.status == 200
            assert response.content_type == "text/html"
        async with http.get(f"http://{address}/main.js") as response:
            assert response.status == 200
            assert await response.text() == "console.log('voice');"
        async with http.get(f"http://{address}/health") as response:
            assert response.content_type == "application/json"


def test_main_disables_websocket_ping(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    captured: dict[str, Any] = {}
    logging_args: list[tuple[Path, str]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(voice_main, "setup_logging", lambda *args: logging_args.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        ["interax_voice", "--config", str(tmp_path / "none.toml"), "--log-dir", str(tmp_path)],
    )
    voice_main.main()
    assert captured["ws_ping_interval"] is None
    assert captured["ws_ping_timeout"] is None
    assert captured["log_config"] is None
    assert logging_args == [(tmp_path, "INFO")]


class FakeMemoryStore:
    """MemoryStore stand-in for the memory endpoints; ``fail`` makes the open fail."""

    fail = False

    def __init__(self, config: MemoryConfig):
        self.config = config
        self.status = "starting"
        self.error = ""
        self.facts = {"m1": "用户住在北京"}
        self.cleared = 0
        self.closed = False

    async def open(self) -> None:
        if self.fail:
            self.status = "error"
            self.error = "LocalEntryNotFoundError: intfloat/multilingual-e5-small is not cached"
        else:
            self.status = "ready"

    async def close(self) -> None:
        self.closed = True

    async def list_items(self, limit: int) -> dict[str, Any]:
        left = [
            {"id": key, "text": text, "date": "", "slot": "daily_life", "hit": False}
            for key, text in self.facts.items()
        ]
        return {"status": "ready", "space": self.config.space, "left": left[:limit], "right": []}

    async def delete_left(self, memory_id: str) -> bool:
        return self.facts.pop(memory_id, None) is not None

    async def clear(self) -> Path:
        self.cleared += 1
        self.facts = {}
        return Path("data/voice_mem/trash/default-20261029-120000")


@asynccontextmanager
async def memory_frontend(
    monkeypatch: pytest.MonkeyPatch, *, enabled: bool = True, fail: bool = False
) -> AsyncIterator[tuple[str, FastAPI]]:
    """Frontend with memory on a FakeMemoryStore, and no probed upstream but Interax."""
    monkeypatch.setattr(server, "MemoryStore", FakeMemoryStore)
    monkeypatch.setattr(FakeMemoryStore, "fail", fail)
    async with TestServer(FakeInterax().app()) as upstream:
        config = VoiceConfig(
            asr=QwenRealtimeASRConfig(health_url=None),
            tts=Qwen3TTSConfig(health_url=None),
            a2a=A2AConfig(agents={"interax": AgentConfig(url=str(upstream.make_url("")))}),
            memory=MemoryConfig(enabled=enabled),
            turn=TurnConfig(voxturn_url=closed_port_url()),
        )
        app = server.create_app(config)
        async with serving(app) as address:
            yield address, app


@pytest.mark.parametrize(
    ("enabled", "fail", "status"),
    [(False, False, "disabled"), (True, False, "ready"), (True, True, "error")],
)
async def test_health_reports_memory_without_failing_the_voice(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, fail: bool, status: str
):
    async with memory_frontend(monkeypatch, enabled=enabled, fail=fail) as (address, app):
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://{address}/health") as response:
                assert response.status == 200
                body = await response.json()

    assert body["ok"] is True
    assert body["memory"]["status"] == status
    if fail:
        assert "not cached" in body["memory"]["error"]
    if enabled:
        assert app.state.memory.closed


def test_disabled_memory_does_not_load_voicemem():
    # A fresh interpreter, since other tests import the memory stack into this one.
    script = """
import asyncio, sys
from interax_voice import server
from interax_voice.config import A2AConfig, VoiceConfig
from interax_voice.services import Qwen3TTSConfig, QwenRealtimeASRConfig

config = VoiceConfig(
    asr=QwenRealtimeASRConfig(health_url=None),
    tts=Qwen3TTSConfig(health_url=None),
    a2a=A2AConfig(agents={}),
)
app = server.create_app(config)

async def main():
    async with app.router.lifespan_context(app):
        assert app.state.memory is None

asyncio.run(main())
print(sorted(m for m in ("voicemem.core", "torch", "mem0") if m in sys.modules))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"


async def test_memory_list_delete_and_clear(monkeypatch: pytest.MonkeyPatch):
    async with memory_frontend(monkeypatch) as (address, app), aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/memory") as response:
            listed = await response.json()
        async with http.delete(f"http://{address}/memory/left/m1") as response:
            assert response.status == 200
        async with http.delete(f"http://{address}/memory/left/m1") as response:
            assert response.status == 404
        async with http.post(f"http://{address}/memory/clear") as response:
            assert response.status == 200
            cleared = await response.json()

    assert listed["status"] == "ready" and listed["space"] == "default"
    assert [fact["text"] for fact in listed["left"]] == ["用户住在北京"]
    assert cleared == {"status": "ready", "trash": "data/voice_mem/trash/default-20261029-120000"}
    assert app.state.memory.cleared == 1


async def test_memory_endpoints_report_disabled(monkeypatch: pytest.MonkeyPatch):
    async with (
        memory_frontend(monkeypatch, enabled=False) as (address, _),
        aiohttp.ClientSession() as http,
    ):
        async with http.get(f"http://{address}/memory") as response:
            assert response.status == 200
            assert await response.json() == {"status": "disabled"}
        async with http.delete(f"http://{address}/memory/left/m1") as response:
            assert response.status == 409
            assert await response.json() == {"status": "disabled"}
        async with http.post(f"http://{address}/memory/clear") as response:
            assert response.status == 409


ID_A = "a" * 32
ID_B = "b" * 32
ID_C = "c" * 32


def saved_conversation(conversation_id: str, updated_at: str, num_turns: int) -> Conversation:
    return Conversation(
        id=conversation_id,
        title=f"对话 {conversation_id[0]}",
        created_at="2026-10-30T00:00:00+00:00",
        updated_at=updated_at,
        interax_session_id="s1",
        turns=[Turn(role="user", text=str(i)) for i in range(num_turns)],
    )


@asynccontextmanager
async def conversation_frontend(root: Path) -> AsyncIterator[str]:
    """Frontend that keeps its conversations under ``root``; upstream probing is disabled."""
    config = VoiceConfig(
        asr=QwenRealtimeASRConfig(health_url=None),
        tts=Qwen3TTSConfig(health_url=None),
        a2a=A2AConfig(agents={}),
        conversation=ConversationConfig(dir=str(root)),
    )
    async with serving(server.create_app(config)) as address:
        yield address


async def test_conversation_list_get_create_and_delete(tmp_path: Path):
    from interax_voice.jobs import JobStore

    store = ConversationStore(tmp_path)
    first = saved_conversation(ID_A, "2026-10-30T01:00:00+00:00", 2)
    first.jobs = [await JobStore().create(title="讲解", goal="两页", remind_in_seconds=60)]
    store.save(first)
    store.save(saved_conversation(ID_B, "2026-10-30T02:00:00+00:00", 5))
    store.path(ID_C).write_text("{not json", encoding="utf-8")
    async with conversation_frontend(tmp_path) as address, aiohttp.ClientSession() as http:
        base = f"http://{address}/conversations"
        async with http.get(base) as response:
            listed = (await response.json())["conversations"]
        async with http.get(f"{base}/{ID_A}") as response:
            assert response.status == 200
            record = await response.json()
        async with http.get(f"{base}/{'d' * 32}") as response:
            assert response.status == 404
        async with http.get(f"{base}/not-an-id") as response:
            assert response.status == 400
        async with http.get(f"{base}/{ID_C}") as response:
            assert response.status == 409
        async with http.post(base) as response:
            assert response.status == 201
            created = (await response.json())["id"]
        async with http.delete(f"{base}/{ID_A}") as response:
            assert response.status == 200
        async with http.delete(f"{base}/{ID_A}") as response:
            assert response.status == 404
        async with http.delete(f"{base}/not-an-id") as response:
            assert response.status == 400
        async with http.get(base) as response:
            remaining = (await response.json())["conversations"]

    assert [entry["id"] for entry in listed] == [ID_B, ID_A]
    assert listed[0] == {
        "id": ID_B,
        "title": "对话 b",
        "created_at": "2026-10-30T00:00:00+00:00",
        "updated_at": "2026-10-30T02:00:00+00:00",
        "interax_session_id": "s1",
        "application_state": {},
        "num_turns": 5,
    }
    from interax_voice.jobs.ui import job_view

    assert record == {
        **first.model_dump(exclude={"jobs", "owner"}),
        "jobs": [job_view(job) for job in first.jobs],
    }
    assert "reminder_id" not in record["jobs"][0]
    assert "references" not in record["jobs"][0]
    # A new id is only reserved; nothing is written until its first turn.
    assert is_conversation_id(created) and store.load(created) is None
    assert [entry["id"] for entry in remaining] == [ID_B]
    assert (tmp_path / "trash" / f"{ID_A}.json").exists()


async def test_ws_client_selects_the_conversation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    store = ConversationStore(tmp_path)
    store.save(saved_conversation(ID_A, "2026-10-30T01:00:00+00:00", 3))
    store.path(ID_C).write_text("{not json", encoding="utf-8")
    recorders: list[ConversationRecorder] = []

    async def fake_run_session(
        websocket: WebSocket,
        config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        recorders.append(recorder)
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with conversation_frontend(tmp_path) as address:
        for query in (f"?conversation={ID_A}", f"?conversation={ID_B}", ""):
            async with connect(f"ws://{address}/ws-client{query}") as websocket:
                assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
                await websocket.send("bye")
        with pytest.raises(InvalidStatus):
            async with connect(f"ws://{address}/ws-client?conversation=../voice_mem"):
                pass
        with pytest.raises(InvalidStatus):
            async with connect(f"ws://{address}/ws-client?conversation={ID_C}"):
                pass

    resumed, started, fresh = (recorder.conversation for recorder in recorders)
    assert resumed.id == ID_A and len(resumed.turns) == 3 and resumed.interax_session_id == "s1"
    assert started.id == ID_B and started.turns == [] and started.interax_session_id is None
    assert is_conversation_id(fresh.id) and fresh.id not in (ID_A, ID_B)
    # Connecting writes nothing; only finished turns do.
    assert sorted(path.name for path in tmp_path.glob("*.json")) == [f"{ID_A}.json", f"{ID_C}.json"]


async def test_connections_to_the_same_conversation_preserve_each_others_updates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def fake_run_session(
        websocket: WebSocket,
        config: VoiceConfig,
        http,
        memory,
        recorder: ConversationRecorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        await websocket.send_text("ready")
        while (command := await websocket.receive_text()) != "close":
            if command == "progress":
                await recorder.save_application_state("slides", {"page": 2})
            else:
                await recorder.add(Turn(role="user", text=command))
            await websocket.send_text("saved")

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with conversation_frontend(tmp_path) as address:
        url = f"ws://{address}/ws-client?conversation={ID_A}"
        async with connect(url) as first, connect(url) as second:
            async with asyncio.timeout(5):
                assert await first.recv() == await second.recv() == "ready"
                await first.send("first turn")
                assert await first.recv() == "saved"
                await second.send("progress")
                assert await second.recv() == "saved"
                saved = ConversationStore(tmp_path).load(ID_A)
                assert saved is not None
                assert [turn.text for turn in saved.turns] == ["first turn"]
                await first.send("second turn")
                assert await first.recv() == "saved"
                await first.send("close")
                await second.send("close")

    saved = ConversationStore(tmp_path).load(ID_A)
    assert saved is not None
    assert [turn.text for turn in saved.turns] == ["first turn", "second turn"]
    assert saved.application_state == {"slides": {"page": 2}}


async def test_each_visitor_has_only_their_own_conversations(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    async def fake_run_session(
        websocket: WebSocket,
        config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        await recorder.add(Turn(role="user", text="讲讲指针"))
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    store = ConversationStore(tmp_path)
    # A record from before visitors were kept apart belongs to nobody.
    store.save(saved_conversation(ID_A, "2026-10-30T01:00:00+00:00", 2))
    config = VoiceConfig(
        asr=QwenRealtimeASRConfig(health_url=None),
        tts=Qwen3TTSConfig(health_url=None),
        a2a=A2AConfig(agents={}),
        conversation=ConversationConfig(dir=str(tmp_path), per_visitor=True),
    )
    async with (
        serving(server.create_app(config)) as address,
        aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as one,
        aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True)) as other,
    ):
        base = f"http://{address}/conversations"
        async with one.post(base) as response:
            started = (await response.json())["id"]
            cookie = response.cookies[server.VISITOR_COOKIE]
        assert cookie["httponly"]
        headers = {"Cookie": f"{server.VISITOR_COOKIE}={cookie.value}"}
        url = f"ws://{address}/ws-client?conversation={started}"
        async with connect(url, additional_headers=headers) as websocket:
            assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
            await websocket.send("bye")

        async with one.get(base) as response:
            mine = (await response.json())["conversations"]
        async with other.get(base) as response:
            theirs = (await response.json())["conversations"]
        async with other.get(f"{base}/{started}") as response:
            read = response.status
        async with other.delete(f"{base}/{started}") as response:
            deleted = response.status
        with pytest.raises(InvalidStatus):
            async with connect(url):
                pass
        async with one.get(f"{base}/{started}") as response:
            record = await response.json()
        async with one.delete(f"{base}/{started}") as response:
            own_delete = response.status

    assert [entry["id"] for entry in mine] == [started] and "owner" not in mine[0]
    assert theirs == [] and (read, deleted) == (404, 404)
    assert record["turns"][0]["text"] == "讲讲指针" and "owner" not in record
    assert own_delete == 200


async def test_debug_audio_capture_records_sent_and_played_audio(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    captures: list[AudioCapture | None] = []

    async def fake_run_session(
        websocket: WebSocket,
        config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        captures.append(capture)
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    config = VoiceConfig(log=LogConfig(dir=str(tmp_path / "logs")))
    batch = {
        "start_frame": 2400,
        "sample_rate": 24000,
        "pcm": base64.b64encode(b"\x01\x00\x02\x00").decode(),
        "quanta": [[2400, 960, 2]],
        "pushes": [[2300, 960]],
        "marks": [2401],
    }
    async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
        async with connect(f"ws://{address}/ws-client?debug_audio=abcdef12") as websocket:
            assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
            await websocket.send("bye")
        async with http.post(f"http://{address}/debug/audio/abcdef12/played", json=batch) as r:
            assert r.status == 200
        async with http.post(f"http://{address}/debug/audio/unknown1/played", json=batch) as r:
            assert r.status == 404
        with pytest.raises(InvalidStatus):
            async with connect(f"ws://{address}/ws-client?debug_audio=../x"):
                pass

    directory = tmp_path / "logs" / "audio" / "abcdef12"
    assert captures[0] is not None and captures[0].directory == directory
    assert (directory / "played.s16le").read_bytes() == b"\x01\x00\x02\x00"
    played = json.loads((directory / "played.jsonl").read_text())
    assert played["marks"] == [2401] and played["offset"] == 0 and played["bytes"] == 4


async def test_ws_client_turn_schemes_apply_to_their_session_only(monkeypatch: pytest.MonkeyPatch):
    config = VoiceConfig()
    seen: list[tuple[str, str]] = []
    both_connected = asyncio.Event()

    async def fake_run_session(
        websocket: WebSocket,
        session_config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        seen.append((session_config.turn.eot, session_config.turn.barge_in))
        if len(seen) == 2:
            both_connected.set()
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with serving(server.create_app(config)) as address:
        async with (
            connect(f"ws://{address}/ws-client?eot=smartturn&barge_in=lexicon") as old,
            connect(f"ws://{address}/ws-client") as default,
        ):
            for websocket in (old, default):
                assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
            await asyncio.wait_for(both_connected.wait(), timeout=5)
            for websocket in (old, default):
                await websocket.send("bye")

    assert sorted(seen) == [("smartturn", "lexicon"), ("voxturn", "voxturn")]
    assert (config.turn.eot, config.turn.barge_in) == ("voxturn", "voxturn")


@pytest.mark.parametrize(
    "query, named",
    [
        ("?eot=foo", "eot"),
        ("?barge_in=words", "barge_in"),
        ("?eot=voxturn&barge_in=bar", "barge_in"),
        ("?vad_stop_secs=0", "vad_stop_secs"),
        ("?voxturn_eot_threshold=abc", "voxturn_eot_threshold"),
        ("?memory_audio=loud", "memory_audio"),
        ("?record=maybe", "record"),
        ("?language=fr", "language"),
    ],
)
async def test_ws_client_rejects_an_unknown_turn_scheme_with_a_reason(
    monkeypatch: pytest.MonkeyPatch, query: str, named: str
):
    async def fake_run_session(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("an invalid scheme must not start a session")

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with serving(server.create_app(VoiceConfig())) as address:
        async with connect(f"ws://{address}/ws-client{query}") as websocket:
            with pytest.raises(ConnectionClosed) as closed:
                await asyncio.wait_for(websocket.recv(), timeout=5)

    assert closed.value.rcvd is not None
    assert closed.value.rcvd.code == 1008
    kind = "session option" if named in ("memory_audio", "record", "language") else "turn setting"
    assert f"invalid {kind}" in closed.value.rcvd.reason
    assert named in closed.value.rcvd.reason


async def test_turn_schemes_reports_the_configured_defaults():
    config = VoiceConfig(turn=TurnConfig(eot="voxturn", barge_in="lexicon"))
    async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/turn-schemes") as response:
            assert response.status == 200
            body = await response.json()
    assert (body["eot"], body["barge_in"]) == ("voxturn", "lexicon")
    assert body["vad_stop_secs"] == 0.2 and body["voxturn_incomplete_timeout_s"] == 1.5
    assert body["memory_audio"] == "off"
    assert body["record"] == "on"
    assert "voxturn_url" not in body


@pytest.mark.parametrize(
    ("emotion", "voiceprint", "default"),
    [
        (False, False, "off"),
        (True, False, "emotion"),
        (False, True, "voiceprint"),
        (True, True, "both"),
    ],
)
async def test_the_memory_audio_default_follows_the_memory_config(
    emotion: bool, voiceprint: bool, default: str
):
    config = VoiceConfig(memory=MemoryConfig(emotion=emotion, voiceprint=voiceprint))
    async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/turn-schemes") as response:
            body = await response.json()
    assert body["memory_audio"] == default


async def test_ws_client_memory_audio_applies_to_its_session_only(
    monkeypatch: pytest.MonkeyPatch,
):
    config = VoiceConfig(memory=MemoryConfig(emotion=True))
    seen: dict[str, tuple[bool, bool]] = {}

    async def fake_run_session(
        websocket: WebSocket,
        session_config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        query = websocket.query_params.get("memory_audio", "default")
        seen[query] = (session_config.memory.emotion, session_config.memory.voiceprint)
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with serving(server.create_app(config)) as address:
        for query in ("", "?memory_audio=off", "?memory_audio=voiceprint", "?memory_audio=both"):
            async with connect(f"ws://{address}/ws-client{query}") as websocket:
                assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
                await websocket.send("bye")

    assert seen == {
        "default": (True, False),
        "off": (False, False),
        "voiceprint": (False, True),
        "both": (True, True),
    }
    assert (config.memory.emotion, config.memory.voiceprint) == (True, False)


@pytest.mark.parametrize("enabled", [True, False])
async def test_ws_client_record_applies_to_its_session_only(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
):
    config = VoiceConfig(recording=RecordingConfig(enabled=enabled))
    seen: dict[str, bool] = {}

    async def fake_run_session(
        websocket: WebSocket,
        session_config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        seen[websocket.query_params.get("record", "default")] = session_config.recording.enabled
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/turn-schemes") as response:
            assert (await response.json())["record"] == ("on" if enabled else "off")
        for query in ("", "?record=on", "?record=off"):
            async with connect(f"ws://{address}/ws-client{query}") as websocket:
                assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
                await websocket.send("bye")

    assert seen == {"default": enabled, "on": True, "off": False}
    assert config.recording.enabled is enabled


@pytest.mark.parametrize(
    ("enabled", "expected"),
    [
        (True, {"default": True, "on": True, "off": False}),
        (False, {"default": False, "on": False, "off": False}),
    ],
)
async def test_ws_client_cannot_turn_recording_on_without_client_override(
    monkeypatch: pytest.MonkeyPatch, enabled: bool, expected: dict[str, bool]
):
    config = VoiceConfig(recording=RecordingConfig(enabled=enabled, allow_client_override=False))
    seen: dict[str, bool] = {}

    async def fake_run_session(
        websocket: WebSocket,
        session_config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        seen[websocket.query_params.get("record", "default")] = session_config.recording.enabled
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with serving(server.create_app(config)) as address:
        for query in ("", "?record=on", "?record=off"):
            async with connect(f"ws://{address}/ws-client{query}") as websocket:
                assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
                await websocket.send("bye")

    assert seen == expected


async def test_ws_client_can_only_turn_memory_audio_off_without_client_audio(
    monkeypatch: pytest.MonkeyPatch,
):
    config = VoiceConfig(memory=MemoryConfig(emotion=True, allow_client_audio=False))
    seen: dict[str, tuple[bool, bool]] = {}

    async def fake_run_session(
        websocket: WebSocket,
        session_config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        query = websocket.query_params.get("memory_audio", "default")
        seen[query] = (session_config.memory.emotion, session_config.memory.voiceprint)
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with serving(server.create_app(config)) as address:
        for query in ("", "?memory_audio=off", "?memory_audio=voiceprint", "?memory_audio=both"):
            async with connect(f"ws://{address}/ws-client{query}") as websocket:
                assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
                await websocket.send("bye")

    assert seen == {
        "default": (True, False),
        "off": (False, False),
        "voiceprint": (False, False),
        "both": (True, False),
    }


async def test_startup_deletes_expired_recordings(tmp_path: Path):
    root = tmp_path / "recordings"
    expired = root / (date.today() - timedelta(days=32)).isoformat()
    recent = root / (date.today() - timedelta(days=3)).isoformat()
    for path in (expired, recent):
        (path / "120000-client").mkdir(parents=True)
    config = VoiceConfig(recording=RecordingConfig(dir=str(root), retention_days=31))
    async with serving(server.create_app(config)):
        for _ in range(100):
            if not expired.exists():
                break
            await asyncio.sleep(0.05)

    assert not expired.exists()
    assert recent.is_dir()


async def test_ws_client_applies_numeric_turn_settings(monkeypatch: pytest.MonkeyPatch):
    seen: list[TurnConfig] = []

    async def fake_run_session(
        websocket: WebSocket,
        session_config: VoiceConfig,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ) -> None:
        seen.append(session_config.turn)
        await websocket.send_text("session started")
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    query = "?vad_stop_secs=0.1&voxturn_recheck_s=0.05&voxturn_barge_consecutive=1"
    async with serving(server.create_app(VoiceConfig())) as address:
        async with connect(f"ws://{address}/ws-client{query}") as websocket:
            assert await asyncio.wait_for(websocket.recv(), timeout=5) == "session started"
            await websocket.send("bye")

    [turn] = seen
    assert (turn.vad_stop_secs, turn.voxturn_recheck_s, turn.voxturn_barge_consecutive) == (
        0.1,
        0.05,
        1,
    )


async def test_healthy_segment_asr_rejects_realtime_protocol() -> None:
    upstream_app = web.Application()
    upstream_app.router.add_get("/health", FakeInterax().health)
    async with TestServer(upstream_app) as upstream:
        url = str(upstream.make_url("")).rstrip("/")
        config = QwenRealtimeASRConfig(
            url=f"{url}/v1/realtime/sessions", health_url=f"{url}/health"
        )
        async with aiohttp.ClientSession() as http:
            assert (await server.probe_health(http, config.health_url))["ok"] is True
            health = await server.check_upstreams(VoiceConfig(asr=config), http)
            protocol = health["asr"]["protocol"]
    assert health["asr"]["ok"] is False
    assert protocol["ok"] is False
    assert "404" in str(protocol["error"])
    assert "qwen_realtime" in str(protocol["error"])


@pytest.mark.parametrize("language", [None, "zh"])
async def test_openai_asr_protocol_sends_wav_and_model(language: str | None) -> None:
    async def transcribe(request: web.Request) -> web.Response:
        fields = await request.post()
        assert fields["model"] == "deployed-asr"
        assert fields.get("language") == language
        audio = fields["file"]
        assert isinstance(audio, web.FileField)
        assert audio.file.read(4) == b"RIFF"
        return web.json_response({"text": ""})

    app = web.Application()
    app.router.add_post("/v1/audio/transcriptions", transcribe)
    async with TestServer(app) as upstream, aiohttp.ClientSession() as http:
        config = OpenAIASRConfig.model_validate(
            {
                "base_url": str(upstream.make_url("/v1")),
                "model": "deployed-asr",
                "language": language,
            }
        )
        result = await server.probe_asr_protocol(http, config)
    assert result["ok"] is True


async def test_cancelled_realtime_probe_releases_session() -> None:
    creating = asyncio.Event()
    finish_create = asyncio.Event()
    deleted = asyncio.Event()

    async def create_session(request: web.Request) -> web.Response:
        creating.set()
        await finish_create.wait()
        return web.json_response({"session_id": "probe"})

    async def delete_session(request: web.Request) -> web.Response:
        deleted.set()
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/sessions", create_session)
    app.router.add_delete("/sessions/probe", delete_session)
    async with TestServer(app) as upstream, aiohttp.ClientSession() as http:
        config = QwenRealtimeASRConfig(url=str(upstream.make_url("/sessions")))
        task = asyncio.create_task(server.probe_asr_protocol(http, config))
        await creating.wait()
        task.cancel()
        finish_create.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert deleted.is_set()


async def test_asr_protocol_reports_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INTERAX_TEST_ASR_KEY", raising=False)
    config = OpenAIASRConfig(
        base_url="http://127.0.0.1:1/v1", model="asr", api_key_env="INTERAX_TEST_ASR_KEY"
    )
    async with aiohttp.ClientSession() as http:
        with pytest.raises(ValueError, match="INTERAX_TEST_ASR_KEY"):
            await server.probe_asr_protocol(http, config)


@pytest.mark.parametrize("payload", [[], None, "invalid", {"session_id": ""}])
async def test_asr_protocol_rejects_malformed_response(payload: object) -> None:
    async def create_session(request: web.Request) -> web.Response:
        return web.json_response(payload)

    app = web.Application()
    app.router.add_post("/v1/realtime/sessions", create_session)
    async with TestServer(app) as upstream, aiohttp.ClientSession() as http:
        config = QwenRealtimeASRConfig(url=str(upstream.make_url("/v1/realtime/sessions")))
        with pytest.raises(ValueError, match="session_id"):
            await server.probe_asr_protocol(http, config)


async def test_live_with_external_asr_checks_asr_health() -> None:
    config = VoiceConfig(
        asr=QwenRealtimeASRConfig(health_url=closed_port_url()),
        tts=Qwen3TTSConfig(health_url=closed_port_url()),
        llm=OpenAILiveLLMConfig(api_key_env=None),
    )
    async with aiohttp.ClientSession() as http:
        health = await server.check_upstreams(config, http)
    assert health["asr"]["checked"] is True
    assert health["asr"]["ok"] is False
    assert health["tts"]["checked"] is False


async def test_reconnect_while_previous_connection_finishes_last_turn_preserves_turn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from interax_voice.config import ConversationConfig
    from interax_voice.conversations import ConversationStore, Turn, new_conversation

    store = ConversationStore(tmp_path)
    initial = new_conversation()
    initial.turns.append(Turn(role="user", text="first"))
    store.save(initial)

    first_connected = asyncio.Event()
    release_first = asyncio.Event()
    second_started = asyncio.Event()
    seen_recorders: list[Any] = []

    async def fake_run_session(
        websocket,
        config,
        http,
        memory,
        recorder,
        capture=None,
        application=None,
        conversation_language="en",
    ):
        seen_recorders.append(recorder)
        if len(seen_recorders) == 1:
            first_connected.set()
            await release_first.wait()
            await recorder.add(Turn(role="assistant", text="final from A"))
        else:
            second_started.set()
            await recorder.save_application_state("demo", {"page": 2})

    monkeypatch.setattr(server, "run_session", fake_run_session)
    config = VoiceConfig(conversation=ConversationConfig(dir=str(tmp_path)))
    app = server.create_app(config)
    async with serving(app) as address, aiohttp.ClientSession() as http:
        url = f"ws://{address}/ws-client?conversation={initial.id}"
        async with http.ws_connect(url):
            await first_connected.wait()
            async with http.ws_connect(url):
                release_first.set()
                await asyncio.wait_for(second_started.wait(), timeout=5)

    assert len(seen_recorders) == 2
    assert seen_recorders[0] is seen_recorders[1]
    saved = store.load(initial.id)
    assert saved is not None
    assert [turn.text for turn in saved.turns] == ["first", "final from A"]
    assert saved.application_state == {"demo": {"page": 2}}


@pytest.mark.parametrize(
    "query, expected", [("", "en"), ("?language=en", "en"), ("?language=zh", "zh")]
)
async def test_ws_client_initial_language_reaches_its_session(
    monkeypatch: pytest.MonkeyPatch, query: str, expected: str
) -> None:
    async def fake_run_session(
        websocket: WebSocket, *args: object, conversation_language: str, **kwargs: object
    ) -> None:
        await websocket.send_text(conversation_language)
        await websocket.receive_text()

    monkeypatch.setattr(server, "run_session", fake_run_session)
    async with serving(server.create_app(VoiceConfig())) as address:
        async with connect(f"ws://{address}/ws-client{query}") as websocket:
            assert await asyncio.wait_for(websocket.recv(), timeout=5) == expected
            await websocket.send("done")


async def test_health_identifies_unverified_live_access() -> None:
    config = VoiceConfig(
        llm=OpenAILiveLLMConfig(api_key=SecretStr("test-key"), use_external_asr=False),
        a2a=A2AConfig(agents={}),
        turn=TurnConfig(voxturn_url=closed_port_url()),
    )
    async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
        async with http.get(f"http://{address}/health") as response:
            assert response.status == 200
            body = await response.json()

    assert body["status"] == "unchecked"
    assert body["unchecked"] == ["llm"]
    assert body["upstreams"]["llm"]["checked"] is False
