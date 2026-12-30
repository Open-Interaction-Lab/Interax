"""Lifecycle of a local ASR WebSocket during HTTP session creation."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("fastapi")

from websockets.asyncio.client import ClientConnection
from websockets.asyncio.server import ServerConnection, serve

from omni_serving import asr_sse

SESSIONS = "/v1/realtime/sessions"


def client_for(backend: str) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=asr_sse.create_app(backend)), base_url="http://test"
    )


@pytest.mark.parametrize(
    ("first_event", "status"),
    [("invalid JSON", 502), ('{"type":"error"}', 502), ('{"type":"session.created"}', 200)],
)
async def test_backend_connection_lifetime(first_event: str, status: int) -> None:
    closed = asyncio.Event()

    async def backend(socket: ServerConnection) -> None:
        await socket.send(first_event)
        await socket.wait_closed()
        closed.set()

    async with serve(backend, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        async with client_for(f"ws://127.0.0.1:{port}") as client:
            response = await client.post(SESSIONS, json={})
            assert response.status_code == status
            if status == 200:
                assert not closed.is_set()
                session_id = response.json()["session_id"]
                assert (await client.delete(f"{SESSIONS}/{session_id}")).status_code == 200
            # The server context would close any leaked connections on exit.
            await asyncio.wait_for(closed.wait(), timeout=2)


async def test_cancelled_handshake_closes_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    reading = asyncio.Event()

    async def wait_for_event() -> str:
        reading.set()
        return await asyncio.Future[str]()

    socket = AsyncMock(spec=ClientConnection)
    socket.recv.side_effect = wait_for_event
    monkeypatch.setattr(asr_sse.websockets, "connect", AsyncMock(return_value=socket))
    async with client_for("ws://backend") as client:
        request = asyncio.create_task(client.post(SESSIONS, json={}))
        await asyncio.wait_for(reading.wait(), timeout=2)
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    socket.close.assert_awaited_once()


@pytest.mark.parametrize("stage", ["recv", "send"])
async def test_failed_handshake_closes_backend(stage: str, monkeypatch: pytest.MonkeyPatch) -> None:
    socket = AsyncMock(spec=ClientConnection)
    socket.recv.return_value = '{"type":"session.created"}'
    if stage == "recv":
        socket.recv.side_effect = TimeoutError
    else:
        socket.send.side_effect = OSError("send failed")
    monkeypatch.setattr(asr_sse.websockets, "connect", AsyncMock(return_value=socket))
    async with client_for("ws://backend") as client:
        response = await client.post(SESSIONS, json={})
    assert response.status_code == 502
    socket.close.assert_awaited_once()
