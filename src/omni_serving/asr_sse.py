"""Expose SGLang-Omni's realtime ASR WebSocket as an HTTP/SSE session API."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import aiohttp
import uvicorn
import websockets
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse


@dataclass
class RealtimeSession:
    websocket: Any
    events: asyncio.Queue[str | None] = field(default_factory=asyncio.Queue)
    reader: asyncio.Task[None] | None = None


def create_app(backend_url: str) -> FastAPI:
    sessions: dict[str, RealtimeSession] = {}
    sessions_lock = asyncio.Lock()

    async def close_session(session_id: str) -> None:
        async with sessions_lock:
            session = sessions.pop(session_id, None)
        if session is None:
            return
        if session.reader:
            session.reader.cancel()
            await asyncio.gather(session.reader, return_exceptions=True)
        try:
            await session.websocket.close()
        except websockets.exceptions.ConnectionClosed:
            pass
        await session.events.put(None)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        for session_id in list(sessions):
            await close_session(session_id)

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        try:
            async with aiohttp.ClientSession() as http:
                async with http.get(
                    backend_url.replace("/v1/realtime?intent=transcription", "/health"), timeout=2
                ) as response:
                    response.raise_for_status()
                    return {"ok": True, "backend": await response.json()}
        except (aiohttp.ClientError, TimeoutError) as error:
            raise HTTPException(
                status_code=503, detail=f"ASR backend unavailable: {error}"
            ) from error

    @app.post("/v1/realtime/sessions")
    async def create_session(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
            language = body.get("language")
            websocket = await websockets.connect(backend_url, open_timeout=10)
            async with AsyncExitStack() as opening:
                opening.push_async_callback(websocket.close)
                created = json.loads(await asyncio.wait_for(websocket.recv(), timeout=10))
                if created.get("type") != "session.created":
                    raise RuntimeError(f"unexpected initial event: {created!r}")
                await websocket.send(
                    json.dumps(
                        {
                            "type": "session.update",
                            "session": {"language": language, "turn_detection": None},
                        }
                    )
                )
                session_id = await register_session(RealtimeSession(websocket))
                opening.pop_all()
        except Exception as error:
            raise HTTPException(
                status_code=502, detail=f"Could not open ASR session: {error}"
            ) from error
        return {"session_id": session_id, "session": created.get("session", {})}

    async def register_session(session: RealtimeSession) -> str:
        session_id = uuid.uuid4().hex

        async def receive_events() -> None:
            try:
                async for message in session.websocket:
                    await session.events.put(str(message))
            except Exception as error:
                await session.events.put(
                    json.dumps(
                        {
                            "type": "error",
                            "error": {"code": "backend_disconnected", "message": str(error)},
                        }
                    )
                )
            finally:
                async with sessions_lock:
                    if sessions.get(session_id) is session:
                        sessions.pop(session_id, None)
                await session.events.put(None)

        async with sessions_lock:
            session.reader = asyncio.create_task(receive_events())
            sessions[session_id] = session
        return session_id

    def get_session(session_id: str) -> RealtimeSession:
        session = sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="ASR session not found")
        return session

    @app.get("/v1/realtime/sessions/{session_id}/events")
    async def events(session_id: str) -> StreamingResponse:
        session = get_session(session_id)

        async def stream():
            while True:
                try:
                    event = await asyncio.wait_for(session.events.get(), timeout=15)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if event is None:
                    return
                yield f"data: {event}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/realtime/sessions/{session_id}/audio")
    async def append_audio(session_id: str, request: Request) -> dict[str, bool]:
        session = get_session(session_id)
        audio = await request.body()
        if audio:
            await session.websocket.send(
                json.dumps(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(audio).decode("ascii"),
                    }
                )
            )
        return {"ok": True}

    @app.post("/v1/realtime/sessions/{session_id}/commit")
    async def commit(session_id: str) -> dict[str, bool]:
        await get_session(session_id).websocket.send(
            json.dumps({"type": "input_audio_buffer.commit"})
        )
        return {"ok": True}

    @app.post("/v1/realtime/sessions/{session_id}/done")
    async def finish_session(session_id: str) -> dict[str, bool]:
        session = get_session(session_id)
        try:
            await session.websocket.send(json.dumps({"type": "transcription.done"}))
        except websockets.exceptions.ConnectionClosed:
            pass
        await close_session(session_id)
        return {"ok": True}

    @app.delete("/v1/realtime/sessions/{session_id}")
    async def delete_session(session_id: str) -> dict[str, bool]:
        get_session(session_id)
        await close_session(session_id)
        return {"ok": True}

    return app


def main() -> None:
    import os

    host = os.environ.get("OMNI_HOST", "0.0.0.0")
    port = int(os.environ.get("OMNI_ASR_PORT", "8000"))
    backend_port = os.environ.get("OMNI_ASR_BACKEND_PORT", "8002")
    backend = f"ws://127.0.0.1:{backend_port}/v1/realtime?intent=transcription"
    uvicorn.run(create_app(backend), host=host, port=port, log_config=None)


if __name__ == "__main__":
    main()
