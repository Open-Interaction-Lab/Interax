"""Shared Workbench assets and same-origin streaming proxy to the Work backend."""

from __future__ import annotations

import argparse
import os
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

MAX_UPLOAD_BYTES = 15 * 1024 * 1024


def create_demo(
    backend: str, token: str | None = None, voice_backend: str | None = None
) -> Starlette:
    web = Path(__file__).with_name("web")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    client = httpx2.AsyncClient(base_url=backend.rstrip("/"), headers=headers, timeout=300)
    voice_client = (
        httpx2.AsyncClient(base_url=voice_backend.rstrip("/"), timeout=300)
        if voice_backend
        else None
    )

    async def proxy(request: Request) -> Response:
        path = request.path_params["path"]
        forwarded = {"Content-Type": request.headers.get("content-type", "application/json")}
        upstream = await client.send(
            client.build_request(
                request.method,
                f"/{path}",
                params=request.query_params,
                content=await request.body(),
                headers=forwarded,
            ),
            stream=True,
        )
        response_headers = {
            name: upstream.headers[name]
            for name in ("content-type", "content-security-policy", "x-content-type-options")
            if name in upstream.headers
        }
        response_headers.update({"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(
            chunks(), status_code=upstream.status_code, headers=response_headers
        )

    async def static(request: Request) -> Response:
        name = request.path_params.get("name", "index.html")
        if name not in {"index.html", "app.js", "lecture.js", "style.css"}:
            return Response("File is absent", status_code=404)
        return FileResponse(web / name, headers={"Cache-Control": "no-store"})

    async def upload(request: Request) -> Response:
        if voice_client is None:
            return Response("Material service is unavailable", status_code=404)
        too_large = {"error": "文件太大，最多 15 MB。"}
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_UPLOAD_BYTES:
            return JSONResponse(too_large, status_code=413)
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > MAX_UPLOAD_BYTES:
                return JSONResponse(too_large, status_code=413)
            body.extend(chunk)
        upstream = await voice_client.send(
            voice_client.build_request(
                request.method,
                "/lecture/material",
                params=request.query_params,
                content=bytes(body),
                headers={"Content-Type": request.headers.get("content-type", "application/pdf")},
            ),
            stream=True,
        )
        response_headers = {
            name: upstream.headers[name]
            for name in ("content-type", "content-security-policy", "x-content-type-options")
            if name in upstream.headers
        }
        response_headers["Cache-Control"] = "no-store"

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
            finally:
                await upstream.aclose()

        return StreamingResponse(
            chunks(), status_code=upstream.status_code, headers=response_headers
        )

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncGenerator[None]:
        try:
            yield
        finally:
            await client.aclose()
            if voice_client is not None:
                await voice_client.aclose()

    return Starlette(
        routes=[
            Route("/interax/{path:path}", proxy, methods=["GET", "POST", "DELETE"]),
            Route("/upload", upload, methods=["GET", "POST"]),
            Route("/", static),
            Route("/{name}", static),
        ],
        lifespan=lifespan,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Interax Work browser workbench")
    parser.add_argument("--backend", default="http://127.0.0.1:8765")
    parser.add_argument("--voice-backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if proxy_uri := os.environ.get("VSCODE_PROXY_URI"):
        address = proxy_uri.replace("{{port}}", str(args.port)).replace("{port}", str(args.port))
        print(f"Demo (VS Code proxy): {address}", flush=True)
    uvicorn.run(
        create_demo(args.backend, os.environ.get("INTERAX_TOKEN"), args.voice_backend),
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
