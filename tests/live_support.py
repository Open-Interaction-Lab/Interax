from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx2
import uvicorn
from playwright.async_api import Locator, Page
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import StreamingResponse
from starlette.routing import Route


async def click_scaled_frame(page: Page, target: Locator) -> None:
    await target.wait_for(state="visible")
    point = await target.evaluate(
        "node => { const rect = node.getBoundingClientRect(); "
        "return [rect.x + rect.width / 2, rect.y + rect.height / 2]; }"
    )
    handle = await target.element_handle()
    assert handle is not None
    frame = await handle.owner_frame()
    assert frame is not None
    while frame.parent_frame is not None:
        element = await frame.frame_element()
        geometry = await element.evaluate(
            "node => { const rect = node.getBoundingClientRect(); "
            "return [rect.x, rect.y, rect.width / node.offsetWidth, "
            "rect.height / node.offsetHeight, node.clientLeft, node.clientTop]; }"
        )
        point = [
            geometry[0] + (point[0] + geometry[4]) * geometry[2],
            geometry[1] + (point[1] + geometry[5]) * geometry[3],
        ]
        frame = frame.parent_frame
    await page.mouse.click(point[0], point[1])


@asynccontextmanager
async def live_server(app: Starlette) -> AsyncGenerator[str]:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=[sock]))

    async def ready() -> None:
        while not server.started:
            if task.done():
                await task
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(ready(), 10)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, 15)
        sock.close()


@asynccontextmanager
async def prefixed_proxy(target: str, prefix: str) -> AsyncGenerator[str]:
    client = httpx2.AsyncClient(timeout=300, trust_env=False)
    async with client:

        async def forward(request: Request) -> StreamingResponse:
            path = request.path_params.get("path", "")
            upstream = await client.send(
                client.build_request(
                    request.method,
                    f"{target}/{path}",
                    params=request.query_params,
                    content=await request.body(),
                    headers={
                        "Content-Type": request.headers.get("content-type", "application/json")
                    },
                ),
                stream=True,
            )

            async def chunks() -> AsyncGenerator[bytes]:
                try:
                    async for chunk in upstream.aiter_bytes():
                        yield chunk
                finally:
                    await upstream.aclose()

            headers = {
                name: value
                for name, value in upstream.headers.items()
                if name in {"content-type", "content-security-policy", "x-accel-buffering"}
            }
            return StreamingResponse(chunks(), status_code=upstream.status_code, headers=headers)

        app = Starlette(
            routes=[
                Route(path, forward, methods=["GET", "POST", "DELETE"])
                for path in (prefix, f"{prefix}/{{path:path}}")
            ]
        )
        async with live_server(app) as address:
            yield f"{address}{prefix}"
