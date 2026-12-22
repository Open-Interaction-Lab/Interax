from collections.abc import AsyncIterator
from typing import cast

import httpx2
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from demo.server import create_demo
from tests.live_support import live_server


def test_demo_serves_the_shared_workbench_with_optional_lecture_controls() -> None:
    transport = TestClient(create_demo("http://127.0.0.1:8765"))
    with transport:
        client = cast(httpx2.Client, transport)
        response = client.get("/")
        assert response.status_code == 200
        assert 'id="plans"' in response.text
        assert 'id="canvas"' in response.text
        assert 'id="lecture"' in response.text
        assert 'app.src = "./app.js"' in response.text
        assert client.get("/lecture.js").status_code == 200


def test_shared_demo_serves_lecture_extension_assets() -> None:
    transport = TestClient(create_demo("http://127.0.0.1:8765"))
    with transport:
        client = cast(httpx2.Client, transport)
        response = client.get("/lecture.js")
        assert response.status_code == 200
        assert "class LecturePlayer" in response.text


async def test_live_lecture_demo_proxies_handout_upload_to_voice_service() -> None:
    received: list[tuple[str, bytes]] = []

    async def material(request: Request) -> JSONResponse:
        body = await request.body()
        received.append((request.url.query, body))
        if request.method == "GET":
            return JSONResponse({"enabled": True, "maxBytes": 1000})
        return JSONResponse({"name": "handout.pdf", "text": "讲义内容"})

    voice = Starlette(routes=[Route("/lecture/material", material, methods=["GET", "POST"])])
    async with live_server(voice) as voice_address:
        async with live_server(
            create_demo("http://127.0.0.1:8765", voice_backend=voice_address)
        ) as demo_address:
            client = httpx2.AsyncClient()
            async with client:
                offer = await client.get(f"{demo_address}/upload")
                uploaded = await client.post(
                    f"{demo_address}/upload?name=handout.pdf", content=b"%PDF"
                )

    assert offer.json() == {"enabled": True, "maxBytes": 1000}
    assert uploaded.json() == {"name": "handout.pdf", "text": "讲义内容"}
    assert received == [("", b""), ("name=handout.pdf", b"%PDF")]


def test_generic_demo_reports_material_service_as_unavailable() -> None:
    transport = TestClient(create_demo("http://127.0.0.1:8765"))
    with transport:
        client = cast(httpx2.Client, transport)
        assert client.get("/upload").status_code == 404


@pytest.mark.parametrize("declared", [False, True])
async def test_demo_stops_reading_an_oversized_upload(declared: bool) -> None:
    limit = 15 * 1024 * 1024

    async def body() -> AsyncIterator[bytes]:
        if declared:
            pytest.fail("The declared size is already over the limit")
        chunk = b"x" * (1024 * 1024)
        for _ in range(15):
            yield chunk
        yield b"x"
        pytest.fail("The proxy read more of the body after exceeding its limit")

    app = create_demo("http://127.0.0.1:8765", voice_backend="http://unused.invalid")
    async with app.router.lifespan_context(app):
        client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app))
        async with client:
            response = await client.post(
                "http://demo/upload",
                content=body(),
                headers={"Content-Length": str(limit + 1)} if declared else None,
            )

    assert response.status_code == 413
    assert response.json()["error"]
