"""HTTP transport for Session commands and read-only workspace observations."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from ..plans import project_path
from .service import SessionService

logger = logging.getLogger(__name__)


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _Create(_Body):
    skill: str | None = Field(default=None, min_length=1, max_length=64)
    application: str | None = Field(default=None, min_length=1, max_length=64)
    agentType: Literal["streaming", "coding"] = "streaming"


class _Goal(_Body):
    goal: str = Field(min_length=1, max_length=20_000)


class _QuickGoal(_Goal):
    application: str | None = Field(default=None, min_length=1, max_length=64)


class _Restore(_Body):
    pageId: int | None = Field(default=None, ge=0, strict=True)
    itemId: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9:._/-]{0,127}$")
    revision: int = Field(ge=0, strict=True)


def create_app(
    service: SessionService,
    *,
    token: str | None = None,
    origins: tuple[str, ...] = (),
    sdk_root: Path | None = None,
) -> Starlette:
    """Expose one deployment's service; its lifetime belongs to this application."""
    sdk = sdk_root or Path(__file__).with_name("browser")
    if not sdk.is_dir():
        sdk = Path(__file__).resolve().parents[3] / "src" / "interax_sdk"

    def descriptor(session: Any) -> dict[str, str | None]:
        return {
            **session.to_dict(),
            "statusUrl": f"/v1/sessions/{session.session_id}/STATUS.md",
            "filesUrl": f"/v1/sessions/{session.session_id}/files/",
        }

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ready"})

    async def skills(request: Request) -> Response:
        return JSONResponse({"skills": service.skills()})

    async def applications(request: Request) -> Response:
        return JSONResponse({"applications": service.applications_catalog()})

    async def create(request: Request) -> Response:
        if request.method in {"GET", "HEAD"}:
            return JSONResponse(
                {"sessions": [descriptor(entry) for entry in await service.sessions()]}
            )
        body = _Create.model_validate(await request.json())
        return JSONResponse(
            descriptor(
                await service.create_session(
                    body.skill, agent_type=body.agentType, application=body.application
                )
            ),
            status_code=201,
        )

    async def session(request: Request) -> Response:
        identity = request.path_params["session_id"]
        if request.method == "DELETE":
            await service.close_session(identity)
            return Response(status_code=204)
        return JSONResponse(descriptor(await asyncio.to_thread(service.session, identity)))

    async def open_session(request: Request) -> Response:
        return JSONResponse(
            descriptor(await service.open_session(request.path_params["session_id"]))
        )

    async def delegate(request: Request) -> Response:
        body = _Goal.model_validate(await request.json())
        identity = await service.delegate(request.path_params["session_id"], body.goal)
        return JSONResponse({"delegationId": identity}, status_code=202)

    async def restore(request: Request) -> Response:
        body = _Restore.model_validate(await request.json())
        if body.pageId is None:
            revision = await service.restore_content_item(
                request.path_params["session_id"], body.itemId, body.revision
            )
        else:
            revision = await service.restore_item(
                request.path_params["session_id"], body.pageId, body.itemId, body.revision
            )
        return JSONResponse({"activeRevision": revision})

    async def status(request: Request) -> Response:
        text = await service.status_text(request.path_params["session_id"])
        return Response(text, media_type="text/markdown; charset=utf-8")

    async def file(request: Request) -> Response:
        path = await service.render_file(
            request.path_params["session_id"], project_path(request.path_params["path"])
        )
        headers = {
            "X-Content-Type-Options": "nosniff",
            "Content-Security-Policy": (
                "sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; frame-src 'self' about:; img-src 'self' data: blob:; "
                "media-src 'self' data: blob:; font-src 'self' data:"
            ),
        }
        relative = request.path_params["path"]
        if relative.startswith("renderboard/items/") and path.suffix == ".html":
            content = await asyncio.to_thread(path.read_text, encoding="utf-8")
            return Response(
                '<base href="../../../pages/">' + content,
                media_type="text/html",
                headers=headers,
            )
        return FileResponse(path, headers=headers)

    async def quick(request: Request) -> Response:
        body = _QuickGoal.model_validate(await request.json())

        async def lines() -> AsyncIterator[str]:
            try:
                async for event in service.quick_session(body.goal, application=body.application):
                    yield json.dumps(event, ensure_ascii=False) + "\n"
            except Exception:
                logger.exception("Quick request failed")
                yield json.dumps({"type": "error", "message": "Quick request failed"}) + "\n"

        return StreamingResponse(
            lines(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"}
        )

    async def browser_sdk(request: Request) -> Response:
        name = request.path_params["name"]
        if name not in {"interax.js", "interax.d.ts"}:
            return JSONResponse({"error": "SDK file is absent"}, status_code=404)
        return FileResponse(
            sdk / name, media_type="text/javascript" if name.endswith(".js") else "text/plain"
        )

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await service.close()

    app = Starlette(
        routes=[
            Route("/health", health),
            Route("/sdk/{name}", browser_sdk),
            Route("/v1/skills", skills),
            Route("/v1/applications", applications),
            Route("/v1/sessions", create, methods=["GET", "POST"]),
            Route("/v1/sessions/{session_id}", session, methods=["GET", "DELETE"]),
            Route("/v1/sessions/{session_id}/open", open_session, methods=["POST"]),
            Route("/v1/sessions/{session_id}/delegations", delegate, methods=["POST"]),
            Route("/v1/sessions/{session_id}/renderboard/restore", restore, methods=["POST"]),
            Route("/v1/sessions/{session_id}/STATUS.md", status),
            Route("/v1/sessions/{session_id}/files/{path:path}", file),
            Route("/v1/quick-session", quick, methods=["POST"]),
        ],
        lifespan=lifespan,
    )

    async def boundary(request: Request, call_next: Any) -> Response:
        if token and request.url.path not in {"/health", "/sdk/interax.js", "/sdk/interax.d.ts"}:
            if not hmac.compare_digest(request.headers.get("authorization", ""), f"Bearer {token}"):
                return JSONResponse({"error": "Authentication required"}, status_code=401)
        try:
            response = await call_next(request)
        except (ValidationError, ValueError, json.JSONDecodeError):
            return JSONResponse({"error": "Request fields require valid values"}, status_code=400)
        except (KeyError, FileNotFoundError):
            return JSONResponse({"error": "Session or registered file is absent"}, status_code=404)
        except RuntimeError:
            return JSONResponse({"error": "Session operation is unavailable"}, status_code=409)
        return response

    app.add_middleware(BaseHTTPMiddleware, dispatch=boundary)
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(origins),
            allow_methods=["GET", "HEAD", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
        )

    async def response_headers(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    # Include boundary errors and CORS preflight responses in the header policy.
    app.add_middleware(BaseHTTPMiddleware, dispatch=response_headers)
    return app
