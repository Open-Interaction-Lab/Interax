"""Single-process ASGI application with standard A2A discovery and JSON-RPC."""

from __future__ import annotations

import hmac
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentExtension,
    AgentInterface,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.types import Message as ASGIMessage

from interax_work.harness.service import SessionService

from . import MESSAGE_IDEMPOTENCY_EXTENSION
from .artifacts import HTML_EXTENSION, PROFILE_EXTENSION
from .capabilities import application_skill, quick_answer_skill
from .extensions import ArtifactPublisher
from .handler import InteraxRequestHandler
from .notifications import EXTENSION, MEDIA_TYPE
from .runtime import AdapterRuntime
from .store import AdapterStore


class BearerMiddleware:
    """Deployment-wide bearer authentication without wrapping streaming responses."""

    def __init__(self, app: ASGIApp, token: str | None, extensions: tuple[str, ...] = ()) -> None:
        self.app = app
        self.token = token
        self.extensions = {
            PROFILE_EXTENSION,
            EXTENSION,
            HTML_EXTENSION,
            MESSAGE_IDEMPOTENCY_EXTENSION,
            *extensions,
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] == "http"
            and self.token
            and scope["path"] not in {"/health", "/.well-known/agent-card.json"}
        ):
            supplied = Headers(scope=scope).get("authorization", "")
            if not hmac.compare_digest(supplied.encode(), f"Bearer {self.token}".encode()):
                await JSONResponse(
                    {"error": "Authentication required"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )(scope, receive, send)
                return
        downstream = send
        enabled: set[str] = (
            {value.strip() for value in Headers(scope=scope).get("a2a-extensions", "").split(",")}
            & self.extensions
            if scope["type"] == "http"
            else set()
        )
        if enabled:

            async def confirmed(message: ASGIMessage) -> None:
                if message["type"] == "http.response.start":
                    message.setdefault("headers", []).append(
                        (b"a2a-extensions", ",".join(sorted(enabled)).encode())
                    )
                await downstream(message)

            send = confirmed
        await self.app(scope, receive, send)


def create_app(
    service: SessionService,
    *,
    database: Path,
    public_url: str,
    application: str | None = None,
    allow_quick_answer: bool = True,
    token: str | None = None,
    poll_interval: float = 0.2,
    artifact_publishers: tuple[ArtifactPublisher, ...] = (),
    on_shutdown: Sequence[Callable[[], Awaitable[None]]] = (),
) -> Starlette:
    """Create an application that owns the service and SQLite connection lifetime."""
    applications = [
        service.applications.get(name)
        for name in ((application,) if application else service.applications.names())
    ]
    # 管理 Task、steering、delegation、进度保存与订阅生命周期。
    runtime = AdapterRuntime(
        service,
        AdapterStore(database),
        public_url=public_url,
        application=application,
        allow_quick_answer=allow_quick_answer,
        poll_interval=poll_interval,
        artifact_publishers=artifact_publishers,
    )
    handler = InteraxRequestHandler(runtime)  # A2A 标准协议接口，组织返回方式
    # 请求经 SDK JSON-RPC 路由和 handler 到达 runtime.submit()。
    # runtime 创建 Task 或 steering，向 SessionService 提交 delegation。
    # _monitor() 将 STATUS 变化投影为 Task / Artifact；watch() 通知订阅者。
    # handler 交付更新，由官方 SDK 编码为 SSE。
    card = AgentCard(
        name="Interax Work",
        description=(
            f"Interax supports the {application} application. Select its published Skill ID. "
            "Continue work using the Context ID and steer active work using the Task ID."
            if not allow_quick_answer
            else "Use persistent skills for displayed or editable work and quick-answer for "
            "standalone text without IDs. Choose by delivery format, including for tables. "
            "Select a published skill via metadata.skill or JSON skill_hint. "
            f"New work defaults to {application or 'default'}. Continue with the Context ID "
            "or update an active task with the Task ID."
        ),
        version="0.1.0",
        supported_interfaces=[  # 指定实际通信方式
            AgentInterface(
                url=f"{public_url.rstrip('/')}/a2a",
                protocol_binding="JSONRPC",
                protocol_version="1.0",
            )
        ],  # 这里表示，客户端向 /a2a 发送请求，采用 JSON-RPC 绑定，遵循 A2A 1.0 协议版本
        capabilities=AgentCapabilities(
            streaming=True,
            extensions=[
                AgentExtension(
                    uri=MESSAGE_IDEMPOTENCY_EXTENSION,
                    description="Replay the same Message ID and content to recover its receipt",
                    required=False,
                ),
                AgentExtension(
                    uri=PROFILE_EXTENSION,
                    description="Artifact and task-state routing semantics v1",
                    required=False,
                ),
                AgentExtension(
                    uri=HTML_EXTENSION,
                    description="Automatically renderable HTML page collections; no page actions",
                    required=False,
                ),
                AgentExtension(
                    uri=EXTENSION,
                    description="JSONL notification timeline with info and respond levels",
                    required=False,
                ),
                *(
                    AgentExtension(
                        uri=publisher.uri, description=publisher.description, required=False
                    )
                    for publisher in artifact_publishers
                ),
            ],
        ),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain", "application/json", MEDIA_TYPE],
        skills=[
            *(
                application_skill(registered)
                for registered in applications
                if registered.name != "quick-answer"
            ),
            *([quick_answer_skill()] if allow_quick_answer else []),
        ],
    )
    if token:
        card.security_schemes["bearer"].CopyFrom(
            SecurityScheme(http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer"))
        )
        card.security_requirements.append(SecurityRequirement(schemes={"bearer": StringList()}))

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncGenerator[None, None]:
        await runtime.start()
        try:
            yield
        finally:
            first_hook_error: BaseException | None = None
            try:
                await runtime.close()
            finally:
                for hook in on_shutdown:
                    try:
                        await hook()
                    except BaseException as error:
                        if first_hook_error is None:
                            first_hook_error = error
            if first_hook_error is not None:
                raise first_hook_error

    # 非标准 A2A 路由，方便检查本服务是否能正常响应
    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ready"})

    # 非标准 A2A 路由，读取 Interax 深沉的文件，配合 Artifact 使用，页面的 baseUri 指向这里
    async def file(request: Request) -> Response:
        session_id = await runtime.store.session(request.path_params["context_id"])
        if session_id is None:
            return Response(status_code=404)
        try:
            path = await service.render_file(session_id, request.path_params["path"])
        except (KeyError, ValueError, FileNotFoundError):
            return Response(status_code=404)
        return FileResponse(
            path,
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "sandbox allow-scripts; default-src 'self' data: blob:; "
                "script-src 'unsafe-inline'; style-src 'self' 'unsafe-inline'",
            },
        )

    app = Starlette(
        routes=[
            *create_agent_card_routes(card),
            *create_jsonrpc_routes(handler, "/a2a"),
            Route("/health", health),
            Route("/files/{context_id}/{path:path}", file),
        ],
        middleware=[
            Middleware(
                BearerMiddleware,
                token=token,
                extensions=tuple(publisher.uri for publisher in artifact_publishers),
            )
        ],
        lifespan=lifespan,
    )
    app.state.a2a_runtime = runtime
    app.state.a2a_handler = handler
    return app
