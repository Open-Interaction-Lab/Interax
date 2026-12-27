"""Run with ``python -m a2a_adapters --config interax.toml``."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Awaitable, Callable, Sequence
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn

from interax_work.config import InteraxConfig
from interax_work.harness import SessionService

from .extensions import ArtifactPublisher
from .server import create_app


def load_backend_config(path: Path) -> InteraxConfig:
    """The shared deployment file also carries the independent foreground settings."""
    tomllib = import_module("tomllib" if sys.version_info >= (3, 11) else "tomli")
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    data.pop("a2a_frontend", None)
    for section in (
        "server",
        "asr",
        "tts",
        "llm",
        "a2a",
        "turn",
        "log",
        "memory",
        "intent",
        "conversation",
        "recording",
        "search",
        "lecture",
    ):
        data.pop(section, None)
    return InteraxConfig.model_validate(data)


def main(
    *,
    artifact_publishers: tuple[ArtifactPublisher, ...] = (),
    application: str | None = None,
    allow_quick_answer: bool = True,
    skill_root: Path = Path("skills"),
    on_shutdown: Sequence[Callable[[], Awaitable[None]]] = (),
) -> None:
    parser = argparse.ArgumentParser(description="Interax Work A2A 1.0 server")
    parser.add_argument("--config", type=Path, default=Path("interax.toml"))
    parser.add_argument("--workspaces", type=Path, default=Path("workspaces"))
    parser.add_argument("--database", type=Path)
    parser.add_argument(
        "--application", default=application, choices=[application] if application else None
    )
    parser.add_argument("--skills", type=Path, default=skill_root)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--public-url", help="Client-accessible base URL used in Agent Card and artifacts"
    )
    args = parser.parse_args()
    token = os.environ.get("INTERAX_TOKEN")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and (not token or not args.public_url):
        parser.error("Public listening requires INTERAX_TOKEN and --public-url")
    host = f"[{args.host}]" if ":" in args.host else args.host
    public_url = args.public_url or f"http://{host}:{args.port}"
    parsed = urlsplit(public_url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.query
        or parsed.fragment
    ):
        parser.error("--public-url requires an HTTP(S) base URL")
    if not args.skills.is_dir():
        import interax_work

        args.skills = Path(interax_work.__file__).parent / "skills_builtin"
    service = SessionService(
        load_backend_config(args.config),
        skill_root=args.skills,
        workspace_parent=args.workspaces,
    )
    app = create_app(
        service,
        database=args.database or args.workspaces / ".a2a/state.sqlite3",
        public_url=public_url,
        application=args.application,
        allow_quick_answer=allow_quick_answer,
        token=token,
        artifact_publishers=artifact_publishers,
        on_shutdown=on_shutdown,
    )
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
