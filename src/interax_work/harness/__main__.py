"""Deployment entry point: python -m interax_work.harness."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn

from ..config import load_config
from .http import create_app
from .service import SessionService


def main() -> None:
    parser = argparse.ArgumentParser(description="Interax Work native HTTP service")
    parser.add_argument("--config", type=Path, default=Path("interax.toml"))
    parser.add_argument(
        "--skills",
        type=Path,
        default=Path("skills")
        if Path("skills").is_dir()
        else Path(__file__).parents[1] / "skills_builtin",
    )
    parser.add_argument("--workspaces", type=Path, default=Path("workspaces"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--origin", action="append", default=[])
    args = parser.parse_args()
    token = os.environ.get("INTERAX_TOKEN")
    if args.host not in {"127.0.0.1", "localhost", "::1"} and not token:
        parser.error("Public listening requires INTERAX_TOKEN")
    service = SessionService(
        load_config(args.config), skill_root=args.skills, workspace_parent=args.workspaces
    )
    uvicorn.run(
        create_app(service, token=token, origins=tuple(args.origin)), host=args.host, port=args.port
    )


if __name__ == "__main__":
    main()
