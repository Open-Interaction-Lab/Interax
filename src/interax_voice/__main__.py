"""Run the voice frontend: ``python -m interax_voice --config interax.toml``."""

import argparse
import asyncio
import os
from collections.abc import Callable
from pathlib import Path

import aiohttp
import uvicorn
from fastapi import FastAPI

from interax_voice.config import VoiceConfig, load_config
from interax_voice.logs import setup_logging
from interax_voice.server import create_app, probe_asr_protocol


def main(
    *,
    config_type: type[VoiceConfig] = VoiceConfig,
    app_factory: Callable[[VoiceConfig], FastAPI] = create_app,
) -> None:
    parser = argparse.ArgumentParser(description="Interax Voice frontend server.")
    parser.add_argument(
        "--config",
        type=Path,
        help=(
            "TOML config file; defaults to INTERAX_VOICE_CONFIG, INTERAX_CONFIG, then interax.toml."
        ),
    )
    parser.add_argument("--host", help="Bind address; defaults to server.host from the config.")
    parser.add_argument("--port", type=int, help="Port; defaults to server.port from the config.")
    parser.add_argument(
        "--log-dir", type=Path, help="Log directory; defaults to log.dir from the config."
    )
    parser.add_argument(
        "--check-asr", action="store_true", help="Validate the configured ASR protocol and exit."
    )
    args = parser.parse_args()

    os.environ.setdefault("HF_HOME", str(Path.cwd() / ".checkpoints" / "huggingface"))
    config = load_config(args.config, config_type=config_type)
    if args.check_asr:

        async def _check_asr() -> dict[str, str | bool]:
            async with aiohttp.ClientSession() as http:
                return await probe_asr_protocol(http, config.asr)

        try:
            protocol = asyncio.run(_check_asr())
        except (aiohttp.ClientError, TimeoutError, KeyError, ValueError) as error:
            parser.exit(1, f"ASR {config.asr.provider} protocol validation failed: {error}\n")
        print(f"ASR {config.asr.provider} protocol verified at {protocol['url']}")
        return
    setup_logging(args.log_dir or Path(config.log.dir), config.log.level)
    uvicorn.run(
        app_factory(config),
        host=args.host or config.server.host,
        port=args.port or config.server.port,
        # Reverse proxies such as code-server's do not relay WebSocket pongs, so uvicorn's
        # keepalive closed every proxied session after 40 s (20 s ping + 20 s timeout).
        # The microphone streams continuously, so a dead client still ends the session.
        ws_ping_interval=None,
        ws_ping_timeout=None,
        # Keep uvicorn from installing its own handlers over the loguru intercept.
        log_config=None,
    )


if __name__ == "__main__":
    main()
