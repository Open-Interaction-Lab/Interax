#!/usr/bin/env python3
"""Measure local ASR, TTS, and VoxTurn health and first-response latency.

Uses standard HTTP requests so it runs cleanly in any Interax environment.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


def _loads_toml(text: str) -> dict[str, Any]:
    mod = importlib.import_module("tomllib" if sys.version_info >= (3, 11) else "tomli")
    return cast(dict[str, Any], mod.loads(text))


@dataclass
class ProbeResult:
    service: str
    endpoint: str
    ok: bool
    health_ms: float | None = None
    first_response_ms: float | None = None
    detail: str = ""


def _origin(url: str) -> str:
    parsed = urlsplit(url)
    scheme = {"ws": "http", "wss": "https"}.get(parsed.scheme, parsed.scheme)
    return urlunsplit((scheme, parsed.netloc, "", "", "")) if parsed.netloc else ""


def _auth_headers() -> dict[str, str]:
    token = os.environ.get("INF_API_KEY")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _http_get_ms(url: str, timeout_s: float) -> tuple[bool, float | None, str]:
    req = Request(url, headers=_auth_headers(), method="GET")
    t0 = time.perf_counter()
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            status = resp.status
            resp.read(256)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        if status == 200:
            return True, ms, "HTTP 200"
        return False, ms, f"HTTP {status}"
    except (OSError, URLError, HTTPError) as exc:
        return False, None, str(exc)


def probe_asr(
    url: str,
    health_url: str,
    *,
    language: str,
    skip_inference: bool,
    timeout_s: float,
) -> ProbeResult:
    ok, health_ms, detail = _http_get_ms(health_url, timeout_s)
    if not ok or skip_inference:
        return ProbeResult("asr", health_url, ok, health_ms=health_ms, detail=detail)
    headers = {"Content-Type": "application/json", **_auth_headers()}
    payload = json.dumps({"language": language}).encode("utf-8")
    req = Request(url, data=payload, headers=headers, method="POST")
    t0 = time.perf_counter()
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        session_ms = round((time.perf_counter() - t0) * 1000, 1)
        sid = body.get("session_id") or body.get("id")
        if sid:
            del_req = Request(f"{url.rstrip('/')}/{sid}", headers=_auth_headers(), method="DELETE")
            try:
                with urlopen(del_req, timeout=timeout_s):
                    pass
            except (OSError, URLError, HTTPError):
                pass
        return ProbeResult(
            "asr",
            url,
            True,
            health_ms=health_ms,
            first_response_ms=session_ms,
            detail="realtime session created & closed",
        )
    except (OSError, URLError, HTTPError, ValueError) as exc:
        return ProbeResult(
            "asr", url, False, health_ms=health_ms, detail=f"session probe failed: {exc}"
        )


def probe_tts(
    base_url: str,
    health_url: str,
    *,
    model: str,
    voice: str,
    text: str,
    skip_inference: bool,
    timeout_s: float,
) -> ProbeResult:
    ok, health_ms, detail = _http_get_ms(health_url, timeout_s)
    if not ok or skip_inference:
        return ProbeResult("tts", health_url, ok, health_ms=health_ms, detail=detail)
    speech_url = f"{base_url.rstrip('/')}/v1/audio/speech"
    payload = json.dumps(
        {
            "model": model,
            "input": text,
            "voice": voice,
            "response_format": "pcm",
            "stream": True,
        }
    ).encode("utf-8")
    req = Request(
        speech_url,
        data=payload,
        headers={"Content-Type": "application/json", **_auth_headers()},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urlopen(req, timeout=timeout_s) as resp:
            chunk = resp.read(1024)
            ttfa_ms = round((time.perf_counter() - t0) * 1000, 1)
        return ProbeResult(
            "tts",
            speech_url,
            bool(chunk),
            health_ms=health_ms,
            first_response_ms=ttfa_ms,
            detail=f"first audio chunk ({len(chunk)} B)" if chunk else "empty audio response",
        )
    except (OSError, URLError, HTTPError) as exc:
        return ProbeResult(
            "tts", speech_url, False, health_ms=health_ms, detail=f"speech probe failed: {exc}"
        )


def probe_voxturn(base_url: str, *, timeout_s: float) -> ProbeResult:
    health_url = f"{base_url.rstrip('/')}/health"
    ok, health_ms, detail = _http_get_ms(health_url, timeout_s)
    return ProbeResult("voxturn", health_url, ok, health_ms=health_ms, detail=detail)


def format_markdown(results: list[ProbeResult]) -> str:
    lines = [
        "| Service | Status | Health (ms) | First Response (ms) | Detail |",
        "| --- | --- | ---: | ---: | --- |",
    ]
    for r in results:
        status = "OK" if r.ok else "UNREACHABLE"
        h = f"{r.health_ms:.1f}" if r.health_ms is not None else "-"
        f = f"{r.first_response_ms:.1f}" if r.first_response_ms is not None else "-"
        lines.append(f"| {r.service} | {status} | {h} | {f} | {r.detail} |")
    return "\n".join(lines)


def _load_endpoints(config_path: Path | None) -> dict[str, Any]:
    if config_path is None or not config_path.is_file():
        return {}
    return _loads_toml(config_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark local Interax ASR, TTS, and VoxTurn service health and latency."
    )
    parser.add_argument(
        "--config", type=Path, default=Path("interax.toml"), help="Path to interax.toml"
    )
    parser.add_argument("--asr-url", default="", help="Override ASR realtime sessions URL")
    parser.add_argument("--tts-url", default="", help="Override TTS base URL")
    parser.add_argument("--voxturn-url", default="", help="Override VoxTurn base URL")
    parser.add_argument(
        "--tts-text",
        default="你好，正在测试本地语音合成的首包延迟。",
        help="Sample TTS sentence",
    )
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout in seconds")
    parser.add_argument(
        "--skip-inference", action="store_true", help="Only probe /health endpoints"
    )
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    args = parser.parse_args(argv)

    cfg = _load_endpoints(args.config)
    asr_cfg = cfg.get("asr", {})
    tts_cfg = cfg.get("tts", {})
    turn_cfg = cfg.get("turn", {})

    asr_url = args.asr_url or asr_cfg.get("url") or "http://127.0.0.1:8000/v1/realtime/sessions"
    asr_health = asr_cfg.get("health_url") or f"{_origin(asr_url)}/health"
    tts_base = args.tts_url or tts_cfg.get("base_url") or "http://127.0.0.1:8006"
    tts_health = tts_cfg.get("health_url") or f"{tts_base.rstrip('/')}/health"
    vox_base = args.voxturn_url or turn_cfg.get("voxturn_url") or "http://127.0.0.1:8007"

    results = [
        probe_asr(
            asr_url,
            asr_health,
            language=str(asr_cfg.get("language", "Chinese")),
            skip_inference=args.skip_inference,
            timeout_s=args.timeout,
        ),
        probe_tts(
            tts_base,
            tts_health,
            model=str(tts_cfg.get("model", "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice")),
            voice=str(tts_cfg.get("voice", "Vivian")),
            text=args.tts_text,
            skip_inference=args.skip_inference,
            timeout_s=args.timeout,
        ),
    ]
    if args.voxturn_url or any(
        turn_cfg.get(key, "voxturn") == "voxturn" for key in ("eot", "barge_in")
    ):
        results.append(probe_voxturn(vox_base, timeout_s=args.timeout))

    if args.as_json:
        print(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2))
    else:
        print(format_markdown(results))
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
