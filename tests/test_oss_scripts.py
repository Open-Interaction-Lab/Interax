from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_bench_module() -> Any:
    path = ROOT / "scripts/model-services/bench-latency.py"
    spec = importlib.util.spec_from_file_location("bench_latency", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["bench_latency"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("system", "machine", "driver", "expected"),
    [
        ("Linux", "x86_64", "550.90.07", ("NVIDIA driver >= 580", "550.90.07")),
        ("Linux", "x86_64", "", ("NVIDIA driver >= 580", "unknown")),
        ("Linux", "x86_64", "580.00", ("libsndfile is missing",)),
        ("Linux", "aarch64", "580.00", ("requires Linux x86_64",)),
        ("Darwin", "x86_64", "580.00", ("requires Linux x86_64",)),
    ],
    ids=["old-driver", "empty-version", "minimum-driver", "unsupported-arch", "unsupported-os"],
)
def test_install_gpu_preflight(
    tmp_path: Path, system: str, machine: str, driver: str, expected: tuple[str, ...]
) -> None:
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(ROOT / "scripts/install-gpu.sh", scripts / "install-gpu.sh")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    # A supported driver reaches the next check. Stop there even on a GPU host.
    commands = {
        "uname": 'case "$1" in -s) echo "$TEST_SYSTEM" ;; -m) echo "$TEST_MACHINE" ;; esac',
        "nvidia-smi": 'echo "$TEST_DRIVER"',
        "ldconfig": "exit 1",
        "uv": "exit 1",
        "ffmpeg": "exit 1",
        "sox": "exit 1",
        "g++": "exit 1",
    }
    for name, command in commands.items():
        script = fake_bin / name
        script.write_text(f"#!/bin/sh\n{command}\n")
        script.chmod(0o755)

    res = subprocess.run(
        ["bash", "scripts/install-gpu.sh", "asr"],
        cwd=tmp_path,
        env={
            "PATH": f"{fake_bin}{os.pathsep}{os.defpath}",
            "TEST_SYSTEM": system,
            "TEST_MACHINE": machine,
            "TEST_DRIVER": driver,
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 1
    for message in expected:
        assert message in res.stderr


def test_gpu_helper_scripts_expose_help_and_validate_args() -> None:
    gpu_help = subprocess.run(
        ["bash", "scripts/install-gpu.sh", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "INTERAX_SKIP_DRIVER_CHECK" in gpu_help.stdout

    single_help = subprocess.run(
        ["bash", "scripts/model-services/start-gpu-single.sh", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--with-voxturn" in single_help.stdout

    bad = subprocess.run(
        ["bash", "scripts/model-services/start-gpu-single.sh", "--bogus"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 2
    assert (ROOT / "src/omni_serving/configs/qwen3_asr_single_gpu.yaml").is_file()


def test_bench_latency_probes_mock_services_and_formats_output(capsys: Any) -> None:
    deleted: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if self.path == "/v1/realtime/sessions":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"session_id":"sess-42"}')
                return
            if self.path == "/v1/audio/speech":
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.end_headers()
                self.wfile.write(b"\x00\x01" * 512)
                return
            self.send_response(404)
            self.end_headers()

        def do_DELETE(self) -> None:
            deleted.append(self.path)
            self.send_response(200)
            self.end_headers()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        bench = _load_bench_module()
        rc = bench.main(
            [
                "--config",
                "/nonexistent.toml",
                "--asr-url",
                f"http://127.0.0.1:{port}/v1/realtime/sessions",
                "--tts-url",
                f"http://127.0.0.1:{port}",
                "--voxturn-url",
                f"http://127.0.0.1:{port}",
                "--json",
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert [row["service"] for row in payload] == ["asr", "tts", "voxturn"]
        assert all(row["ok"] for row in payload)
        assert payload[0]["first_response_ms"] is not None
        assert payload[1]["first_response_ms"] is not None
        assert deleted == ["/v1/realtime/sessions/sess-42"]
    finally:
        server.shutdown()
        server.server_close()
