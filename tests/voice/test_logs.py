import pytest

pytest.importorskip("pipecat")

import logging
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from loguru import logger
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from interax_voice import logs
from interax_voice.logs import (
    InterceptHandler,
    drop_polling_access,
    setup_logging,
)

LINE = re.compile(r"^(INFO|WARNING|ERROR|DEBUG) \d\d-\d\d \d\d:\d\d:\d\d \[\w+\.py:\d+\] ")


@pytest.fixture(autouse=True)
def restore_logging() -> Iterator[None]:
    uvicorn = logging.getLogger("uvicorn")
    uvicorn_handlers = uvicorn.handlers[:]
    uvicorn_propagate = uvicorn.propagate
    uvicorn_level = uvicorn.level
    uvicorn_disabled = uvicorn.disabled
    access = logging.getLogger("uvicorn.access")
    access_handlers = access.handlers[:]
    access_propagate = access.propagate
    access_level = access.level
    access_disabled = access.disabled
    yield
    logger.remove()
    logger.add(sys.stderr)
    root = logging.getLogger()
    for handler in root.handlers[:]:
        if isinstance(handler, InterceptHandler):
            root.removeHandler(handler)
    root.setLevel(logging.WARNING)
    uvicorn.handlers = uvicorn_handlers
    uvicorn.propagate = uvicorn_propagate
    uvicorn.setLevel(uvicorn_level)
    uvicorn.disabled = uvicorn_disabled
    access.handlers = access_handlers
    access.propagate = access_propagate
    access.setLevel(access_level)
    access.disabled = access_disabled
    access.removeFilter(drop_polling_access)


def read_log(path: Path) -> list[str]:
    """Close the sinks so everything written reaches the file, then return its lines."""
    logger.remove()
    return path.read_text(encoding="utf-8").splitlines()


def test_creates_missing_directory(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs" / "interax_voice"
    log_file = setup_logging(log_dir, "INFO")
    assert log_file.parent == log_dir
    assert re.fullmatch(r"voice-\d{8}-\d{6}\.log", log_file.name)
    assert log_file.is_file()


def test_keeps_newest_ten_and_spares_other_files(tmp_path: Path) -> None:
    old = [tmp_path / f"voice-20260101-0000{index:02d}.log" for index in range(12)]
    for index, path in enumerate(old):
        path.write_text("old\n")
        os.utime(path, (1_000_000 + index, 1_000_000 + index))
    (tmp_path / "asr-20260101-000000.log").write_text("asr\n")
    (tmp_path / "notes.txt").write_text("keep\n")
    # The oldest name matching voice-*.log, but a symlink: cleanup must leave it alone.
    link = tmp_path / "voice-20250101-000000.log"
    link.symlink_to("notes.txt")
    os.utime(link, (1, 1))
    os.utime(link, (1, 1), follow_symlinks=False)

    log_file = setup_logging(tmp_path, "INFO")

    remaining = sorted(path for path in tmp_path.glob("voice-*.log") if not path.is_symlink())
    assert len(remaining) == 10
    assert log_file in remaining
    assert remaining[:-1] == old[3:]
    assert link.is_symlink()
    assert (tmp_path / "asr-20260101-000000.log").exists()
    assert (tmp_path / "notes.txt").read_text() == "keep\n"


def test_latest_points_at_second_run(tmp_path: Path) -> None:
    first = setup_logging(tmp_path, "INFO")
    time.sleep(1.05)  # file names have one-second resolution
    second = setup_logging(tmp_path, "INFO")
    assert first != second
    assert len(list(tmp_path.glob("voice-*.log"))) == 2
    latest = tmp_path / "voice.latest.log"
    assert latest.is_symlink()
    assert latest.resolve() == second.resolve()
    assert not list(tmp_path.glob(".voice.latest.*"))


def test_stdlib_and_loguru_share_the_format(tmp_path: Path) -> None:
    log_file = setup_logging(tmp_path, "INFO")
    logging.getLogger("some.library").warning("from stdlib")
    logger.info("from loguru")
    lines = read_log(log_file)
    stdlib = next(line for line in lines if line.endswith("from stdlib"))
    loguru_line = next(line for line in lines if line.endswith("from loguru"))
    for line in (stdlib, loguru_line):
        assert LINE.match(line), line
        assert "[test_logs.py:" in line, line
    assert stdlib.startswith("WARNING ")


def test_info_level_drops_debug(tmp_path: Path) -> None:
    log_file = setup_logging(tmp_path, "INFO")
    logger.debug("loguru debug")
    logging.getLogger("some.library").debug("stdlib debug")
    logger.info("visible")
    text = "\n".join(read_log(log_file))
    assert "visible" in text
    assert "debug" not in text


def test_tracebacks_do_not_dump_local_variables(tmp_path: Path) -> None:
    log_file = setup_logging(tmp_path, "INFO")
    api_key = "sk-not-a-real-key"
    try:
        raise RuntimeError(f"request failed for a key of length {len(api_key)}")
    except RuntimeError:
        logger.exception("Upstream call failed")
    text = "\n".join(read_log(log_file))
    assert "Upstream call failed" in text
    assert "RuntimeError" in text
    assert api_key not in text


def test_debug_level_keeps_debug(tmp_path: Path) -> None:
    log_file = setup_logging(tmp_path, "DEBUG")
    logger.debug("loguru debug")
    logging.getLogger("some.library").debug("stdlib debug")
    lines = read_log(log_file)
    assert any(line.startswith("DEBUG ") and line.endswith("loguru debug") for line in lines)
    assert any(line.startswith("DEBUG ") and line.endswith("stdlib debug") for line in lines)


def test_access_filter_drops_successful_polling(tmp_path: Path) -> None:
    log_file = setup_logging(tmp_path, "INFO")
    access = logging.getLogger("uvicorn.access")
    for method, path, status in [
        ("GET", "/health", 304),
        ("GET", "/health", 200),
        ("GET", "/health?t=1", 200),
        ("GET", "/health", 502),
        ("POST", "/health", 200),
        ("GET", "/", 200),
    ]:
        access.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", method, path, "1.1", status)
    lines = [line for line in read_log(log_file) if "HTTP/1.1" in line]
    assert [line.split("] ", 1)[1] for line in lines] == [
        '127.0.0.1:5000 - "GET /health HTTP/1.1" 502',
        '127.0.0.1:5000 - "POST /health HTTP/1.1" 200',
        '127.0.0.1:5000 - "GET / HTTP/1.1" 200',
    ]


def test_access_filter_drops_successful_memory_polling(tmp_path: Path) -> None:
    log_file = setup_logging(tmp_path, "INFO")
    access = logging.getLogger("uvicorn.access")
    for method, path, status in [("GET", "/memory", 200), ("POST", "/memory/clear", 200)]:
        access.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", method, path, "1.1", status)
    lines = [line for line in read_log(log_file) if "HTTP/1.1" in line]
    assert [line.split("] ", 1)[1] for line in lines] == [
        '127.0.0.1:5000 - "POST /memory/clear HTTP/1.1" 200'
    ]


def test_setup_logging_redirects_uvicorn_owned_access_handlers(tmp_path: Path) -> None:
    uvicorn = logging.getLogger("uvicorn")
    uvicorn.handlers = [logging.NullHandler()]
    uvicorn.propagate = False
    access = logging.getLogger("uvicorn.access")
    access.handlers = [logging.NullHandler()]
    access.propagate = False
    access.disabled = True

    log_file = setup_logging(tmp_path, "INFO")
    access.info('%s - "%s %s HTTP/%s" %d', "127.0.0.1:5000", "POST", "/work", "1.1", 200)

    assert any("/work HTTP/1.1" in line for line in read_log(log_file))


def test_rotation_keeps_the_voice_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(logs, "ROTATION", "1 KB")
    setup_logging(tmp_path, "INFO")
    for index in range(40):
        logger.info(f"line {index} " + "x" * 80)
    logger.remove()
    files = list(tmp_path.glob("voice-*.log"))
    assert len(files) > 1
    assert all(path.stat().st_size < 1200 for path in files)


class HealthyUpstream(BaseHTTPRequestHandler):
    """Answers every ``/health`` probe of the ASR, TTS and Interax upstreams with 200."""

    def do_GET(self) -> None:
        self.send_response(200 if self.path in {"/health", "/.well-known/agent-card.json"} else 404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = b'{"session_id":"probe"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_DELETE(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_status(url: str) -> int:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as error:
        return error.code


def test_server_writes_uvicorn_logs_in_the_new_format(tmp_path: Path) -> None:
    upstream = ThreadingHTTPServer(("127.0.0.1", 0), HealthyUpstream)
    threading.Thread(target=upstream.serve_forever, daemon=True).start()
    upstream_url = f"http://127.0.0.1:{upstream.server_address[1]}"
    # Without an LLM key each /ws-client session ends right after it is accepted.
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("INTERAX_VOICE") and key != "DEEPSEEK_API_KEY"
    }
    env |= {
        "INTERAX_VOICE_ASR_HEALTH_URL": f"{upstream_url}/health",
        "INTERAX_VOICE_ASR_URL": f"{upstream_url}/v1/realtime/sessions",
        "INTERAX_VOICE_TTS_BASE_URL": upstream_url,
        "INTERAX_VOICE_INTERAX_BASE_URL": upstream_url,
    }
    config_path = tmp_path / "voice.toml"
    config_path.write_text(f'[a2a.agents.interax]\nurl = "{upstream_url}"\n')
    port = free_port()
    log_dir = tmp_path / "voice-logs"
    process = subprocess.Popen(
        [sys.executable, "-m", "interax_voice", "--config", str(config_path)]
        + ["--host", "127.0.0.1", "--port", str(port), "--log-dir", str(log_dir)],
        env=env,
        # The default data directories, whose recordings startup purges, go under tmp_path.
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 60
        while True:
            assert process.poll() is None, "voice frontend exited during startup"
            try:
                if http_status(f"{base}/health") == 200:
                    break
            except urllib.error.URLError:
                pass
            assert time.monotonic() < deadline, "voice frontend did not start"
            time.sleep(0.2)
        http_status(f"{base}/")
        with connect(f"ws://127.0.0.1:{port}/ws-client", open_timeout=10) as websocket:
            with pytest.raises(ConnectionClosed):
                websocket.recv(timeout=30)
    finally:
        process.send_signal(signal.SIGINT)
        process.wait(timeout=30)
        upstream.shutdown()

    text = (log_dir / "voice.latest.log").read_text(encoding="utf-8")
    lines = text.splitlines()
    assert any(LINE.match(line) and "Uvicorn running on" in line for line in lines)
    assert re.search(r'^INFO .*\] 127\.0\.0\.1:\d+ - "GET / HTTP/1\.1" \d+$', text, re.M)
    assert '"GET /health' not in text
    assert "INFO:     " not in text
    accepted = next(
        index for index, line in enumerate(lines) if '"WebSocket /ws-client" [accepted]' in line
    )
    assert re.match(r"^INFO .*\] 127\.0\.0\.1:\d+ - ", lines[accepted]), lines[accepted]
    ended = next(index for index, line in enumerate(lines) if "Voice session ended" in line)
    assert LINE.match(lines[ended]) and ended > accepted, lines[ended]
