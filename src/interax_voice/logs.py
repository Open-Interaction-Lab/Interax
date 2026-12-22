"""Route loguru, Pipecat and uvicorn logs to one format, on stderr and a rotated file."""

import inspect
import logging
import os
import sys
import time
from pathlib import Path

from loguru import logger

MAX_LOG_FILES = 10
ROTATION = "100 MB"
LOG_FORMAT = "<level>{level}</level> {time:MM-DD HH:mm:ss} [{file.name}:{line}] {message}"


class InterceptHandler(logging.Handler):
    """Forward standard ``logging`` records to loguru, keeping the original call site."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level: str | int = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        # Skip logging's own frames so file and line point at the caller.
        frame, depth = inspect.currentframe(), 0
        while frame is not None:
            filename = frame.f_code.co_filename
            is_logging = filename == logging.__file__
            is_frozen = "importlib" in filename and "_bootstrap" in filename
            if depth > 0 and not (is_logging or is_frozen):
                break
            frame = frame.f_back
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


def drop_polling_access(record: logging.LogRecord) -> bool:
    """Drop successful ``GET /health`` and ``GET /memory`` access records."""
    assert isinstance(record.args, tuple)
    _client, method, path, _version, status = record.args
    path = str(path).split("?", 1)[0]
    polled = path in ("/health", "/memory")
    succeeded = status in range(200, 300) or status == 304
    return not (method == "GET" and polled and succeeded)


def setup_logging(log_dir: Path, level: str) -> Path:
    """Send all logs to stderr and a new ``voice-<timestamp>.log`` in ``log_dir``.

    Returns:
        The log file of this run; ``voice.latest.log`` links to it.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    old_logs = sorted(
        (path for path in log_dir.glob("voice-*.log") if path.is_file() and not path.is_symlink()),
        key=lambda path: (path.stat().st_mtime, path.name),
    )
    # Keep the newest MAX_LOG_FILES - 1 so the file created below makes MAX_LOG_FILES.
    for path in old_logs[: max(len(old_logs) - (MAX_LOG_FILES - 1), 0)]:
        path.unlink()

    log_file = log_dir / f"voice-{time.strftime('%Y%m%d-%H%M%S')}.log"
    temporary_link = log_dir / f".voice.latest.{os.getpid()}.log"
    temporary_link.unlink(missing_ok=True)
    temporary_link.symlink_to(log_file.name)
    os.replace(temporary_link, log_dir / "voice.latest.log")

    logger.remove()
    # diagnose would print local variable values, API keys included, in tracebacks.
    logger.add(
        sys.stderr,
        level=level,
        format=LOG_FORMAT,
        colorize=sys.stderr.isatty(),
        diagnose=False,
    )
    logger.add(
        log_file,
        level=level,
        format=LOG_FORMAT,
        colorize=False,
        diagnose=False,
        rotation=ROTATION,
        retention=MAX_LOG_FILES,
        encoding="utf-8",
    )
    # loguru level numbers match logging's, so libraries skip formatting filtered records.
    logging.basicConfig(handlers=[InterceptHandler()], level=logger.level(level).no, force=True)
    uvicorn = logging.getLogger("uvicorn")
    uvicorn.handlers.clear()
    uvicorn.setLevel(logger.level(level).no)
    uvicorn.propagate = True
    uvicorn.disabled = False
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.setLevel(logger.level(level).no)
    access.propagate = True
    access.disabled = False
    access.addFilter(drop_polling_access)
    return log_file
