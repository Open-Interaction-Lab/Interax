"""Opt-in capture of bot audio for playback diagnosis: what was sent and what was played.

A client connecting with ``?debug_audio=<id>`` gets a directory ``<root>/<id>/`` holding
``sent.s16le`` and ``sent.jsonl`` (one line per WebSocket write: wall time, byte offset, size),
written here, and ``played.s16le`` and ``played.jsonl`` (one line per uploaded batch: the
player's frame clock, buffer depth per render quantum, chunk arrivals and glitch marks),
written from the browser's uploads. All audio is 16-bit mono PCM at the player's rate.
"""

import base64
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

from loguru import logger
from pydantic import BaseModel, ConfigDict

CAPTURE_ID_RE = re.compile(r"[a-z0-9]{8,32}")
# Captures kept under the root; older ones are removed when a new one starts.
KEPT_CAPTURES = 10
# Sent audio is buffered in memory so writes on the event loop rarely touch the disk.
SENT_BUFFER_BYTES = 1 << 20


def is_capture_id(value: str) -> bool:
    return CAPTURE_ID_RE.fullmatch(value) is not None


class PlayedBatch(BaseModel):
    """About a second of what the browser's player rendered, as the client uploads it."""

    model_config = ConfigDict(extra="forbid")

    # Player frame of the first sample in ``pcm``.
    start_frame: int
    sample_rate: int
    # Base64 of little-endian 16-bit samples, before comfort noise is mixed in.
    pcm: str
    # ``[frame, queued_frames, state]`` per render quantum; state 0 idle, 1 waiting, 2 playing.
    quanta: list[tuple[int, int, int]]
    # ``[frame, num_frames]`` per bot audio chunk reaching the player.
    pushes: list[tuple[int, int]]
    # Player frames at which the user marked a glitch.
    marks: list[int]


class AudioCapture:
    """The server side of one session's capture: every bot audio write, as it leaves."""

    def __init__(self, directory: Path):
        self.directory = directory
        self.offset = 0
        self.audio = (directory / "sent.s16le").open("ab", buffering=SENT_BUFFER_BYTES)
        self.writes = (directory / "sent.jsonl").open("a", buffering=SENT_BUFFER_BYTES)

    @classmethod
    def start(cls, root: Path, capture_id: str) -> "AudioCapture":
        """Create ``root/capture_id`` and drop all but the newest captures."""
        assert is_capture_id(capture_id), capture_id
        root.mkdir(parents=True, exist_ok=True)
        directory = root / capture_id
        directory.mkdir(exist_ok=True)
        old = sorted(
            (path for path in root.iterdir() if path.is_dir() and is_capture_id(path.name)),
            key=lambda path: path.stat().st_mtime,
        )
        for path in old[: max(len(old) - KEPT_CAPTURES, 0)]:
            if path != directory:
                shutil.rmtree(path)
        logger.info(f"Capturing bot audio into {directory}")
        return cls(directory)

    def write(self, audio: bytes, at: float) -> None:
        """Record ``audio`` written to the client at wall time ``at``; an ``AudioSink``."""
        self.audio.write(audio)
        self.writes.write(json.dumps({"t": at, "offset": self.offset, "bytes": len(audio)}) + "\n")
        self.offset += len(audio)

    def close(self) -> None:
        self.audio.close()
        self.writes.close()


def append_played(root: Path, capture_id: str, batch: PlayedBatch) -> bool:
    """Append a browser upload to its capture; False when no such capture was started."""
    directory = root / capture_id
    if not is_capture_id(capture_id) or not directory.is_dir():
        return False
    pcm = base64.b64decode(batch.pcm)
    with (directory / "played.s16le").open("ab") as audio:
        offset = audio.tell()
        audio.write(pcm)
    meta: dict[str, Any] = batch.model_dump(exclude={"pcm"})
    meta.update(received=time.time(), offset=offset, bytes=len(pcm))
    with (directory / "played.jsonl").open("a") as lines:
        lines.write(json.dumps(meta) + "\n")
    for frame in batch.marks:
        logger.info(
            f"Client marked an audio glitch in capture {capture_id} at player frame {frame} "
            f"({frame / batch.sample_rate:.2f}s)"
        )
    return True
