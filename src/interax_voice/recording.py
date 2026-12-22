"""Per-session recordings for review: trace events with their content, and both audio streams.

A recorded session gets ``<root>/<YYYY-MM-DD>/<HHMMSS>-<session>/`` holding ``meta.json``,
``events.jsonl`` (one trace event per line, with its ``content``), ``user.s16le`` and
``bot.s16le`` (raw 16-bit mono PCM) with an ``<name>.index.jsonl`` each, and ``user.wav`` and
``bot.wav`` built from them when the session ends. Every time is server ``time.time()``.

``python -m interax_voice.recording <directory>`` prints a recorded session's timeline;
``--wav`` rebuilds its wavs from the raw audio, for a session whose process died.
"""

import argparse
import asyncio
import importlib.metadata
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import date, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import IO, Any

from loguru import logger

from interax_voice.trace import TraceEvent

# A user audio anchor is written at least this often ...
USER_ANCHOR_INTERVAL_S = 1.0
# ... and whenever audio arrives this much later than the samples before it imply (a gap).
LATE_ANCHOR_S = 0.1
# Mic samples are placed by the earliest arrival among this many anchors from theirs on, so the
# late burst after a network stall does not push the rest of the stream back.
USER_PLACEMENT_ANCHORS = 10
# Raw audio is buffered; a crash loses at most this much of it. jsonl files are line-buffered.
WRITE_BUFFER_BYTES = 1 << 20
# Read and silence chunk when building a wav.
WAV_CHUNK_BYTES = 1 << 20
DAY_DIRECTORY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
PURGE_INTERVAL_S = 24 * 3600


@cache
def git_commit() -> str | None:
    """The commit the running code was checked out at; None outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def purge_recordings(root: Path, retention_days: int, today: date | None = None) -> list[Path]:
    """Delete the day directories under ``root`` older than ``today - retention_days``.

    Only real directories directly under ``root`` named ``YYYY-MM-DD`` are deleted; symlinks
    are left alone. Returns the deleted paths.
    """
    if not root.is_dir():
        return []
    cutoff = (today or date.today()) - timedelta(days=retention_days)
    deleted = []
    for path in sorted(root.iterdir()):
        if not DAY_DIRECTORY_RE.fullmatch(path.name) or path.is_symlink() or not path.is_dir():
            continue
        try:
            day = datetime.strptime(path.name, "%Y-%m-%d").date()
        except ValueError:
            continue
        if day >= cutoff:
            continue
        try:
            shutil.rmtree(path)
        except OSError as error:
            logger.warning(f"Could not delete expired recordings {path}: {error!r}")
            continue
        logger.info(f"Deleted recordings of {path.name}, older than {retention_days} days")
        deleted.append(path)
    return deleted


def complete_lines(path: Path) -> list[str]:
    """The lines of ``path`` written whole; a crash can leave the last one cut short."""
    return path.read_text(encoding="utf-8").split("\n")[:-1]


async def purge_recordings_daily(root: Path, retention_days: int) -> None:
    """Run :func:`purge_recordings` now and then every day, off the event loop.

    A pass that fails is logged and tried again the next day.
    """
    while True:
        try:
            await asyncio.to_thread(purge_recordings, root, retention_days)
        except OSError as error:
            logger.warning(f"Could not purge recordings under {root}: {error!r}")
        await asyncio.sleep(PURGE_INTERVAL_S)


def write_wav(
    directory: Path, name: str, sample_rate: int, start: float, placement_anchors: int
) -> float:
    """Build ``<name>.wav`` from ``<name>.s16le`` and its index; return its length in seconds.

    The wav starts at ``start``. Each anchor's audio goes where its arrival puts it, or right
    after the audio before it if that is later; the time in between is silence. The arrival
    is the earliest that ``placement_anchors`` anchors from this one on imply, so 1 places
    each by its own.
    """
    raw_path = directory / f"{name}.s16le"
    total = raw_path.stat().st_size
    # After a crash the index can run past the raw audio that reached the disk.
    anchors = [
        anchor
        for anchor in map(json.loads, complete_lines(directory / f"{name}.index.jsonl"))
        if anchor["bytes"] < total
    ]
    byte_rate = 2 * sample_rate
    starts = [anchor["at"] - anchor["bytes"] / byte_rate for anchor in anchors]
    frames = 0
    with raw_path.open("rb") as raw, wave.open(str(directory / f"{name}.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        for i, anchor in enumerate(anchors):
            at = anchor["bytes"] / byte_rate + min(starts[i : i + placement_anchors])
            silence = 2 * (round((at - start) * sample_rate) - frames)
            while silence > 0:
                chunk = bytes(min(silence, WAV_CHUNK_BYTES))
                wav.writeframes(chunk)
                frames += len(chunk) // 2
                silence -= len(chunk)
            end = anchors[i + 1]["bytes"] if i + 1 < len(anchors) else total
            remaining = end - anchor["bytes"]
            while remaining > 0:
                chunk = raw.read(min(remaining, WAV_CHUNK_BYTES))
                if not chunk:
                    break
                wav.writeframes(chunk)
                frames += len(chunk) // 2
                remaining -= len(chunk)
    return frames / sample_rate


class AudioTrack:
    """One direction of a recording's audio: raw PCM and an index of ``{bytes, at}`` anchors.

    An anchor gives the server time ``at`` the audio from byte offset ``bytes`` arrived or left.
    One is written on the first write, then whenever ``anchor_interval_s`` has passed or the
    audio is :data:`LATE_ANCHOR_S` later than the samples since the last one imply.
    """

    def __init__(
        self,
        recording: "SessionRecording",
        name: str,
        sample_rate: int,
        anchor_interval_s: float,
        placement_anchors: int,
    ):
        self.name = name
        self.sample_rate = sample_rate
        self.anchor_interval_s = anchor_interval_s
        self.placement_anchors = placement_anchors
        self._recording = recording
        self._offset = 0
        self._anchor: tuple[int, float] | None = None
        self._raw: IO[bytes] | None = None
        self._index: IO[str] | None = None

    def write(self, audio: bytes, at: float) -> None:
        """Queue ``audio`` that reached or left the server at ``at``."""
        self._recording.submit(self.append, audio, at)

    def open(self, directory: Path, files: list[IO[Any]]) -> None:
        """Open the track's files in ``directory``, adding each to ``files`` once open."""
        self._raw = (directory / f"{self.name}.s16le").open("wb", buffering=WRITE_BUFFER_BYTES)
        files.append(self._raw)
        self._index = (directory / f"{self.name}.index.jsonl").open("w", buffering=1)
        files.append(self._index)

    def append(self, audio: bytes, at: float) -> None:
        assert self._raw is not None and self._index is not None
        if self._anchor is None:
            anchored = True
        else:
            anchor_bytes, anchor_at = self._anchor
            expected = anchor_at + (self._offset - anchor_bytes) / (2 * self.sample_rate)
            anchored = at - anchor_at >= self.anchor_interval_s or at > expected + LATE_ANCHOR_S
        if anchored:
            self._index.write(json.dumps({"bytes": self._offset, "at": at}) + "\n")
            self._anchor = (self._offset, at)
        self._raw.write(audio)
        self._offset += len(audio)


class SessionRecording:
    """One session's recording, written in order on a thread of its own.

    Calls from the event loop or any other thread only queue the work. The first failure
    (an unwritable directory, a full disk) logs one WARNING, sets ``error``, calls
    ``on_error`` on the recording's thread unless closing, and drops all later data; the
    session goes on. :meth:`close` writes the wavs and logs one INFO line.
    """

    def __init__(
        self,
        root: Path,
        session: str,
        conversation_id: str | None,
        *,
        user_sample_rate: int,
        bot_sample_rate: int,
    ):
        self.start = time.time()
        self.session = session
        local = time.localtime(self.start)
        name = f"{time.strftime('%H%M%S', local)}-{re.sub(r'[^A-Za-z0-9.-]', '-', session)}"
        self.directory = root / time.strftime("%Y-%m-%d", local) / name
        # The first failure's exception type, for the page; empty while recording. The WARNING
        # log line has the message, which can hold server paths.
        self.error = ""
        self.on_error: Callable[[], None] | None = None
        self.user = AudioTrack(
            self, "user", user_sample_rate, USER_ANCHOR_INTERVAL_S, USER_PLACEMENT_ANCHORS
        )
        # Bot audio is sent in bursts ahead of playback, so every write is anchored.
        self.bot = AudioTrack(self, "bot", bot_sample_rate, 0.0, 1)
        self._meta: dict[str, Any] = {
            "start": self.start,
            "start_local": time.strftime("%Y-%m-%dT%H:%M:%S%z", local),
            "session": session,
            "conversation": conversation_id,
            "audio": {
                track.name: {
                    "sample_rate": track.sample_rate,
                    "placement_anchors": track.placement_anchors,
                }
                for track in (self.user, self.bot)
            },
        }
        self._files: list[IO[Any]] = []
        self._events: IO[str] | None = None
        self._lock = threading.Lock()
        self._closed = False
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="recording")
        self.submit(self.open)

    def submit(self, work: Callable[..., None], *args: Any) -> None:
        """Queue ``work(*args)`` on the recording's thread unless it has failed or closed."""
        with self._lock:
            if not self._closed and not self.error:
                self._executor.submit(self.run, work, *args)

    def run(self, work: Callable[..., None], *args: Any) -> None:
        if self.error:
            return
        try:
            work(*args)
        except Exception as error:  # whatever goes wrong stops the recording, not the session
            self.error = type(error).__name__
            logger.warning(
                f"Recording of session {self.session} failed and stopped: {self.error}: {error}"
            )
            # Closing flushes, which can fail the same way again.
            for file in self._files:
                with suppress(OSError):
                    file.close()
            if self.on_error is not None and not self._closed:
                self.on_error()

    def open(self) -> None:
        self.directory.mkdir(parents=True)
        # Each file is listed once open, so a failure further on still closes it.
        self._events = (self.directory / "events.jsonl").open("w", buffering=1)
        self._files.append(self._events)
        for track in (self.user, self.bot):
            track.open(self.directory, self._files)
        self._meta.update(
            git_commit=git_commit(), pipecat_version=importlib.metadata.version("pipecat-ai")
        )
        self.save_meta()

    def event(self, event: TraceEvent, content: dict[str, Any] | None) -> None:
        """Queue a trace event with its content; a :class:`SessionTrace` sink."""
        if self.error:
            return
        # Serialized now: the content may be changed once the caller moves on.
        line = json.dumps({**event.to_dict(), "content": content}, ensure_ascii=False, default=str)
        self.submit(self.write_event, line)

    def write_event(self, line: str) -> None:
        assert self._events is not None
        self._events.write(line + "\n")

    def write_meta(self, settings: dict[str, Any]) -> None:
        """Queue the session's effective settings for ``meta.json``, replacing earlier ones."""
        self.submit(self.save_meta, settings)

    def save_meta(self, settings: dict[str, Any] | None = None) -> None:
        if settings is not None:
            self._meta["settings"] = settings
        path = self.directory / "meta.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._meta, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(path)

    async def close(self) -> None:
        """Write what is queued, build the wavs and stop taking data."""
        with self._lock:
            self._closed = True
            finished = self._executor.submit(self.run, self.finish)
        await asyncio.wrap_future(finished)
        self._executor.shutdown()

    def finish(self) -> None:
        for file in self._files:
            file.close()
        end = time.time()
        self._meta["end"] = end
        self.save_meta()
        for track in (self.user, self.bot):
            write_wav(
                self.directory, track.name, track.sample_rate, self.start, track.placement_anchors
            )
        size = sum(path.stat().st_size for path in self.directory.iterdir())
        logger.info(
            f"Recorded session {self.session} into {self.directory}: "
            f"{end - self.start:.1f} s, {size / 1e6:.1f} MB"
        )


def quoted(value: Any) -> str:
    """``value`` as JSON on one line, so text with line breaks keeps the timeline readable."""
    return json.dumps(value, ensure_ascii=False)


def describe(event: dict[str, Any]) -> list[tuple[float, str]]:
    """The timeline lines of one recorded event as (server time, line); none for most kinds."""
    attrs, content = event["attrs"], event["content"] or {}
    text = quoted(content.get("text"))
    fallback = ", fell back" if attrs.get("fallback") else ""
    # An LLM request's outcome and reply, at its end.
    reply: list[tuple[float, str]] = []
    match event["track"], event["kind"]:
        case ("turn", "user_started" | "user_stopped" | "announcement") | (
            "output",
            "bot_started" | "bot_stopped",
        ):
            line = event["kind"].replace("_", " ")
        case "asr", "final":
            line = f"asr final: {text}"
        case "turn", "eot":
            probability = attrs["probability"]
            p_text = "n/a" if probability is None else f"{probability:.2f}"
            line = (
                f"end of turn ({attrs['scheme']}{fallback}): {attrs['verdict']} p={p_text} "
                f"-> {attrs['decision']} on {text}"
            )
        case "turn", "barge_in":
            line = (
                f"barge-in ({attrs['scheme']}{fallback}): {attrs['decision']} "
                f"by {attrs['rule']} on {text}"
            )
        case "memory", "recall":
            facts = [fact.get("text") for fact in content.get("facts", [])]
            # A recall that timed out or failed has no route.
            route = f" {attrs['route']}" if "route" in attrs else ""
            line = f"memory recall{route} {attrs['outcome']}: {quoted(facts)}"
        case "llm", "request":
            messages = (content.get("request") or {}).get("messages", [])
            last = messages[-1] if messages else {}
            line = (
                f"llm request ({attrs['purpose']}): {len(messages)} messages, "
                f"last {last.get('role')}: {quoted(last.get('content'))}"
            )
            end = event["end"] if event["end"] is not None else event["start"]
            response = content.get("response")
            if response is None:
                reply = [(end, f"llm {attrs['outcome']}, no response")]
            else:
                calls = "".join(
                    f" + {call['function']}({quoted(call['arguments'])})"
                    for call in response["function_calls"]
                )
                reply = [(end, f"llm {attrs['outcome']}: {quoted(response['text'])}{calls}")]
        case "tts", "sentence":
            line = f"tts {attrs['outcome']}: {text}"
        case "search", "query":
            titles = [result.get("title") for result in content.get("results", [])]
            line = (
                f"web search {attrs['outcome']}: {quoted(content.get('query'))} -> "
                f"{attrs['num_results']} results {quoted(titles)}"
            )
        case "delegation", "submit" if "result" in content:
            arguments, result = content["arguments"], content["result"]
            line = (
                f"a2a {content['method']} {result['status']}: "
                f"{quoted(arguments)} -> {quoted(result)}"
            )
        case "delegation", "status" if "task" in content:
            task = content["task"]
            state = str(task["status"]["state"]).removeprefix("TASK_STATE_").lower()
            line = f"a2a task {content['agent']}/{task['id']}: {state}"
        case "delegation", "announce" if "obligations" in content:
            line = f"pending work: {quoted(content['obligations'])}"
        case "delegation", "submit":
            result = content.get("delegation_id") or f"error {quoted(content.get('error'))}"
            line = f"delegation {attrs['outcome']}: {quoted(content.get('goal'))} -> {result}"
        case "delegation", "status":
            parts = [
                f"{item['delegation_id']} done {quoted(item['abstract'] or item['title'])}"
                for item in content.get("done_items", [])
            ]
            parts += [
                f"{request['delegation_id']} {request['state']} "
                f"{quoted(request['answer'] or request['error'])}"
                for request in content.get("finished", [])
            ]
            if "error" in content:
                parts.append(f"error {quoted(content['error'])}")
            line = f"delegation status {attrs['outcome']}"
            # Most changes only start plan items: nothing done or finished to show.
            if parts:
                line += f": {'; '.join(parts)}"
        case "delegation", "progress" | "announce":
            milestone = f" {attrs['milestone']}" if attrs.get("milestone") else ""
            line = f"delegation {event['kind']}{milestone}: {text}"
        case _:
            return []
    return [(event["start"], line), *reply]


def timeline(directory: Path) -> list[str]:
    """A recorded session's events and text in time order, each line led by the seconds since
    the session started."""
    start = json.loads((directory / "meta.json").read_text(encoding="utf-8"))["start"]
    lines = []
    for event in map(json.loads, complete_lines(directory / "events.jsonl")):
        try:
            described = describe(event)
        # Recordings outlive the code: one from another version can lack a field read here.
        except (KeyError, TypeError) as error:
            described = [
                (event["start"], f"{event['track']} {event['kind']}: unreadable {error!r}")
            ]
        turn = "-" if event["turn"] is None else event["turn"]
        lines += [(at, event["id"], f"[{turn}] {line}") for at, line in described]
    lines.sort(key=lambda line: line[:2])
    return [f"{at - start:9.3f}  {line}" for at, _, line in lines]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m interax_voice.recording",
        description="Print a recorded session's timeline, or rebuild its wavs.",
    )
    parser.add_argument("directory", type=Path, help="the session's recording directory")
    parser.add_argument(
        "--wav",
        action="store_true",
        help="rebuild user.wav and bot.wav from the raw audio and its index, e.g. after a crash",
    )
    args = parser.parse_args(argv)
    meta_path = args.directory / "meta.json"
    if not meta_path.is_file():
        parser.error(f"{meta_path} not found: not a session recording")
    if not args.wav:
        for line in timeline(args.directory):
            print(line)
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for name, audio in meta["audio"].items():
        seconds = write_wav(
            args.directory, name, audio["sample_rate"], meta["start"], audio["placement_anchors"]
        )
        print(f"{args.directory / name}.wav: {seconds:.1f} s")
        raw_bytes = (args.directory / f"{name}.s16le").stat().st_size
        if raw_bytes and not complete_lines(args.directory / f"{name}.index.jsonl"):
            print(
                f"warning: {name}.s16le holds {raw_bytes / (2 * audio['sample_rate']):.1f} s of "
                f"audio but {name}.index.jsonl has no anchor to place it",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
