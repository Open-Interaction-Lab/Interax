import pytest

pytest.importorskip("pipecat")

import asyncio
import errno
import json
import shutil
import threading
import time
import wave
from datetime import date, timedelta
from pathlib import Path
from typing import IO, Any

import numpy as np
from loguru import logger
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.observers.base_observer import FramePushed
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transports.base_input import BaseInputTransport
from pipecat.transports.base_transport import TransportParams

from interax_voice import recording as recording_module
from interax_voice import trace as trace_module
from interax_voice.recording import (
    AudioTrack,
    SessionRecording,
    main,
    purge_recordings,
    purge_recordings_daily,
)
from interax_voice.trace import SessionTrace, TraceEvent, TraceObserver

from .test_trace import Clock

USER_RATE = 16000
BOT_RATE = 24000
USER_CHUNK = 0.02
BOT_CHUNK = 0.04


def new_recording(root: Path, session: str = "127.0.0.1:5000") -> SessionRecording:
    return SessionRecording(
        root, session, "conv1", user_sample_rate=USER_RATE, bot_sample_rate=BOT_RATE
    )


def pcm(value: int, seconds: float, sample_rate: int) -> bytes:
    return np.full(round(seconds * sample_rate), value, dtype="<i2").tobytes()


def wav_samples(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2)
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2"), wav.getframerate()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


async def test_recording_writes_the_session_directory(tmp_path: Path):
    recording = new_recording(tmp_path)
    start = recording.start
    event = TraceEvent(
        id=1,
        turn=1,
        track="asr",
        kind="final",
        start=start + 0.5,
        end=None,
        attrs={"num_chars": 2},
    )
    recording.event(event, {"text": "你好"})
    recording.event(event, None)
    recording.write_meta({"record": {"requested": "on", "effective": "on", "error": ""}})
    recording.user.write(pcm(1, USER_CHUNK, USER_RATE), start + 0.1)
    recording.bot.write(pcm(2, BOT_CHUNK, BOT_RATE), start + 0.2)
    await recording.close()

    local = time.localtime(start)
    expected = (
        tmp_path
        / time.strftime("%Y-%m-%d", local)
        / f"{time.strftime('%H%M%S', local)}-127.0.0.1-5000"
    )
    assert recording.directory == expected
    assert sorted(path.name for path in expected.iterdir()) == [
        "bot.index.jsonl",
        "bot.s16le",
        "bot.wav",
        "events.jsonl",
        "meta.json",
        "user.index.jsonl",
        "user.s16le",
        "user.wav",
    ]
    first, second = jsonl(expected / "events.jsonl")
    assert first == {
        "id": 1,
        "turn": 1,
        "track": "asr",
        "kind": "final",
        "start": start + 0.5,
        "end": None,
        "attrs": {"num_chars": 2},
        "content": {"text": "你好"},
    }
    assert second["content"] is None
    meta = json.loads((expected / "meta.json").read_text())
    assert (meta["start"], meta["session"], meta["conversation"]) == (
        start,
        "127.0.0.1:5000",
        "conv1",
    )
    assert meta["end"] >= start
    assert meta["settings"]["record"]["effective"] == "on"
    assert meta["pipecat_version"] == "1.14.0"
    assert meta["audio"]["user"]["sample_rate"] == USER_RATE
    assert meta["audio"]["bot"]["sample_rate"] == BOT_RATE
    assert jsonl(expected / "user.index.jsonl") == [{"bytes": 0, "at": start + 0.1}]
    assert jsonl(expected / "bot.index.jsonl") == [{"bytes": 0, "at": start + 0.2}]
    assert recording.error == ""


async def test_bot_audio_after_a_pause_sits_at_its_send_time(tmp_path: Path):
    recording = new_recording(tmp_path)
    start = recording.start
    # Ten chunks sent in one burst ahead of playback, then 2 s of quiet, then a second reply.
    first_at = start + 0.5
    for _ in range(10):
        recording.bot.write(pcm(1, BOT_CHUNK, BOT_RATE), first_at)
    second_at = first_at + 10 * BOT_CHUNK + 2.0
    for i in range(5):
        recording.bot.write(pcm(2, BOT_CHUNK, BOT_RATE), second_at + i * 0.001)
    await recording.close()

    samples, rate = wav_samples(recording.directory / "bot.wav")
    assert rate == BOT_RATE
    ones = np.flatnonzero(samples == 1)
    twos = np.flatnonzero(samples == 2)
    # The burst plays back to back from its send time instead of piling up at one instant.
    assert ones[0] / rate == pytest.approx(0.5, abs=BOT_CHUNK)
    assert len(ones) == 10 * round(BOT_CHUNK * BOT_RATE)
    assert twos[0] / rate == pytest.approx(second_at - start, abs=BOT_CHUNK)
    assert len(samples) / rate == pytest.approx(second_at - start + 5 * BOT_CHUNK, abs=BOT_CHUNK)


async def test_user_wav_has_the_length_of_the_session_audio(tmp_path: Path):
    recording = new_recording(tmp_path)
    start = recording.start
    num_chunks = round(3.0 / USER_CHUNK)
    for i in range(num_chunks):
        recording.user.write(pcm(3, USER_CHUNK, USER_RATE), start + 0.2 + i * USER_CHUNK)
    await recording.close()

    samples, rate = wav_samples(recording.directory / "user.wav")
    assert rate == USER_RATE
    assert len(samples) / rate == pytest.approx(3.2, abs=USER_CHUNK)
    assert np.flatnonzero(samples == 3)[0] / rate == pytest.approx(0.2, abs=USER_CHUNK)


async def test_an_unwritable_directory_logs_one_warning_and_drops_the_data(tmp_path: Path):
    root = tmp_path / "not-a-directory"
    root.write_text("")
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="WARNING")
    try:
        recording = new_recording(root)
        recording.user.write(pcm(1, USER_CHUNK, USER_RATE), recording.start)
        recording.event(
            TraceEvent(id=1, turn=None, track="asr", kind="open", start=0, end=None, attrs={}),
            {"text": "x"},
        )
        await recording.close()
    finally:
        logger.remove(sink)

    assert recording.error in ("NotADirectoryError", "FileExistsError")
    [warning] = lines
    assert "Recording of session 127.0.0.1:5000 failed and stopped" in warning
    assert str(root) in warning
    assert root.read_text() == ""


async def test_a_write_failure_mid_session_logs_one_warning_and_drops_later_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    recording = new_recording(tmp_path)
    recording.user.write(pcm(1, USER_CHUNK, USER_RATE), recording.start)
    drained = threading.Event()
    recording.submit(drained.set)
    assert drained.wait(10)

    def disk_full(self: AudioTrack, audio: bytes, at: float) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(AudioTrack, "append", disk_full)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="WARNING")
    try:
        recording.user.write(pcm(2, USER_CHUNK, USER_RATE), recording.start + USER_CHUNK)
        recording.user.write(pcm(3, USER_CHUNK, USER_RATE), recording.start + 2 * USER_CHUNK)
        recording.event(
            TraceEvent(id=1, turn=None, track="asr", kind="open", start=0, end=None, attrs={}),
            None,
        )
        await recording.close()
    finally:
        logger.remove(sink)

    assert recording.error == "OSError"
    [warning] = lines
    assert "Recording of session 127.0.0.1:5000 failed and stopped" in warning
    assert len(recording._files) == 5 and all(file.closed for file in recording._files)
    assert (recording.directory / "user.s16le").read_bytes() == pcm(1, USER_CHUNK, USER_RATE)
    assert (recording.directory / "events.jsonl").read_text() == ""
    assert not (recording.directory / "user.wav").exists()


async def test_a_failure_while_opening_closes_the_files_already_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    path_open = Path.open

    def open_until_the_bot_index(self: Path, *args: Any, **kwargs: Any) -> IO[Any]:
        if self.name == "bot.index.jsonl":
            raise OSError(errno.EMFILE, "Too many open files")
        return path_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_until_the_bot_index)
    recording = new_recording(tmp_path)
    await recording.close()

    assert recording.error == "OSError"
    assert [Path(file.name).name for file in recording._files] == [
        "events.jsonl",
        "user.s16le",
        "user.index.jsonl",
        "bot.s16le",
    ]
    assert all(file.closed for file in recording._files)


async def test_writes_after_close_are_dropped(tmp_path: Path):
    recording = new_recording(tmp_path)
    await recording.close()
    recording.user.write(pcm(1, USER_CHUNK, USER_RATE), recording.start)
    recording.event(
        TraceEvent(id=1, turn=None, track="asr", kind="open", start=0, end=None, attrs={}), None
    )
    assert (recording.directory / "events.jsonl").read_text() == ""


async def test_user_audio_leaving_the_input_transport_is_anchored_about_every_second(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    recording = new_recording(tmp_path)
    clock = Clock(recording.start)
    monkeypatch.setattr(trace_module, "time", clock)
    observer = TraceObserver(SessionTrace(), user_audio=recording.user)
    source = BaseInputTransport(TransportParams(audio_in_enabled=True))
    vad = FrameProcessor(name="vad")
    sent = b""
    for i in range(round(3.0 / USER_CHUNK)):
        clock.now = recording.start + 0.1 + i * USER_CHUNK
        frame = InputAudioRawFrame(pcm(i % 100, USER_CHUNK, USER_RATE), USER_RATE, 1)
        sent += frame.audio
        for push_source, destination, first_push in ((source, vad, True), (vad, source, False)):
            await observer.on_push_frame(
                FramePushed(
                    source=push_source,
                    destination=destination,
                    frame=frame,
                    direction=FrameDirection.DOWNSTREAM,
                    timestamp=0,
                    first_push=first_push,
                )
            )
    await recording.close()

    # Only the input transport's push is recorded, not the hops after it.
    assert (recording.directory / "user.s16le").read_bytes() == sent
    index = jsonl(recording.directory / "user.index.jsonl")
    assert [anchor["bytes"] for anchor in index] == [0, 32000, 64000]
    gaps = [b["at"] - a["at"] for a, b in zip(index, index[1:], strict=False)]
    assert gaps == [pytest.approx(1.0)] * 2


async def test_user_audio_after_a_mute_sits_at_its_arrival(tmp_path: Path):
    recording = new_recording(tmp_path)
    start = recording.start
    for i in range(50):
        recording.user.write(pcm(1, USER_CHUNK, USER_RATE), start + 0.1 + i * USER_CHUNK)
    # The page muted the microphone for 2 s, then sent half a second more.
    for i in range(25):
        recording.user.write(pcm(2, USER_CHUNK, USER_RATE), start + 3.1 + i * USER_CHUNK)
    await recording.close()

    samples, rate = wav_samples(recording.directory / "user.wav")
    assert np.flatnonzero(samples == 2)[0] / rate == pytest.approx(3.1, abs=USER_CHUNK)
    assert len(np.flatnonzero(samples == 1)) == 50 * round(USER_CHUNK * USER_RATE)


async def test_a_network_stall_does_not_shift_the_rest_of_the_user_audio(tmp_path: Path):
    recording = new_recording(tmp_path)
    start = recording.start
    for i in range(round(5.0 / USER_CHUNK)):
        made = 0.1 + i * USER_CHUNK
        # Audio made in [2.0, 2.5) s arrives in one burst at 2.5 s; from 4.0 s it is marked.
        arrived = 2.5 if 2.0 <= made < 2.5 else made
        recording.user.write(pcm(5 if made >= 4.0 else 1, USER_CHUNK, USER_RATE), start + arrived)
    await recording.close()

    samples, rate = wav_samples(recording.directory / "user.wav")
    assert np.flatnonzero(samples == 5)[0] / rate == pytest.approx(4.0, abs=USER_CHUNK)
    assert len(samples) / rate == pytest.approx(5.1, abs=USER_CHUNK)


def test_purge_deletes_only_day_directories_past_the_retention(tmp_path: Path):
    root = tmp_path / "recordings"
    today = date(2026, 11, 1)

    def day(days_ago: int) -> Path:
        path = root / (today - timedelta(days=days_ago)).isoformat()
        (path / "120000-client").mkdir(parents=True)
        (path / "120000-client" / "events.jsonl").write_text("{}\n")
        return path

    expired, kept_31, kept_10 = day(32), day(31), day(10)
    notes = root / "notes"
    notes.mkdir()
    (root / "2020-01-02").write_text("a file, not a day directory")
    (root / "2020-13-40").mkdir()
    outside = tmp_path / "elsewhere" / "2020-01-01"
    outside.mkdir(parents=True)
    (outside / "keep.txt").write_text("not a recording")
    (root / "2020-01-01").symlink_to(outside, target_is_directory=True)

    assert purge_recordings(root, 31, today) == [expired]

    assert not expired.exists()
    assert kept_31.is_dir() and kept_10.is_dir() and notes.is_dir()
    assert (root / "2020-01-02").is_file()
    assert (root / "2020-13-40").is_dir()
    # A link out of the recordings directory is neither followed nor removed.
    assert (root / "2020-01-01").is_symlink()
    assert (outside / "keep.txt").read_text() == "not a recording"


def test_purge_without_a_recordings_directory_does_nothing(tmp_path: Path):
    assert purge_recordings(tmp_path / "missing", 31) == []


async def test_a_failed_purge_is_logged_and_tried_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    passes: list[Path] = []

    def purge(root: Path, retention_days: int) -> list[Path]:
        passes.append(root)
        if len(passes) == 1:
            raise PermissionError(13, "Permission denied")
        return []

    monkeypatch.setattr(recording_module, "purge_recordings", purge)
    monkeypatch.setattr(recording_module, "PURGE_INTERVAL_S", 0)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="WARNING")
    task = asyncio.create_task(purge_recordings_daily(tmp_path, 31))
    try:
        async with asyncio.timeout(5):
            while len(passes) < 3:
                await asyncio.sleep(0.01)
    finally:
        task.cancel()
        logger.remove(sink)

    assert lines == [
        f"Could not purge recordings under {tmp_path}: PermissionError(13, 'Permission denied')"
    ]


async def recorded_session(root: Path) -> Path:
    """A recorded question, its reply and a delegation, with both audio streams.

    It has one event of each kind the review prints, failures and withdrawn requests included.
    """
    recording = new_recording(root)
    t0 = recording.start
    trace = SessionTrace(sink=recording.event)
    for i in range(150):
        recording.user.write(pcm(100, USER_CHUNK, USER_RATE), t0 + 0.5 + i * USER_CHUNK)
    trace.open_turn()
    trace.record("turn", "user_started", t0 + 0.6)
    trace.record("asr", "interim", t0 + 1.0, content={"text": "帮我"}, num_chars=2)
    trace.record("asr", "final", t0 + 2.0, content={"text": "帮我做幻灯片"}, num_chars=6)
    trace.record(
        "turn",
        "eot",
        t0 + 2.1,
        content={"text": "帮我做幻灯片"},
        scheme="voxturn",
        fallback=False,
        verdict="complete",
        probability=0.93,
        decision="end",
    )
    sent = {
        "model": "chat-model",
        "messages": [
            {"role": "system", "content": "你是语音助手"},
            {"role": "user", "content": "帮我做幻灯片"},
        ],
    }
    trace.record("memory", "recall", t0 + 2.05, t0 + 2.1, outcome="timeout")
    trace.record(
        "llm",
        "request",
        t0 + 2.12,
        t0 + 2.16,
        content={"request": sent},
        purpose="speculative",
        outcome="withdrawn",
    )
    facts = [{"id": "f1", "text": "用户喜欢简洁", "date": "2026-10-30", "score": 0.8}]
    trace.record(
        "memory",
        "recall",
        t0 + 2.15,
        t0 + 2.18,
        content={"query": "帮我做幻灯片", "facts": facts, "notes": [], "speaker": None},
        outcome="ok",
        route="shallow",
        num_facts=1,
        num_notes=0,
    )
    response = {
        "text": "好的，",
        "function_calls": [
            {
                "id": "call-1",
                "function": "send_message",
                "arguments": {"agent": "interax", "message": "做幻灯片"},
            }
        ],
    }
    found = {"query": "幻灯片 模板", "ori_question": "帮我做幻灯片", "results": [{"title": "模板"}]}
    trace.record("search", "query", t0 + 2.6, t0 + 2.8, content=found, outcome="ok", num_results=1)
    # Recorded at its outcome, after the events within it.
    submit = {"goal": "做幻灯片", "delegation_id": "d1"}
    trace.record("delegation", "submit", t0 + 2.9, t0 + 3.2, content=submit, outcome="accepted")
    trace.record(
        "llm",
        "request",
        t0 + 2.2,
        t0 + 3.0,
        content={"request": sent, "response": response},
        purpose="user",
        outcome="completed",
    )
    for _ in range(25):
        recording.bot.write(pcm(200, BOT_CHUNK, BOT_RATE), t0 + 3.5)
    trace.record("output", "bot_started", t0 + 3.5)
    trace.record(
        "tts", "sentence", t0 + 3.3, t0 + 3.6, content={"text": "好的，"}, outcome="completed"
    )
    trace.record(
        "turn",
        "barge_in",
        t0 + 4.0,
        content={"text": "嗯"},
        scheme="voxturn",
        fallback=False,
        decision="backchannel",
        rule="voxturn",
    )
    trace.end_turn()
    started = {"done_items": [], "finished": []}
    trace.record("delegation", "status", t0 + 5.0, turn=None, content=started, outcome="changed")
    empty = {"goal": "", "error": "goal is empty"}
    trace.record("delegation", "submit", t0 + 6.0, turn=None, content=empty, outcome="failed")
    poll_error = {"error": "ClientConnectorError()"}
    trace.record("delegation", "status", t0 + 7.0, turn=None, content=poll_error, outcome="failed")
    progress = {"text": "后台进度：第一页完成"}
    trace.record("delegation", "progress", t0 + 8.0, turn=None, content=progress, num_notes=1)
    status = {
        "done_items": [],
        "finished": [
            {"delegation_id": "d1", "state": "completed", "goal": "做幻灯片", "answer": "两页"}
        ],
    }
    trace.record("delegation", "status", t0 + 9.0, turn=None, content=status, outcome="changed")
    trace.record(
        "delegation",
        "announce",
        t0 + 9.5,
        turn=None,
        content={"text": "幻灯片做好了。"},
        milestone="completed",
        num_milestones=1,
    )
    trace.record("turn", "announcement", t0 + 9.6, turn=None)
    await recording.close()
    return recording.directory


async def test_the_review_prints_the_session_in_time_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    directory = await recorded_session(tmp_path)
    main([str(directory)])

    assert capsys.readouterr().out.splitlines() == [
        "    0.600  [1] user started",
        '    2.000  [1] asr final: "帮我做幻灯片"',
        "    2.050  [1] memory recall timeout: []",
        '    2.100  [1] end of turn (voxturn): complete p=0.93 -> end on "帮我做幻灯片"',
        '    2.120  [1] llm request (speculative): 2 messages, last user: "帮我做幻灯片"',
        '    2.150  [1] memory recall shallow ok: ["用户喜欢简洁"]',
        "    2.160  [1] llm withdrawn, no response",
        '    2.200  [1] llm request (user): 2 messages, last user: "帮我做幻灯片"',
        '    2.600  [1] web search ok: "幻灯片 模板" -> 1 results ["模板"]',
        '    2.900  [1] delegation accepted: "做幻灯片" -> d1',
        '    3.000  [1] llm completed: "好的，" + '
        'send_message({"agent": "interax", "message": "做幻灯片"})',
        '    3.300  [1] tts completed: "好的，"',
        "    3.500  [1] bot started",
        '    4.000  [1] barge-in (voxturn): backchannel by voxturn on "嗯"',
        "    5.000  [-] delegation status changed",
        '    6.000  [-] delegation failed: "" -> error "goal is empty"',
        '    7.000  [-] delegation status failed: error "ClientConnectorError()"',
        '    8.000  [-] delegation progress: "后台进度：第一页完成"',
        '    9.000  [-] delegation status changed: d1 completed "两页"',
        '    9.500  [-] delegation announce completed: "幻灯片做好了。"',
        "    9.600  [-] announcement",
    ]


async def test_the_review_marks_an_event_it_cannot_read_and_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    directory = await recorded_session(tmp_path)
    main([str(directory)])
    readable = capsys.readouterr().out.splitlines()
    [eot] = [
        event
        for event in jsonl(directory / "events.jsonl")
        if (event["track"], event["kind"]) == ("turn", "eot")
    ]
    # As if recorded by a version that named the scheme differently.
    del eot["attrs"]["scheme"]
    with (directory / "events.jsonl").open("a") as file:
        file.write(json.dumps({**eot, "id": 1000}) + "\n")

    main([str(directory)])

    lines = capsys.readouterr().out.splitlines()
    lines.remove("    2.100  [1] turn eot: unreadable KeyError('scheme')")
    assert lines == readable


async def test_the_review_rebuilds_the_wavs_of_a_crashed_session(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    directory = await recorded_session(tmp_path)
    wavs = {name: (directory / f"{name}.wav").read_bytes() for name in ("user", "bot")}
    for name in wavs:
        (directory / f"{name}.wav").unlink()
    # A crash cuts the last buffered lines short.
    for name in ("user.index.jsonl", "events.jsonl"):
        with (directory / name).open("a") as file:
            file.write('{"bytes": 96')

    main([str(directory), "--wav"])

    assert {name: (directory / f"{name}.wav").read_bytes() for name in wavs} == wavs
    assert capsys.readouterr().out.splitlines() == [
        f"{directory / 'user'}.wav: 3.5 s",
        f"{directory / 'bot'}.wav: 4.5 s",
    ]
    main([str(directory)])
    assert len(capsys.readouterr().out.splitlines()) == 21


async def test_the_review_rebuilds_the_wavs_of_a_killed_process(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    recording = new_recording(tmp_path / "live")
    start = recording.start
    trace = SessionTrace(sink=recording.event)
    trace.open_turn()
    trace.record("asr", "final", start + 0.6, content={"text": "你好"}, num_chars=2)
    for i in range(400):
        recording.user.write(pcm(1, 0.1, USER_RATE), start + 0.5 + i * 0.1)
    recording.bot.write(pcm(2, BOT_CHUNK, BOT_RATE), start + 1.0)
    drained = threading.Event()
    recording.submit(drained.set)
    assert drained.wait(10)
    # What a killed process leaves: the files as they are on disk, never closed.
    crashed = tmp_path / "crashed"
    shutil.copytree(recording.directory, crashed)
    await recording.close()
    capsys.readouterr()

    main([str(crashed), "--wav"])

    # The raw audio reaches the disk a 1 MiB buffer at a time; the anchors and events at once.
    raw_bytes = (crashed / "user.s16le").stat().st_size
    assert 0 < 40 * 2 * USER_RATE - raw_bytes <= 1 << 20
    on_disk = raw_bytes / (2 * USER_RATE)
    samples, rate = wav_samples(crashed / "user.wav")
    assert len(samples) / rate == pytest.approx(0.5 + on_disk, abs=0.01)
    assert np.flatnonzero(samples == 1)[0] / rate == pytest.approx(0.5, abs=0.01)
    out, err = capsys.readouterr()
    assert out.splitlines()[0] == f"{crashed / 'user'}.wav: {0.5 + on_disk:.1f} s"
    assert err == ""
    main([str(crashed)])
    assert capsys.readouterr().out.splitlines() == ['    0.600  [1] asr final: "你好"']

    (crashed / "user.index.jsonl").write_text("")
    main([str(crashed), "--wav"])
    assert capsys.readouterr().err.splitlines() == [
        f"warning: user.s16le holds {on_disk:.1f} s of audio but user.index.jsonl has no "
        "anchor to place it"
    ]


def test_the_review_needs_a_recording_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit):
        main([str(tmp_path)])
    assert "not a session recording" in capsys.readouterr().err


def test_review_describes_a2a_payloads_and_local_reminders():
    from interax_voice.recording import describe

    def event(kind, content):
        return {"track": "delegation", "kind": kind, "start": 1.0, "attrs": {}, "content": content}

    arguments = {"agent": "a", "message": "两页", "context_id": "c"}
    result = {"status": "accepted", "agent": "a", "task_id": "t", "context_id": "c"}
    submitted = describe(
        event("submit", {"method": "send_message", "arguments": arguments, "result": result})
    )[0][1]
    assert "a2a send_message accepted" in submitted and '"task_id": "t"' in submitted
    assert '"context_id": "c"' in submitted and '"message": "两页"' in submitted
    failed = describe(
        event(
            "submit",
            {
                "method": "get_task",
                "arguments": {"agent": "a", "task_id": "t"},
                "result": {"status": "error", "message": "unconfirmed"},
            },
        )
    )[0][1]
    assert "a2a get_task error" in failed and "unconfirmed" in failed
    assert describe(
        event(
            "status",
            {"agent": "a", "task": {"id": "t", "status": {"state": "TASK_STATE_COMPLETED"}}},
        )
    ) == [(1.0, "a2a task a/t: completed")]
    notices = [{"reason": "respond", "text": "首份成果"}, {"reason": "job_reminder", "job_id": "j"}]
    pending = describe(event("announce", {"obligations": notices}))[0][1]
    assert "首份成果" in pending and '"job_id": "j"' in pending
