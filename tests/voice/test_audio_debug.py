import pytest

pytest.importorskip("pipecat")

import base64
import json
import os
from pathlib import Path

from interax_voice.audio_debug import (
    KEPT_CAPTURES,
    AudioCapture,
    PlayedBatch,
    append_played,
    is_capture_id,
)


def batch(start_frame: int, pcm: bytes, marks: list[int]) -> PlayedBatch:
    return PlayedBatch(
        start_frame=start_frame,
        sample_rate=24000,
        pcm=base64.b64encode(pcm).decode(),
        quanta=[(start_frame, 128, 2)],
        pushes=[(start_frame - 10, 960)],
        marks=marks,
    )


@pytest.mark.parametrize("value", ["abcdef12", "0123456789abcdef"])
def test_valid_capture_ids(value: str):
    assert is_capture_id(value)


@pytest.mark.parametrize("value", ["short", "ABCDEF12", "../../etc", "abcdef12/x", "a" * 33])
def test_invalid_capture_ids(value: str):
    assert not is_capture_id(value)


def test_sent_audio_is_recorded_with_offsets(tmp_path: Path):
    capture = AudioCapture.start(tmp_path, "abcdef12")
    capture.write(b"\x01\x00" * 3, 100.0)
    capture.write(b"\x02\x00", 100.04)
    capture.close()

    directory = tmp_path / "abcdef12"
    assert (directory / "sent.s16le").read_bytes() == b"\x01\x00" * 3 + b"\x02\x00"
    writes = [json.loads(line) for line in (directory / "sent.jsonl").read_text().splitlines()]
    assert writes == [
        {"t": 100.0, "offset": 0, "bytes": 6},
        {"t": 100.04, "offset": 6, "bytes": 2},
    ]


def test_start_keeps_only_the_newest_captures(tmp_path: Path):
    for i in range(KEPT_CAPTURES + 2):
        directory = tmp_path / f"capture{i:03d}"
        directory.mkdir()
        os.utime(directory, (1000 + i, 1000 + i))
    (tmp_path / "notes").mkdir()

    AudioCapture.start(tmp_path, "newest01").close()

    kept = sorted(path.name for path in tmp_path.iterdir())
    assert "capture000" not in kept and "capture001" not in kept and "capture002" not in kept
    assert "newest01" in kept and "notes" in kept
    assert len([name for name in kept if name != "notes"]) == KEPT_CAPTURES


def test_played_batches_append_to_a_started_capture_only(tmp_path: Path):
    AudioCapture.start(tmp_path, "abcdef12").close()

    assert append_played(tmp_path, "abcdef12", batch(4800, b"\x01\x00\x02\x00", [4801]))
    assert append_played(tmp_path, "abcdef12", batch(4802, b"\x03\x00", []))
    assert not append_played(tmp_path, "missing1", batch(0, b"\x00\x00", []))

    directory = tmp_path / "abcdef12"
    assert (directory / "played.s16le").read_bytes() == b"\x01\x00\x02\x00\x03\x00"
    lines = [json.loads(line) for line in (directory / "played.jsonl").read_text().splitlines()]
    assert [(line["start_frame"], line["offset"], line["bytes"]) for line in lines] == [
        (4800, 0, 4),
        (4802, 4, 2),
    ]
    assert lines[0]["marks"] == [4801] and lines[0]["quanta"] == [[4800, 128, 2]]
    assert not (tmp_path / "missing1").exists()
