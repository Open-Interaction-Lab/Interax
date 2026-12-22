import pytest

pytest.importorskip("pipecat")

import asyncio
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

from fastapi import WebSocket
from pipecat.frames.frames import (
    EndFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner
from starlette.websockets import WebSocketState

from interax_voice.audio_debug import AudioCapture
from interax_voice.recording import SessionRecording
from interax_voice.transport import AudioSink, SendAheadWebsocketTransport

SAMPLE_RATE = 24000
CHUNK_SECS = 0.04  # Pipecat's default output chunk: 4 x 10 ms


class RecordingWebSocket:
    """Accepts every send and records when the bytes went out."""

    client_state = WebSocketState.CONNECTED
    application_state = WebSocketState.CONNECTED
    client = None

    def __init__(self) -> None:
        self.sent: list[float] = []

    async def send_bytes(self, data: bytes) -> None:
        self.sent.append(time.monotonic())

    async def send_text(self, data: str) -> None:
        pass

    def iter_bytes(self) -> Any:
        async def never() -> Any:
            await asyncio.sleep(3600)
            yield b""

        return never()

    async def close(self, code: int = 1000) -> None:
        pass


async def send_audio(
    seconds: float,
    max_ahead_s: float,
    interrupt_after_s: float | None = None,
    audio_sinks: Sequence[AudioSink] = (),
) -> list[float]:
    """Push ``seconds`` of bot audio through the output transport; return send times from t0."""
    websocket = RecordingWebSocket()
    transport = SendAheadWebsocketTransport(
        websocket=cast(WebSocket, websocket),
        params=FastAPIWebsocketParams(
            audio_out_enabled=True, add_wav_header=False, serializer=ProtobufFrameSerializer()
        ),
        max_ahead_s=max_ahead_s,
        audio_sinks=audio_sinks,
    )
    worker = PipelineWorker(
        Pipeline([transport.output()]), params=PipelineParams(audio_out_sample_rate=SAMPLE_RATE)
    )
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    await asyncio.sleep(0.3)
    num_bytes = int(seconds * SAMPLE_RATE) * 2
    t0 = time.monotonic()
    await worker.queue_frame(OutputAudioRawFrame(b"\x01\x00" * (num_bytes // 2), SAMPLE_RATE, 1))
    if interrupt_after_s is not None:
        await asyncio.sleep(interrupt_after_s)
        await worker.queue_frame(InterruptionFrame())
        await asyncio.sleep(0.05)
        t0 = time.monotonic()
        websocket.sent.clear()
        await worker.queue_frame(
            OutputAudioRawFrame(b"\x01\x00" * (num_bytes // 2), SAMPLE_RATE, 1)
        )
    await asyncio.sleep(seconds + 0.3)
    await worker.queue_frame(EndFrame())
    await asyncio.wait_for(task, 10)
    return [t - t0 for t in websocket.sent]


async def test_sends_up_to_max_ahead_immediately_then_paces_in_real_time():
    sent = await send_audio(seconds=1.0, max_ahead_s=0.4)
    chunks = int(1.0 / CHUNK_SECS)
    sent = sent[:chunks]
    assert len(sent) == chunks
    burst = int(0.4 / CHUNK_SECS)
    # The first max_ahead_s of audio leaves at once, so the client starts with that much buffered.
    assert sent[burst - 1] < 0.05
    # After that the stream never runs further ahead of real time than max_ahead_s.
    for i, t in enumerate(sent):
        audio_end = (i + 1) * CHUNK_SECS
        assert audio_end - t <= 0.4 + CHUNK_SECS + 0.02
    # The whole second still takes about (1.0 - 0.4) s to send, not 1.0 s or 0.
    assert 0.5 <= sent[-1] <= 0.75


async def test_interruption_restarts_the_send_ahead_budget():
    sent = await send_audio(seconds=1.0, max_ahead_s=0.4, interrupt_after_s=0.3)
    burst = int(0.4 / CHUNK_SECS)
    assert len(sent) >= burst
    assert sent[burst - 1] < 0.05


async def test_capture_records_every_audio_write(tmp_path: Path):
    capture = AudioCapture.start(tmp_path, "abcdef12")
    sent = await send_audio(seconds=0.4, max_ahead_s=0.4, audio_sinks=[capture])
    capture.close()

    directory = tmp_path / "abcdef12"
    audio = b"\x01\x00" * int(0.4 * SAMPLE_RATE)
    # Pipecat follows the EndFrame with silence; everything before it is the bot audio.
    assert (directory / "sent.s16le").read_bytes()[: len(audio)] == audio
    writes = (directory / "sent.jsonl").read_text().splitlines()
    assert len(writes) == len(sent) > int(0.4 / CHUNK_SECS)


async def test_recording_and_capture_both_get_every_audio_write(tmp_path: Path):
    capture = AudioCapture.start(tmp_path / "capture", "abcdef12")
    recording = SessionRecording(
        tmp_path / "recordings", "client:1", None, user_sample_rate=16000, bot_sample_rate=24000
    )
    before = time.time()
    sent = await send_audio(seconds=0.4, max_ahead_s=0.4, audio_sinks=[capture, recording.bot])
    capture.close()
    await recording.close()

    audio = b"\x01\x00" * int(0.4 * SAMPLE_RATE)
    assert (recording.directory / "bot.s16le").read_bytes()[: len(audio)] == audio
    assert (recording.directory / "bot.s16le").read_bytes() == (
        tmp_path / "capture" / "abcdef12" / "sent.s16le"
    ).read_bytes()
    index = [json.loads(line) for line in (recording.directory / "bot.index.jsonl").open()]
    # One anchor per write, at its send time.
    assert len(index) == len(sent)
    assert index[0]["bytes"] == 0 and before <= index[0]["at"]
    assert [anchor["at"] for anchor in index] == sorted(anchor["at"] for anchor in index)
