import pytest

pytest.importorskip("pipecat")

import asyncio
import json
import re
import socket

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestServer
from loguru import logger
from pipecat.frames.frames import (
    ErrorFrame,
    InterruptionFrame,
    MetricsFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.metrics.metrics import TTFBMetricsData, TTSUsageMetricsData
from pipecat.pipeline.worker import PipelineParams
from pipecat.tests.utils import SleepFrame, run_test

from interax_voice.trace import SessionTrace
from interax_voice.tts import PauseLimiter, QwenTTSService

MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
TEXT = "你好，今天天气不错。"


def make_service(base_url: str, trace: SessionTrace | None = None) -> QwenTTSService:
    return QwenTTSService(
        base_url=base_url, model=MODEL, voice="Vivian", seed=42, max_new_tokens=600, trace=trace
    )


def audio_of(frames) -> list[TTSAudioRawFrame]:
    return [frame for frame in frames if isinstance(frame, TTSAudioRawFrame)]


@pytest.mark.parametrize("instructions", [None, "Speak calmly and naturally."])
async def test_streams_pcm_across_odd_chunk_boundaries(
    monkeypatch: pytest.MonkeyPatch, instructions: str | None
) -> None:
    pcm = bytes(range(256)) * 40
    splits = [1, 2, 1001, 3, 4096, 7]
    bodies = []
    authorization: list[str | None] = []

    async def speech(request: web.Request) -> web.StreamResponse:
        authorization.append(request.headers.get("Authorization"))
        bodies.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        offset = 0
        for size in splits + [len(pcm) - sum(splits)]:
            await response.write(pcm[offset : offset + size])
            offset += size
            await asyncio.sleep(0.005)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    monkeypatch.setenv("INF_API_KEY", "test-inference-key")
    async with TestServer(app) as server:
        down, up = await run_test(
            QwenTTSService(
                base_url=str(server.make_url("")),
                model=MODEL,
                voice="Vivian",
                seed=42,
                max_new_tokens=600,
                instructions=instructions,
            ),
            frames_to_send=[TTSSpeakFrame(text=TEXT)],
            pipeline_params=PipelineParams(
                audio_out_sample_rate=24000, enable_metrics=True, enable_usage_metrics=True
            ),
        )

    assert authorization == ["Bearer test-inference-key"]
    assert bodies == [
        {
            "model": MODEL,
            "input": TEXT,
            "voice": "Vivian",
            "language": "Chinese",
            "seed": 42,
            "max_new_tokens": 600,
            "stream": True,
            "stream_format": "audio",
            "response_format": "pcm",
            **({"instructions": instructions} if instructions else {}),
        }
    ]
    audio = audio_of(down)
    assert len(audio) > 1
    assert all(len(frame.audio) % 2 == 0 for frame in audio)
    assert all(frame.sample_rate == 24000 and frame.num_channels == 1 for frame in audio)
    assert b"".join(frame.audio for frame in audio) == pcm
    types = [type(frame) for frame in down]
    assert types.index(TTSStartedFrame) < types.index(TTSAudioRawFrame)
    assert TTSStoppedFrame in types
    metrics = [data for frame in down if isinstance(frame, MetricsFrame) for data in frame.data]
    assert any(isinstance(data, TTFBMetricsData) for data in metrics)
    assert any(isinstance(data, TTSUsageMetricsData) for data in metrics)
    assert not [frame for frame in up if isinstance(frame, ErrorFrame)]


async def test_resamples_to_pipeline_output_rate() -> None:
    pcm = b"\x10\x00\xf0\xff" * 12000  # one second at 24 kHz

    async def speech(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        for start in range(0, len(pcm), 4801):
            await response.write(pcm[start : start + 4801])
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    async with TestServer(app) as server:
        down, _ = await run_test(
            make_service(str(server.make_url(""))),
            frames_to_send=[TTSSpeakFrame(text=TEXT)],
            pipeline_params=PipelineParams(audio_out_sample_rate=16000),
        )

    audio = audio_of(down)
    assert audio and all(frame.sample_rate == 16000 for frame in audio)
    num_samples = sum(len(frame.audio) for frame in audio) // 2
    assert abs(num_samples - 16000) <= 16


async def test_error_status_reports_server_message() -> None:
    async def speech(request: web.Request) -> web.Response:
        return web.json_response(
            {"error": {"message": "Unknown voice: nobody", "type": "invalid_request_error"}},
            status=400,
        )

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    async with TestServer(app) as server:
        down, up = await run_test(
            make_service(str(server.make_url(""))),
            frames_to_send=[TTSSpeakFrame(text=TEXT)],
        )

    # The base service follows with its own "completed with no audio" error.
    errors = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert "400" in errors[0].error and "Unknown voice: nobody" in errors[0].error
    assert not errors[0].fatal
    assert not audio_of(down)


async def test_connection_failure_reports_error() -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    down, up = await run_test(
        make_service(f"http://127.0.0.1:{port}"),
        frames_to_send=[TTSSpeakFrame(text=TEXT)],
    )

    errors = [frame for frame in up if isinstance(frame, ErrorFrame)]
    assert "Qwen TTS request failed: ClientConnectorError" in errors[0].error
    assert not audio_of(down)


async def test_interruption_closes_the_http_response() -> None:
    chunk = b"\x01\x00" * 1200  # 50 ms at 24 kHz
    num_chunks = 100
    written = 0
    disconnected = asyncio.Event()

    async def speech(request: web.Request) -> web.StreamResponse:
        nonlocal written
        response = web.StreamResponse()
        await response.prepare(request)
        try:
            for _ in range(num_chunks):
                await response.write(chunk)
                written += 1
                await asyncio.sleep(0.05)
        except ConnectionResetError:
            disconnected.set()
            return response
        except asyncio.CancelledError:
            disconnected.set()
            raise
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    async with TestServer(app) as server:
        down, _ = await run_test(
            make_service(str(server.make_url(""))),
            frames_to_send=[
                TTSSpeakFrame(text=TEXT),
                SleepFrame(sleep=0.3),
                InterruptionFrame(),
                SleepFrame(sleep=0.5),
            ],
        )
        await asyncio.wait_for(disconnected.wait(), timeout=2)

    # ~6 chunks precede the interruption; closing only at EndFrame would let ~16 through.
    assert written <= 10
    interruption = next(i for i, frame in enumerate(down) if isinstance(frame, InterruptionFrame))
    assert audio_of(down[:interruption])
    assert not audio_of(down[interruption:])


RATE = 24000


def tone(seconds: float) -> bytes:
    t = np.arange(round(RATE * seconds)) / RATE
    return (8000 * np.sin(2 * np.pi * 220 * t)).astype("<i2").tobytes()


def silence(seconds: float) -> bytes:
    return bytes(2 * round(RATE * seconds))


def limit(audio: bytes, chunk: int, max_leading_pause_s: float | None = None) -> bytes:
    limiter = PauseLimiter(RATE, max_pause_s=0.25, max_leading_pause_s=max_leading_pause_s)
    out = b"".join(limiter.feed(audio[i : i + chunk]) for i in range(0, len(audio), chunk))
    return out + limiter.flush()


@pytest.mark.parametrize("chunk", [482, 4800, 48000])
def test_pause_limiter_caps_long_pauses_and_keeps_speech(chunk: int) -> None:
    speech = [tone(0.5), tone(0.7), tone(0.3)]
    audio = speech[0] + silence(0.9) + speech[1] + silence(0.1) + speech[2] + silence(0.4)
    out = limit(audio, chunk)
    # The 0.9 s pause shrinks to 0.25 s, the short one is untouched, the tail is cut to 0.125 s.
    expected = speech[0] + silence(0.25) + speech[1] + silence(0.1) + speech[2] + silence(0.125)
    assert len(out) == len(expected)
    assert out == expected


@pytest.mark.parametrize("chunk", [482, 48000])
def test_pause_limiter_cuts_the_leading_silence_to_its_own_cap(chunk: int) -> None:
    audio = silence(0.6) + tone(0.5) + silence(0.9) + tone(0.3)
    out = limit(audio, chunk, max_leading_pause_s=0.1)
    # The opening silence keeps 0.1 s; the pause inside still keeps max_pause_s.
    assert out == silence(0.1) + tone(0.5) + silence(0.25) + tone(0.3)
    assert limit(silence(0.05) + tone(0.5), chunk, max_leading_pause_s=0.1) == (
        silence(0.05) + tone(0.5)
    )
    # Without its own cap the opening silence is cut like any other pause.
    assert limit(audio, chunk) == silence(0.25) + tone(0.5) + silence(0.25) + tone(0.3)


def test_pause_limiter_passes_audio_without_pauses_unchanged() -> None:
    audio = tone(1.23)
    assert limit(audio, 1000) == audio


async def test_pause_limiter_applies_to_the_stream() -> None:
    pcm = tone(0.4) + silence(1.0) + tone(0.4)

    async def speech(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        for i in range(0, len(pcm), 3001):
            await response.write(pcm[i : i + 3001])
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    async with TestServer(app) as server:
        service = QwenTTSService(
            base_url=str(server.make_url("")),
            model=MODEL,
            voice="vivian",
            max_new_tokens=600,
            max_pause_s=0.25,
        )
        down, _ = await run_test(
            service,
            frames_to_send=[TTSSpeakFrame(text=TEXT)],
            pipeline_params=PipelineParams(audio_out_sample_rate=RATE),
        )
    out = b"".join(frame.audio for frame in audio_of(down))
    assert out == tone(0.4) + silence(0.25) + tone(0.4)


async def test_logs_sentence_timing() -> None:
    pcm = tone(1.0)
    first_chunk_delay = 0.15

    async def speech(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "audio/pcm"})
        await response.prepare(request)
        await asyncio.sleep(first_chunk_delay)
        for i in range(0, len(pcm), 4800):
            await response.write(pcm[i : i + 4800])
            await asyncio.sleep(0.01)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    lines: list[str] = []
    contents: list[dict | None] = []
    trace = SessionTrace(sink=lambda event, content: contents.append(content))
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        async with TestServer(app) as server:
            await run_test(
                make_service(str(server.make_url("")), trace),
                frames_to_send=[TTSSpeakFrame(text=TEXT)],
                pipeline_params=PipelineParams(audio_out_sample_rate=RATE),
            )
    finally:
        logger.remove(sink)

    timings = [line for line in lines if "synthesized" in line]
    assert len(timings) == 1
    match = re.search(
        r"synthesized (\d+) chars: first audio (\d+)ms, total (\d+)ms, audio ([\d.]+)s",
        timings[0],
    )
    assert match
    num_chars, first_audio_ms, total_ms, audio_s = match.groups()
    assert int(num_chars) == len(TEXT)
    assert first_chunk_delay * 1000 <= int(first_audio_ms) < 1000
    # Ten 0.1 s chunks are written 10 ms apart after the first one.
    assert int(total_ms) >= int(first_audio_ms) + 90
    assert float(audio_s) == 1.0
    trace.subscribe(True)
    [event] = trace.drain()
    assert (event.track, event.kind) == ("tts", "sentence")
    assert event.attrs["outcome"] == "completed"
    assert event.attrs["num_chars"] == len(TEXT)
    assert event.attrs["first_audio_ms"] == pytest.approx(int(first_audio_ms), abs=1)
    assert event.attrs["audio_s"] == 1.0
    assert event.end is not None and (event.end - event.start) * 1000 >= int(total_ms) - 1
    # The sentence's text goes to the recording only.
    assert contents == [{"text": TEXT}]
    assert "天气" not in json.dumps(event.to_dict(), ensure_ascii=False)


async def test_interrupted_sentence_is_traced_in_its_turn_but_not_logged() -> None:
    trace = SessionTrace()
    trace.open_turn()

    async def speech(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        # The barge-in that interrupts the sentence opens the next turn first.
        trace.open_turn()
        for _ in range(40):
            await response.write(b"\x01\x00" * 1200)
            await asyncio.sleep(0.05)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        async with TestServer(app) as server:
            await run_test(
                make_service(str(server.make_url("")), trace),
                frames_to_send=[
                    TTSSpeakFrame(text=TEXT),
                    SleepFrame(sleep=0.3),
                    InterruptionFrame(),
                    SleepFrame(sleep=0.3),
                ],
            )
    finally:
        logger.remove(sink)

    assert not [line for line in lines if "synthesized" in line]
    trace.subscribe(True)
    [event] = trace.drain()
    assert event.attrs["outcome"] == "interrupted"
    assert event.attrs["first_audio_ms"] is not None
    assert event.turn == 1


async def test_reply_newline_releases_last_sentence_without_waiting_for_tool_json() -> None:
    from interax_voice.tts import ReplyBoundaryAggregator

    aggregator = ReplyBoundaryAggregator()
    assert [part async for part in aggregator.aggregate("I will prepare the deck.")] == []
    ready = [part async for part in aggregator.aggregate("\n")]
    assert [part.text for part in ready] == ["I will prepare the deck."]
    assert await aggregator.flush() is None


async def test_reply_newline_flush_does_not_duplicate_earlier_sentences() -> None:
    from interax_voice.tts import ReplyBoundaryAggregator

    aggregator = ReplyBoundaryAggregator()
    ready = [part async for part in aggregator.aggregate("First task. Second task.\n")]
    assert " ".join(part.text.strip() for part in ready) == "First task. Second task."
    assert await aggregator.flush() is None


async def test_conversation_language_controls_tts_numbers_without_changing_voice() -> None:
    bodies = []
    language = "en-US"

    async def speech(request: web.Request) -> web.Response:
        bodies.append(await request.json())
        return web.Response(body=b"\x00\x00" * 240, content_type="audio/pcm")

    app = web.Application()
    app.router.add_post("/v1/audio/speech", speech)
    async with TestServer(app) as server:
        service = make_service(str(server.make_url("")))
        service.language_provider = lambda: language
        await run_test(
            service,
            frames_to_send=[TTSSpeakFrame(text="There are 123 students in 2026.")],
            pipeline_params=PipelineParams(audio_out_sample_rate=24000),
        )
        language = "zh-CN"
        await run_test(
            service,
            frames_to_send=[TTSSpeakFrame(text="共有123名学生。")],
            pipeline_params=PipelineParams(audio_out_sample_rate=24000),
        )
    assert [body["language"] for body in bodies] == ["English", "Chinese"]
    assert {body["voice"] for body in bodies} == {"Vivian"}
    assert bodies[0]["input"] == "There are 123 students in 2026."
