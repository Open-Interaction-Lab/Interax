from __future__ import annotations

import time
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from typing import Any

import aiohttp
import numpy as np
import openai
from loguru import logger
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    StartFrame,
    TTSAudioRawFrame,
)
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.utils.text.base_text_aggregator import Aggregation
from pipecat.utils.text.simple_text_aggregator import SimpleTextAggregator
from pipecat.utils.tracing.service_decorators import traced_tts

from interax_voice.trace import SessionTrace
from interax_voice.upstream_auth import inf_auth_headers

# 10 ms analysis windows; a window this quiet (RMS of int16 samples) counts as silence.
PAUSE_WINDOW_SECONDS = 0.01
PAUSE_SILENCE_RMS = 250


def synthesis_language(tag: str) -> str:
    return {
        "en": "English",
        "zh": "Chinese",
        "ja": "Japanese",
        "ko": "Korean",
        "de": "German",
        "fr": "French",
        "ru": "Russian",
        "pt": "Portuguese",
        "es": "Spanish",
        "it": "Italian",
    }.get(tag.split("-", 1)[0].lower(), "Auto")


class ReplyBoundaryAggregator(SimpleTextAggregator):
    """Flush an explicit reply newline before the model starts its tool arguments."""

    async def aggregate(self, text: str) -> AsyncIterator[Aggregation]:
        for part in text.splitlines(keepends=True):
            async for aggregation in super().aggregate(part):
                yield aggregation
            if part.endswith("\n"):
                remaining = await self.flush()
                if remaining and remaining.text.strip():
                    yield Aggregation(text=remaining.text.rstrip("\r\n"), type=remaining.type)


class PauseLimiter:
    """Shorten silences inside one utterance to at most ``max_pause_s``, as audio streams in.

    Qwen3-TTS pauses 0.4-1.3 s at commas, which sounds like stalls in conversation. Silence
    is held back until speech resumes, then at most ``max_pause_s`` of it is released.
    Silence before the first word is cut to ``max_leading_pause_s`` to limit gaps between
    sentences.
    """

    def __init__(
        self, sample_rate: int, max_pause_s: float, max_leading_pause_s: float | None = None
    ):
        """Initialize the limiter.

        Args:
            sample_rate: Sample rate of the 16-bit mono PCM fed in.
            max_pause_s: Longest silence kept inside the utterance.
            max_leading_pause_s: Longest silence kept before the first word; ``None`` applies
                ``max_pause_s`` there too.
        """
        self._window_bytes = 2 * round(sample_rate * PAUSE_WINDOW_SECONDS)
        self._max_pause_bytes = 2 * round(sample_rate * max_pause_s)
        leading = max_pause_s if max_leading_pause_s is None else max_leading_pause_s
        self._max_leading_bytes = 2 * round(sample_rate * min(leading, max_pause_s))
        self._spoken = False
        self._pending = bytearray()
        self._silence = bytearray()

    def feed(self, audio: bytes) -> bytes:
        """Return the audio that can be played now; held-back silence stays inside."""
        self._pending.extend(audio)
        out = bytearray()
        while len(self._pending) >= self._window_bytes:
            window = bytes(self._pending[: self._window_bytes])
            del self._pending[: self._window_bytes]
            samples = np.frombuffer(window, dtype="<i2").astype(np.float64)
            if np.sqrt(np.mean(samples * samples)) < PAUSE_SILENCE_RMS:
                self._silence.extend(window)
                continue
            if self._silence and not self._spoken:
                # Before the first word keep only the end, where the onset fades in.
                del self._silence[: max(len(self._silence) - self._max_leading_bytes, 0)]
            elif self._silence:
                # Keep the edges of the pause so the waveform fades as the model rendered it.
                half = self._max_pause_bytes // 2 & ~1
                if len(self._silence) > self._max_pause_bytes:
                    self._silence[half : len(self._silence) - half] = b""
            out.extend(self._silence)
            self._silence.clear()
            self._spoken = True
            out.extend(window)
        return bytes(out)

    def flush(self) -> bytes:
        """Return what is left once the utterance has ended; trailing silence is kept short."""
        tail = bytes(self._silence[: self._max_pause_bytes // 2 & ~1] + self._pending)
        self._silence.clear()
        self._pending.clear()
        return tail


class QwenTTSService(TTSService):
    """Qwen3-TTS over SGLang-Omni ``POST /v1/audio/speech``, streamed as raw 16-bit mono PCM.

    Each sentence is one HTTP request; an interruption cancels ``run_tts``, which closes the
    response so the server aborts the generation. Each sentence is recorded in ``trace`` with
    its length, first-audio time, duration and audio length. A session can bind
    ``language_provider`` to its current BCP 47 language preference without changing the voice.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        voice: str,
        language: str = "Chinese",
        instructions: str | None = None,
        seed: int | None = None,
        max_new_tokens: int,
        server_sample_rate: int = 24000,
        max_pause_s: float | None = None,
        max_leading_pause_s: float | None = None,
        trace: SessionTrace | None = None,
        **kwargs: Any,
    ):
        """Initialize the service.

        Args:
            base_url: SGLang-Omni server root, e.g. ``http://127.0.0.1:8006``.
            model: Served model name.
            voice: Speaker name.
            language: Qwen3-TTS language name, e.g. ``Chinese``.
            instructions: Optional delivery style applied to every synthesis request.
            seed: Optional sampling seed; does not guarantee consistent prosody.
            max_new_tokens: Codec token cap per request.
            server_sample_rate: Sample rate of the PCM the server streams.
            max_pause_s: Cap on silences inside an utterance; ``None`` keeps them as generated.
            max_leading_pause_s: Cap on the silence before the first word, with ``max_pause_s``.
            trace: The session's trace.
            **kwargs: Additional arguments passed to :class:`TTSService`.
        """
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=TTSSettings(model=model, voice=voice, language=language),
            **kwargs,
        )
        self._text_aggregator = ReplyBoundaryAggregator(
            aggregation_type=self._text_aggregation_mode,
            language=self._text_aggregator.language,
        )
        self._speech_url = f"{base_url.rstrip('/')}/v1/audio/speech"
        self._seed = seed
        self._instructions = instructions
        self._max_new_tokens = max_new_tokens
        self._server_sample_rate = server_sample_rate
        self._max_pause_s = max_pause_s
        self._max_leading_pause_s = max_leading_pause_s
        self.trace = trace or SessionTrace()
        self.language_provider: Callable[[], str] | None = None
        self._session: aiohttp.ClientSession | None = None

    def can_generate_metrics(self) -> bool:
        """Report TTFB and usage metrics."""
        return True

    async def start(self, frame: StartFrame):
        """Open the HTTP session."""
        await super().start(frame)
        self._session = aiohttp.ClientSession()

    async def stop(self, frame: EndFrame):
        """Close the HTTP session once pending audio has played."""
        await super().stop(frame)
        if self._session:
            await self._session.close()
            self._session = None

    async def cancel(self, frame: CancelFrame):
        """Close the HTTP session, dropping any request in flight."""
        await super().cancel(frame)
        if self._session:
            await self._session.close()
            self._session = None

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Synthesize ``text`` and yield its audio as it streams in."""
        assert self._session is not None, "run_tts called before start"
        language = self._settings.language
        if self.language_provider is not None:
            language = synthesis_language(self.language_provider())
        payload = {
            "model": self._settings.model,
            "input": text,
            "voice": self._settings.voice,
            "language": language,
            "seed": self._seed,
            "max_new_tokens": self._max_new_tokens,
            "stream": True,
            "stream_format": "audio",
            "response_format": "pcm",
        }
        if self._instructions:
            payload["instructions"] = self._instructions
        # Drop filter state an interrupted stream may have left behind.
        await self._resampler.reset()
        started_at = time.time()
        # The sentence belongs to the turn it started in, even if a barge-in opens the next.
        turn = self.trace.turn
        started = time.monotonic()
        first_audio_s: float | None = None
        num_audio_bytes = 0
        # Left as is when an interruption cancels the sentence.
        outcome = "interrupted"
        try:
            async with self._session.post(
                self._speech_url, json=payload, headers=inf_auth_headers()
            ) as response:
                if response.status != 200:
                    outcome = "failed"
                    error = await response.text()
                    yield ErrorFrame(
                        error=f"Qwen TTS request failed (status: {response.status}, error: {error})"
                    )
                    return

                await self.start_tts_usage_metrics(text)
                chunks: AsyncIterator[bytes] = response.content.iter_any()
                if self._max_pause_s is not None:
                    chunks = limit_pauses(
                        chunks,
                        PauseLimiter(
                            self._server_sample_rate, self._max_pause_s, self._max_leading_pause_s
                        ),
                    )
                # Chunks can split a sample; the helper carries the odd byte and resamples.
                async for frame in self._stream_audio_frames_from_iterator(
                    chunks,
                    in_sample_rate=self._server_sample_rate,
                    context_id=context_id,
                ):
                    await self.stop_ttfb_metrics()
                    if isinstance(frame, TTSAudioRawFrame):
                        if first_audio_s is None:
                            first_audio_s = time.monotonic() - started
                        num_audio_bytes += len(frame.audio)
                    yield frame
                if self.sample_rate != self._server_sample_rate:
                    tail = await self._resampler.flush()
                    if tail:
                        num_audio_bytes += len(tail)
                        yield TTSAudioRawFrame(tail, self.sample_rate, 1, context_id=context_id)
                outcome = "completed"
                first_audio_ms = (
                    "none" if first_audio_s is None else f"{first_audio_s * 1000:.0f}ms"
                )
                logger.info(
                    f"{self} synthesized {len(text)} chars: first audio {first_audio_ms}, "
                    f"total {(time.monotonic() - started) * 1000:.0f}ms, "
                    f"audio {num_audio_bytes / 2 / self.sample_rate:.2f}s"
                )
        except (aiohttp.ClientError, TimeoutError) as e:
            outcome = "failed"
            yield ErrorFrame(error=f"Qwen TTS request failed: {type(e).__name__}: {e}")
        finally:
            self.trace.record(
                "tts",
                "sentence",
                started_at,
                time.time(),
                turn=turn,
                content={"text": text},
                outcome=outcome,
                num_chars=len(text),
                first_audio_ms=None if first_audio_s is None else first_audio_s * 1000,
                audio_s=num_audio_bytes / 2 / self.sample_rate,
            )


async def limit_pauses(chunks: AsyncIterator[bytes], limiter: PauseLimiter) -> AsyncIterator[bytes]:
    """Pass ``chunks`` through ``limiter``, carrying an odd byte across chunk boundaries."""
    carry = b""
    async for chunk in chunks:
        data = carry + chunk
        even = len(data) & ~1
        carry = data[even:]
        if out := limiter.feed(data[:even]):
            yield out
    if tail := limiter.flush():
        yield tail


class OpenAICompatibleTTSService(OpenAITTSService):
    """``OpenAITTSService`` that accepts any voice name the server knows, e.g. Qwen3 speakers.

    Pipecat's service rejects voices outside OpenAI's own list before sending the request.
    """

    def __init__(self, *, stream_chunk_ms: int = 40, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._stream_chunk_ms = stream_chunk_ms
        self._text_aggregator = ReplyBoundaryAggregator(
            aggregation_type=self._text_aggregation_mode,
            language=self._text_aggregator.language,
        )

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        """Synthesize ``text`` as 24 kHz PCM and yield its audio as it streams in."""
        params: dict[str, Any] = {
            "input": text,
            "model": self._settings.model,
            "voice": self._settings.voice,
            "response_format": "pcm",
        }
        if self._settings.instructions:
            params["instructions"] = self._settings.instructions
        if self._settings.speed:
            params["speed"] = self._settings.speed
        try:
            async with self._client.audio.speech.with_streaming_response.create(
                **params
            ) as response:
                await self.start_tts_usage_metrics(text)
                async for chunk in response.iter_bytes(
                    max(2, self.sample_rate * 2 * self._stream_chunk_ms // 1000)
                ):
                    if chunk:
                        await self.stop_ttfb_metrics()
                        yield TTSAudioRawFrame(chunk, self.sample_rate, 1, context_id=context_id)
        except openai.APIError as e:
            yield ErrorFrame(error=f"OpenAI TTS request failed: {type(e).__name__}: {e}")
