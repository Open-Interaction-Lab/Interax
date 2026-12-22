from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

import aiohttp
from loguru import logger
from openai.types.audio import Transcription
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessorSetup
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.settings import STTSettings
from pipecat.services.stt_service import STTService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601

from interax_voice.upstream_auth import inf_auth_headers

SERVER_SAMPLE_RATE = 16000
# One HTTP request per 40 ms limits request overhead while keeping SGLang's streaming cadence.
HTTP_AUDIO_BATCH_BYTES = SERVER_SAMPLE_RATE * 2 * 40 // 1000
# Audio kept from before VADUserStartedSpeakingFrame; covers the VAD start_secs (0.2 s default).
PREROLL_SECS = 1.0
# Commit-to-final latency bound; measured 35-164 ms on A800 with one stream (omni_serving README).
QWEN_REALTIME_TTFS_P99 = 1.0
# Qwen3-ASR canonical language names mapped to the language carried on transcription frames.
QWEN_LANGUAGES = {"Chinese": Language.ZH, "Cantonese": Language.YUE, "English": Language.EN}


class OpenAICompatibleSTTService(OpenAISTTService):
    """Pipecat 1.14 requires a fixed language in its OpenAI transcription request."""

    async def _transcribe(self, audio: bytes) -> Transcription:
        if self._settings.language is not None:
            return await super()._transcribe(audio)
        model = self._settings.model
        assert isinstance(model, str)
        result = await self._client.audio.transcriptions.create(
            file=("audio.wav", audio, "audio/wav"), model=model
        )
        assert isinstance(result, Transcription)
        return result


class QwenRealtimeSTTService(STTService):
    """Qwen3-ASR over the GPU service's HTTP audio/SSE event adapter.

    Server-side turn detection is off: audio is streamed from each ``VADUserStartedSpeakingFrame``
    (plus a short pre-roll) and committed on ``VADUserStoppedSpeakingFrame``, so a local VAD must
    run upstream. Interim results carry the segment's full current text, replacing the previous one.
    """

    def __init__(
        self,
        *,
        url: str,
        language: str | None = None,
        ttfs_p99_latency: float | None = QWEN_REALTIME_TTFS_P99,
        **kwargs: Any,
    ):
        """Initialize the service.

        Args:
            url: Session endpoint, e.g. ``http://127.0.0.1:8000/v1/realtime/sessions``.
            language: Optional language hint; None lets Qwen3-ASR detect the spoken language.
            ttfs_p99_latency: P99 seconds from speech end to the final transcript.
            **kwargs: Additional arguments passed to :class:`WebsocketSTTService`.
        """
        super().__init__(
            settings=STTSettings(model=None, language=language),
            ttfs_p99_latency=ttfs_p99_latency,
            **kwargs,
        )
        self._url = url
        self._session_language = language
        self._resampler = create_stream_resampler()
        self._receive_task: asyncio.Task[None] | None = None
        self._session_ready = asyncio.Event()
        self._http: aiohttp.ClientSession | None = None
        self._session_id: str | None = None
        self._segment_open = False
        # Resampled audio not yet sent; bounded to PREROLL_SECS while no segment is open.
        self._pending_audio = bytearray()

    def can_generate_metrics(self) -> bool:
        """Report TTFB and usage metrics."""
        return True

    async def setup(self, setup: FrameProcessorSetup):
        """Set up the HTTP session and open a realtime SSE session."""
        await super().setup(setup)
        self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
        try:
            await self._open_sse_session()
            self._session_ready.set()
            self._receive_task = self.create_task(self._receive_sse_events())
        except (aiohttp.ClientError, TimeoutError, KeyError, ValueError) as error:
            await self.push_error(
                f"Unable to open Qwen realtime ASR SSE session: {error}", exception=error
            )

    async def cleanup(self):
        """Close the SSE stream and its HTTP client."""
        await super().cleanup()
        await self._close_http_session()

    async def stop(self, frame: EndFrame):
        """Tell the server the input is done, then close the SSE session."""
        if self._session_ready.is_set():
            await self.send_event({"type": "transcription.done"})
        await super().stop(frame)
        await self._close_http_session()

    async def cancel(self, frame):
        await super().cancel(frame)
        await self._close_http_session()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        """Stream audio while a segment is open; otherwise keep it as pre-roll."""
        self._pending_audio += await self._resampler.resample(
            audio, self.sample_rate, SERVER_SAMPLE_RATE
        )
        if self._segment_open and self._session_ready.is_set():
            await self.flush_audio()
        elif not self._segment_open:
            del self._pending_audio[: -int(PREROLL_SECS * SERVER_SAMPLE_RATE) * 2]
        yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Open a segment on VAD start and commit it on VAD stop."""
        await super().process_frame(frame, direction)
        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._segment_open = True
            if self._session_ready.is_set():
                await self.flush_audio(force=True)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._segment_open = False
            if self._session_ready.is_set():
                await self.flush_audio(force=True)
                await self.send_event({"type": "input_audio_buffer.commit"})
            self._pending_audio.clear()

    async def send_event(self, event: dict[str, Any]) -> None:
        """Translate realtime protocol control events into HTTP requests."""
        if not self._http or not self._session_id:
            return
        if event["type"] == "input_audio_buffer.commit":
            path = "commit"
        elif event["type"] == "transcription.done":
            path = "done"
        else:
            return
        url = f"{self._url.rstrip('/')}/{self._session_id}"
        if path:
            url += f"/{path}"
        try:
            async with self._http.request("POST", url, headers=inf_auth_headers()) as response:
                response.raise_for_status()
        except (aiohttp.ClientError, TimeoutError) as error:
            logger.warning(f"{self} dropped {event['type']}: {error}")

    async def flush_audio(self, *, force: bool = False) -> None:
        """Upload pending PCM audio to the SSE adapter."""
        if not self._pending_audio or (
            len(self._pending_audio) < HTTP_AUDIO_BATCH_BYTES and not force
        ):
            return
        audio = bytes(self._pending_audio)
        self._pending_audio.clear()
        if not self._http or not self._session_id:
            return
        try:
            async with self._http.post(
                f"{self._url.rstrip('/')}/{self._session_id}/audio",
                data=audio,
                headers={**inf_auth_headers(), "Content-Type": "application/octet-stream"},
            ) as response:
                response.raise_for_status()
        except (aiohttp.ClientError, TimeoutError) as error:
            await self.push_error(
                f"Qwen realtime ASR audio upload failed: {error}", exception=error
            )

    async def _receive_sse_events(self) -> None:
        """Read line-delimited SSE data and dispatch the original ASR events."""
        while self._session_ready.is_set():
            assert self._http is not None and self._session_id is not None
            url = f"{self._url.rstrip('/')}/{self._session_id}/events"
            try:
                async with self._http.get(url, headers=inf_auth_headers()) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        if not line.startswith(b"data:"):
                            continue
                        message = line[5:].strip().decode("utf-8")
                        event = json.loads(message)
                        if event.get("error", {}).get("code") == "backend_disconnected":
                            break
                        await self.handle_server_event(message)
                if not self._session_ready.is_set():
                    return
                await asyncio.sleep(0.1)
                await self._open_sse_session()
            except asyncio.CancelledError:
                raise
            except (aiohttp.ClientError, TimeoutError, KeyError, ValueError) as error:
                if not self._session_ready.is_set():
                    return
                logger.warning(f"{self} SSE connection lost; reconnecting: {error}")
                await asyncio.sleep(0.25)
                try:
                    await self._open_sse_session()
                except (aiohttp.ClientError, TimeoutError, KeyError, ValueError) as reconnect_error:
                    await self.push_error(
                        f"Qwen realtime ASR SSE reconnect failed: {reconnect_error}",
                        exception=reconnect_error,
                    )
                    return

    async def _open_sse_session(self) -> None:
        assert self._http is not None
        async with self._http.post(
            self._url,
            json={"language": self._session_language},
            headers=inf_auth_headers(),
            timeout=aiohttp.ClientTimeout(total=15),
        ) as response:
            response.raise_for_status()
            self._session_id = (await response.json())["session_id"]

    async def _close_http_session(self) -> None:
        self._session_ready.clear()
        if self._http and self._session_id:
            try:
                async with self._http.delete(
                    f"{self._url.rstrip('/')}/{self._session_id}", headers=inf_auth_headers()
                ) as response:
                    if response.status not in (200, 404):
                        logger.warning(
                            f"{self} could not close ASR session: HTTP {response.status}"
                        )
            except aiohttp.ClientError:
                pass
        if self._receive_task:
            self._receive_task.cancel()
            self._receive_task = None
        if self._http:
            await self._http.close()
            self._http = None
        self._session_id = None

    async def handle_server_event(self, message: str | bytes) -> None:
        """Handle one server event of the transcription session."""
        event = json.loads(message)
        event_type = event["type"]
        if event_type == "session.created":
            # The server rejects language changes once audio is buffered, so this goes first.
            await self.send_event(
                {
                    "type": "session.update",
                    "session": {"language": self._session_language, "turn_detection": None},
                }
            )
            self._session_ready.set()
            if self._segment_open:
                await self.flush_audio()
        elif event_type == "transcription.segment":
            text = event["text"]
            language = QWEN_LANGUAGES.get(str(self._session_language))
            if not event["is_final"]:
                await self.push_frame(
                    InterimTranscriptionFrame(
                        text, self._user_id, time_now_iso8601(), language, result=event
                    )
                )
            elif text:
                await self.emit_stt_usage_metrics()
                await self.push_frame(
                    TranscriptionFrame(
                        text,
                        self._user_id,
                        time_now_iso8601(),
                        language,
                        result=event,
                        finalized=True,
                    )
                )
        elif event_type == "error":
            error = event["error"]
            await self.push_error(f"Qwen realtime ASR error [{error['code']}]: {error['message']}")
        else:
            logger.debug(f"{self} ignored server event {event_type}")
