from __future__ import annotations

import asyncio
import base64
import re
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AsyncExitStack
from typing import Literal

import aiohttp
from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.services.settings import STTSettings, TTSSettings
from pipecat.services.stt_service import STTService
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.time import time_now_iso8601
from pipecat.utils.tracing.service_decorators import traced_tts
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from interax_voice.tts import ReplyBoundaryAggregator, synthesis_language

SpeechProtocol = Literal["realtime", "inference"]


class BailianRequestError(ValueError):
    """Provider rejection with a code safe to include in client-facing errors."""


def speech_error(error: Exception) -> str:
    """Expose provider codes while keeping untrusted response content private."""
    return str(error) if isinstance(error, BailianRequestError) else type(error).__name__


class ProviderError(BaseModel):
    code: str = ""


class TaskHeader(BaseModel):
    event: str = ""
    error_code: str = ""


class Sentence(BaseModel):
    model_config = ConfigDict(strict=True)
    text: str = ""
    sentence_end: bool = False
    heartbeat: bool = False


class TaskOutput(BaseModel):
    sentence: Sentence = Field(default_factory=Sentence)


class TaskPayload(BaseModel):
    output: TaskOutput = Field(default_factory=TaskOutput)


class SpeechResponse(BaseModel):
    status: str = ""


class SpeechEvent(BaseModel):
    model_config = ConfigDict(strict=True)
    type: str = ""
    header: TaskHeader = Field(default_factory=TaskHeader)
    payload: TaskPayload = Field(default_factory=TaskPayload)
    response: SpeechResponse = Field(default_factory=SpeechResponse)
    error: ProviderError = Field(default_factory=ProviderError)
    text: str = ""
    stash: str = ""
    transcript: str = ""
    delta: str = ""

    def check_error(self) -> None:
        if (
            self.type
            in {
                "error",
                "conversation.item.input_audio_transcription.failed",
            }
            or self.header.event == "task-failed"
        ):
            code = self.header.error_code or self.error.code
            safe_code = code if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", code) else "request_rejected"
            raise BailianRequestError(f"Bailian rejected the speech request ({safe_code})")
        if self.type == "response.done" and self.response.status != "completed":
            raise ValueError("Bailian synthesis did not complete")


async def speech_event(socket: aiohttp.ClientWebSocketResponse) -> SpeechEvent:
    """Read a validated event and reject provider errors or premature closure."""
    message = await socket.receive()
    if message.type != aiohttp.WSMsgType.TEXT:
        raise ValueError(f"Bailian expected a JSON event, received {message.type.name}")
    event = SpeechEvent.model_validate_json(message.data)
    event.check_error()
    return event


def task_event(
    action: str, task_id: str, payload: dict[str, JsonValue], *, streaming: str = "duplex"
) -> dict[str, JsonValue]:
    """Build the envelope shared by DashScope ASR and TTS tasks."""
    return {
        "header": {"action": action, "task_id": task_id, "streaming": streaming},
        "payload": payload,
    }


async def open_asr(
    http: aiohttp.ClientSession,
    *,
    url: str,
    api_key: str,
    protocol: SpeechProtocol,
    model: str,
    language: str | None,
    sample_rate: int,
    timeout: float,
) -> tuple[aiohttp.ClientWebSocketResponse, str]:
    """Authenticate and configure ASR before returning a ready connection."""
    socket = await asyncio.wait_for(
        http.ws_connect(
            url,
            params={"model": model} if protocol == "realtime" else None,
            headers={"Authorization": f"Bearer {api_key}"},
            max_msg_size=4 * 1024 * 1024,
        ),
        timeout=timeout,
    )
    task_id = uuid.uuid4().hex
    async with AsyncExitStack() as resources:
        resources.push_async_callback(socket.close)
        async with asyncio.timeout(timeout):
            if protocol == "realtime":
                event = await speech_event(socket)
                if event.type != "session.created":
                    raise ValueError("Bailian ASR did not create a session")
                await socket.send_json(
                    {
                        "event_id": uuid.uuid4().hex,
                        "type": "session.update",
                        "session": {
                            "input_audio_format": "pcm",
                            "sample_rate": sample_rate,
                            "input_audio_transcription": {}
                            if language is None
                            else {"language": language},
                            "turn_detection": None,
                        },
                    }
                )
                event = await speech_event(socket)
                if event.type != "session.updated":
                    raise ValueError("Bailian ASR did not accept session settings")
            else:
                parameters: dict[str, JsonValue] = {
                    "format": "pcm",
                    "sample_rate": sample_rate,
                    "language_hints": ["zh", "en"] if language is None else [language],
                }
                if (model.startswith("paraformer-") and model.endswith("-v2")) or model.startswith(
                    ("fun-asr-", "qwen-audio-")
                ):
                    # These ASR families require heartbeat to retain idle tasks on silence.
                    parameters["heartbeat"] = True
                await socket.send_json(
                    task_event(
                        "run-task",
                        task_id,
                        {
                            "task_group": "audio",
                            "task": "asr",
                            "function": "recognition",
                            "model": model,
                            "parameters": parameters,
                            "input": {},
                        },
                    )
                )
                event = await speech_event(socket)
                if event.header.event != "task-started":
                    raise ValueError("Bailian ASR did not start a task")
        resources.pop_all()
        return socket, task_id


class BailianSTTService(STTService):
    """Session-owned streaming ASR using Qwen Realtime or DashScope task events."""

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        protocol: SpeechProtocol,
        model: str,
        language: Language | None,
        sample_rate: int,
        timeout: float,
    ) -> None:
        super().__init__(
            settings=STTSettings(model=model, language=language),
            keepalive_timeout=5 if protocol == "inference" else None,
            keepalive_interval=2,
        )
        self.url = url
        self.api_key = api_key
        self.protocol: SpeechProtocol = protocol
        self.model = model
        self.language = language
        self.server_sample_rate = sample_rate
        self.timeout = timeout
        self.http: aiohttp.ClientSession | None = None
        self.socket: aiohttp.ClientWebSocketResponse | None = None
        self.receive_task: asyncio.Task[None] | None = None
        self.task_id = ""
        self.resampler = create_stream_resampler()
        self.pending_audio = bytearray()
        self.is_speaking = False
        self.audio_bytes = 0
        self.is_finishing = False

    async def start(self, frame: StartFrame) -> None:
        await super().start(frame)
        self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
        try:
            self.socket, self.task_id = await open_asr(
                self.http,
                url=self.url,
                api_key=self.api_key,
                protocol=self.protocol,
                model=self.model,
                language=self.language,
                sample_rate=self.server_sample_rate,
                timeout=self.timeout,
            )
            self.receive_task = self.create_task(self.receive_events())
            self._create_keepalive_task()
        except (aiohttp.ClientError, ConnectionError, TimeoutError, ValueError) as error:
            await self.close()
            await self.push_error(f"Bailian ASR connection failed ({speech_error(error)})")

    async def close(self) -> None:
        await self._cancel_keepalive_task()
        if self.receive_task:
            await self.cancel_task(self.receive_task)
            self.receive_task = None
        if self.socket:
            await self.socket.close()
            self.socket = None
        if self.http:
            await self.http.close()
            self.http = None
        self.pending_audio.clear()

    async def stop(self, frame: EndFrame) -> None:
        try:
            if self.socket and not self.socket.closed:
                self.is_finishing = True
                if self.protocol == "realtime":
                    await self.commit_audio()
                    await self.socket.send_json(
                        {"event_id": uuid.uuid4().hex, "type": "session.finish"}
                    )
                else:
                    tail = await self.resampler.flush()
                    if tail:
                        await self.socket.send_bytes(tail)
                    await self.socket.send_json(
                        task_event("finish-task", self.task_id, {"input": {}})
                    )
                if self.receive_task:
                    async with asyncio.timeout(self.timeout):
                        await asyncio.shield(self.receive_task)
        except (aiohttp.ClientError, ConnectionError, TimeoutError, ValueError) as error:
            await self.push_error(f"Bailian ASR finalization failed ({speech_error(error)})")
        finally:
            await self.close()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame) -> None:
        await self.close()
        await super().cancel(frame)

    async def cleanup(self) -> None:
        await self.close()
        await super().cleanup()

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        if self.socket is None or self.socket.closed:
            return
        audio = await self.resampler.resample(audio, self.sample_rate, self.server_sample_rate)
        try:
            if self.protocol == "inference":
                await self.socket.send_bytes(audio)
            else:
                self.pending_audio.extend(audio)
                if self.is_speaking:
                    await self.flush_audio()
                else:
                    # One second of pre-roll covers audio arriving before the local VAD start.
                    del self.pending_audio[: -self.server_sample_rate * 2]
        except (aiohttp.ClientError, ConnectionError) as error:
            await self.push_error(f"Bailian ASR audio upload failed ({speech_error(error)})")
        yield None

    async def flush_audio(self) -> None:
        if self.pending_audio:
            assert self.socket is not None
            await self.socket.send_json(
                {
                    "event_id": uuid.uuid4().hex,
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(self.pending_audio).decode(),
                }
            )
            self.audio_bytes += len(self.pending_audio)
            self.pending_audio.clear()

    async def commit_audio(self) -> None:
        self.pending_audio.extend(await self.resampler.flush())
        await self.flush_audio()
        if not self.audio_bytes:
            return
        assert self.socket is not None
        # Realtime commits require at least 100 ms of 16-bit mono PCM.
        missing_bytes = self.server_sample_rate // 5 - self.audio_bytes
        if missing_bytes > 0:
            await self.socket.send_json(
                {
                    "event_id": uuid.uuid4().hex,
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(bytes(missing_bytes)).decode(),
                }
            )
        await self.socket.send_json(
            {
                "event_id": uuid.uuid4().hex,
                "type": "input_audio_buffer.commit",
            }
        )
        self.audio_bytes = 0

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if self.protocol != "realtime" or self.socket is None or self.socket.closed:
            return
        try:
            if isinstance(frame, VADUserStartedSpeakingFrame):
                self.is_speaking = True
                await self.flush_audio()
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                self.is_speaking = False
                await self.commit_audio()
        except (aiohttp.ClientError, ConnectionError) as error:
            await self.push_error(f"Bailian ASR commit failed ({speech_error(error)})")

    def _is_keepalive_ready(self) -> bool:
        return self.socket is not None and not self.socket.closed and not self.is_finishing

    async def _send_keepalive(self, silence: bytes) -> None:
        assert self.socket is not None
        await self.socket.send_bytes(bytes(self.server_sample_rate // 10 * 2))

    async def receive_events(self) -> None:
        assert self.socket is not None
        try:
            while True:
                event = await speech_event(self.socket)
                event_type = event.type
                task_type = event.header.event
                if event_type == "session.finished" or task_type == "task-finished":
                    if not self.is_finishing:
                        raise ValueError("Bailian ASR ended before input was finished")
                    return
                if event_type == "conversation.item.input_audio_transcription.completed":
                    text, is_final = event.transcript, True
                elif event_type == "conversation.item.input_audio_transcription.text":
                    text, is_final = event.text + event.stash, False
                elif task_type == "result-generated":
                    sentence = event.payload.output.sentence
                    if sentence.heartbeat:
                        continue
                    text, is_final = sentence.text, sentence.sentence_end
                else:
                    continue
                if not text:
                    continue
                if is_final:
                    await self.push_frame(
                        TranscriptionFrame(
                            text,
                            self._user_id,
                            time_now_iso8601(),
                            self.language,
                            finalized=True,
                        )
                    )
                else:
                    await self.push_frame(
                        InterimTranscriptionFrame(
                            text,
                            self._user_id,
                            time_now_iso8601(),
                            self.language,
                        )
                    )
        except (aiohttp.ClientError, ConnectionError, TimeoutError, ValueError) as error:
            await self.socket.close()
            await self.push_error(f"Bailian ASR stream failed ({speech_error(error)})")


class BailianTTSService(TTSService):
    """Stream PCM from one cancellable cloud WebSocket task per text segment."""

    def __init__(
        self,
        *,
        url: str,
        api_key: str,
        protocol: SpeechProtocol,
        model: str,
        voice: str,
        language: str,
        sample_rate: int,
        timeout: float,
    ) -> None:
        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            # Connect, session creation, configuration and first audio each have a deadline.
            stop_frame_timeout_s=4 * timeout + 1,
            settings=TTSSettings(model=model, voice=voice, language=language),
        )
        self._text_aggregator = ReplyBoundaryAggregator(
            aggregation_type=self._text_aggregation_mode,
            language=self._text_aggregator.language,
        )
        self.url = url
        self.api_key = api_key
        self.protocol: SpeechProtocol = protocol
        self.model = model
        self.voice = voice
        self.language_provider: Callable[[], str] | None = None
        self.language = language
        self.server_sample_rate = sample_rate
        self.timeout = timeout

    def can_generate_metrics(self) -> bool:
        return True

    async def on_turn_context_completed(self) -> None:
        # Failed synchronous requests also need an explicit end to their audio context.
        context_id = self._turn_context_id
        if context_id is not None and self.audio_context_available(context_id):
            await self.append_to_audio_context(context_id, TTSStoppedFrame(context_id=context_id))
            await self.remove_audio_context(context_id)
        await super().on_turn_context_completed()

    async def audio_chunks(
        self, socket: aiohttp.ClientWebSocketResponse, text: str
    ) -> AsyncIterator[bytes]:
        task_id = uuid.uuid4().hex
        is_sambert = self.model.startswith("sambert-")
        if self.protocol == "realtime":
            event = await asyncio.wait_for(speech_event(socket), self.timeout)
            if event.type != "session.created":
                raise ValueError("Bailian TTS did not create a session")
            await socket.send_json(
                {
                    "event_id": uuid.uuid4().hex,
                    "type": "session.update",
                    "session": {
                        "voice": self.voice,
                        "mode": "commit",
                        "language_type": synthesis_language(self.language_provider())
                        if self.language_provider
                        else self.language,
                        "response_format": "pcm",
                        "sample_rate": self.server_sample_rate,
                    },
                }
            )
            event = await asyncio.wait_for(speech_event(socket), self.timeout)
            if event.type != "session.updated":
                raise ValueError("Bailian TTS did not accept session settings")
            await socket.send_json(
                {"event_id": uuid.uuid4().hex, "type": "input_text_buffer.append", "text": text}
            )
            await socket.send_json(
                {"event_id": uuid.uuid4().hex, "type": "input_text_buffer.commit"}
            )
        else:
            parameters: dict[str, JsonValue] = {
                "text_type": "PlainText",
                "format": "pcm",
                "sample_rate": self.server_sample_rate,
            }
            if not is_sambert:
                parameters["voice"] = self.voice
            if self.model.startswith("cosyvoice-") and self.language_provider:
                language = self.language_provider().partition("-")[0].lower()
                if language in {"en", "zh"}:
                    parameters["language_hints"] = [language]
            await socket.send_json(
                task_event(
                    "run-task",
                    task_id,
                    {
                        "task_group": "audio",
                        "task": "tts",
                        "function": "SpeechSynthesizer",
                        "model": self.model,
                        "parameters": parameters,
                        "input": {"text": text} if is_sambert else {},
                    },
                    streaming="out" if is_sambert else "duplex",
                )
            )
            event = await asyncio.wait_for(speech_event(socket), self.timeout)
            if event.header.event != "task-started":
                raise ValueError("Bailian TTS did not start a task")
            if not is_sambert:
                await socket.send_json(
                    task_event("continue-task", task_id, {"input": {"text": text}})
                )
                await socket.send_json(task_event("finish-task", task_id, {"input": {}}))
        has_audio = False
        while True:
            message = await asyncio.wait_for(socket.receive(), self.timeout)
            if message.type == aiohttp.WSMsgType.BINARY:
                has_audio = True
                yield message.data
                continue
            if message.type != aiohttp.WSMsgType.TEXT:
                raise ValueError("Bailian TTS stream closed before completion")
            event = SpeechEvent.model_validate_json(message.data)
            event.check_error()
            event_type = event.type
            task_type = event.header.event
            if event_type == "response.done":
                await socket.send_json({"event_id": uuid.uuid4().hex, "type": "session.finish"})
            if event_type == "response.audio.delta":
                has_audio = True
                yield base64.b64decode(event.delta, validate=True)
            if event_type == "session.finished" or task_type == "task-finished":
                if not has_audio:
                    raise ValueError("Bailian TTS completed without audio")
                return

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        await self._resampler.reset()
        try:
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=None, connect=self.timeout)
            ) as http:
                socket = await asyncio.wait_for(
                    http.ws_connect(
                        self.url,
                        params={"model": self.model} if self.protocol == "realtime" else None,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        max_msg_size=4 * 1024 * 1024,
                    ),
                    timeout=self.timeout,
                )
                async with socket:
                    await self.start_tts_usage_metrics(text)
                    async for frame in self._stream_audio_frames_from_iterator(
                        self.audio_chunks(socket, text),
                        in_sample_rate=self.server_sample_rate,
                        context_id=context_id,
                    ):
                        await self.stop_ttfb_metrics()
                        yield frame
                    if self.sample_rate != self.server_sample_rate:
                        tail = await self._resampler.flush()
                        if tail:
                            yield TTSAudioRawFrame(tail, self.sample_rate, 1, context_id=context_id)
        except (aiohttp.ClientError, ConnectionError, TimeoutError, ValueError) as error:
            yield ErrorFrame(f"Bailian TTS failed ({speech_error(error)})")
