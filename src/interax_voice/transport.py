"""WebSocket transport that sends bot audio a bounded amount ahead of real time."""

import asyncio
import time
from collections.abc import Sequence
from typing import Protocol

from fastapi import WebSocket
from pipecat.frames.frames import OutputAudioRawFrame
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)


class AudioSink(Protocol):
    """Takes a copy of a session's audio as it reaches or leaves the server."""

    def write(self, audio: bytes, at: float) -> None:
        """Take ``audio`` (16-bit mono PCM) that reached or left at server time ``at``."""
        ...


class SendAheadOutputTransport(FastAPIWebsocketOutputTransport):
    """Write bot audio up to ``max_ahead_s`` ahead of playback instead of in lockstep with it.

    Pipecat paces WebSocket audio at exactly real time, so the browser's buffer never holds
    more than its start-up lead and any network stall longer than that is heard as a gap.
    Sending ahead lets the client build a cushion without delaying the start of playback.
    Every audio write also goes to each of ``audio_sinks`` (the playback diagnosis capture,
    the session recording) with its send time.
    """

    def __init__(self, *args, max_ahead_s: float, audio_sinks: Sequence[AudioSink] = (), **kwargs):
        super().__init__(*args, **kwargs)
        self._max_ahead_s = max_ahead_s
        self._audio_sinks = audio_sinks

    async def write_audio_frame(self, frame: OutputAudioRawFrame) -> bool:
        # The parent writes first and then sleeps, so the time before the call is the send time.
        sent_at = time.time()
        written = await super().write_audio_frame(frame)
        if written:
            for sink in self._audio_sinks:
                sink.write(frame.audio, sent_at)
        return written

    async def _write_audio_sleep(self):
        # _next_send_time is when the client finishes playing what was sent; Pipecat resets
        # it to 0 on start and on interruption, which restarts the send-ahead budget.
        now = time.monotonic()
        self._next_send_time = max(self._next_send_time, now) + self._send_interval
        await asyncio.sleep(max(0.0, self._next_send_time - now - self._max_ahead_s))


class SendAheadWebsocketTransport(FastAPIWebsocketTransport):
    """``FastAPIWebsocketTransport`` whose output is a :class:`SendAheadOutputTransport`."""

    def __init__(
        self,
        websocket: WebSocket,
        params: FastAPIWebsocketParams,
        max_ahead_s: float,
        audio_sinks: Sequence[AudioSink] = (),
    ):
        super().__init__(websocket=websocket, params=params)
        self._output = SendAheadOutputTransport(
            self,
            self._client,
            self._params,
            name=self._output_name,
            max_ahead_s=max_ahead_s,
            audio_sinks=audio_sinks,
        )
