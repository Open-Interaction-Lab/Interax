"""Client messages of the browser page: playback reports, and the latency panel's trace."""

import asyncio

from loguru import logger
from pipecat.frames.frames import CancelFrame, EndFrame, Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIClientMessageFrame,
    RTVIServerMessageFrame,
)

from interax_voice.trace import TURN_DEBUG, SessionTrace

PLAYBACK_UNDERRUN = "playback_underrun"
PLAYBACK_STATS = "playback_stats"
# {"wait_ms": number}: a reply started playing that long after its first audio arrived.
PLAYBACK_STARTED = "playback_started"
# {"on": bool}: the page opened or closed its latency panel.
TRACE = "trace"
# Seconds between trace batches pushed while the page is subscribed.
TRACE_PUSH_INTERVAL_S = 0.25


class ClientMessages(FrameProcessor):
    """Handle and consume the page's client messages; every other frame is passed on.

    ``playback_underrun``, ``playback_stats`` and ``playback_started`` are logged; underruns and
    playback starts are also recorded in ``trace``. ``trace`` subscribes the page to
    ``trace``'s events: while subscribed, new events are pushed every
    :data:`TRACE_PUSH_INTERVAL_S` as one ``turn-debug`` ``trace`` server message, the first
    batch carrying every event kept so far.

    Place it right after ``transport.input()``: the RTVI processor in front of the input
    transport turns client messages into frames that flow downstream from there. Trace
    messages are pushed upstream, which keeps them off the LLM and TTS; the RTVI observer sends
    them either way.
    """

    def __init__(
        self,
        *,
        session: str,
        trace: SessionTrace,
        **kwargs,
    ):
        """Initialize the processor.

        Args:
            session: Names the voice session in each log line.
            trace: The session's trace.
            **kwargs: Additional arguments passed to the parent.
        """
        super().__init__(**kwargs)
        self._session = session
        self._trace = trace
        self._push_task: asyncio.Task | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Handle a client message or forward the frame."""
        await super().process_frame(frame, direction)
        if isinstance(frame, (EndFrame, CancelFrame)):
            await self.stop_pushing()
        if not isinstance(frame, RTVIClientMessageFrame) or frame.type not in (
            PLAYBACK_UNDERRUN,
            PLAYBACK_STATS,
            PLAYBACK_STARTED,
            TRACE,
            "conversation-language",
        ):
            await self.push_frame(frame, direction)
            return
        data = frame.data if isinstance(frame.data, dict) else {}
        if frame.type == "conversation-language":
            return  # Older clients can still send this message.
        # The page's numbers, with anything else it might send dropped before tracing.
        numbers = {
            key: value
            for key, value in data.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if frame.type == PLAYBACK_UNDERRUN:
            logger.info(
                f"Client playback underrun #{data.get('count')} in session {self._session}: "
                f"gap {data.get('gap_ms')}ms, jitter buffer now {data.get('lead_ms')}ms"
            )
            self._trace.record(
                "browser",
                "underrun",
                count=numbers.get("count"),
                gap_ms=numbers.get("gap_ms"),
                lead_ms=numbers.get("lead_ms"),
            )
        elif frame.type == PLAYBACK_STARTED:
            logger.info(
                f"Client playback started in session {self._session}: "
                f"waited {data.get('wait_ms')}ms for the jitter buffer"
            )
            self._trace.record("browser", "playback_started", wait_ms=numbers.get("wait_ms"))
        elif frame.type == PLAYBACK_STATS:
            fields = ", ".join(f"{key} {value}" for key, value in data.items())
            logger.info(f"Client playback stats in session {self._session}: {fields}")
        elif data.get("on") is True:
            self._trace.subscribe(True)
            if self._push_task is None:
                self._push_task = self.create_task(self.push_trace(), "push_trace")
        else:
            self._trace.subscribe(False)
            await self.stop_pushing()

    async def push_trace(self):
        """Push the trace's new events while the page is subscribed."""
        while True:
            events = self._trace.drain()
            if events:
                data = {
                    "type": TURN_DEBUG,
                    "kind": "trace",
                    "events": [event.to_dict() for event in events],
                }
                await self.push_frame(RTVIServerMessageFrame(data=data), FrameDirection.UPSTREAM)
            await asyncio.sleep(TRACE_PUSH_INTERVAL_S)

    async def stop_pushing(self):
        if self._push_task:
            await self.cancel_task(self._push_task)
            self._push_task = None
