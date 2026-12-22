import pytest

pytest.importorskip("pipecat")

from loguru import logger
from pipecat.frames.frames import Frame, TextFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi.frames import (
    RTVIClientMessageFrame,
    RTVIServerMessageFrame,
)
from pipecat.tests.utils import SleepFrame, run_test

from interax_voice.metrics import ClientMessages
from interax_voice.trace import SessionTrace


async def test_underrun_report_is_logged_and_consumed():
    underrun = RTVIClientMessageFrame(
        msg_id="1", type="playback_underrun", data={"count": 3, "gap_ms": 120, "lead_ms": 500}
    )
    other = RTVIClientMessageFrame(msg_id="2", type="something_else", data={"x": 1})
    text = TextFrame(text="hello")
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        down, _ = await run_test(
            ClientMessages(session="client:1", trace=SessionTrace()),
            frames_to_send=[underrun, other, text],
            expected_down_frames=[RTVIClientMessageFrame, TextFrame],
        )
    finally:
        logger.remove(sink)

    assert down[0] is other
    assert down[1] is text
    underrun_lines = [line for line in lines if "underrun" in line]
    assert len(underrun_lines) == 1
    assert "#3" in underrun_lines[0]
    assert "session client:1" in underrun_lines[0]
    assert "120ms" in underrun_lines[0]
    assert "500ms" in underrun_lines[0]


async def test_playback_stats_are_logged_and_consumed():
    stats = RTVIClientMessageFrame(
        msg_id="1",
        type="playback_stats",
        data={"kind": "glitch", "events": 2, "duration_ms": 21, "total_events": 5},
    )
    text = TextFrame(text="hello")
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        down, _ = await run_test(
            ClientMessages(session="client:1", trace=SessionTrace()),
            frames_to_send=[stats, text],
            expected_down_frames=[TextFrame],
        )
    finally:
        logger.remove(sink)

    assert down[0] is text
    assert len(lines) == 1
    assert "playback stats in session client:1: kind glitch, events 2, duration_ms 21" in lines[0]


async def test_playback_start_is_logged_and_traced():
    started = RTVIClientMessageFrame(msg_id="1", type="playback_started", data={"wait_ms": 200})
    underrun = RTVIClientMessageFrame(
        msg_id="2", type="playback_underrun", data={"count": 1, "gap_ms": 80, "lead_ms": "300"}
    )
    trace = SessionTrace()
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    try:
        down, _ = await run_test(
            ClientMessages(session="client:1", trace=trace),
            frames_to_send=[started, underrun, TextFrame(text="hello")],
            expected_down_frames=[TextFrame],
        )
    finally:
        logger.remove(sink)

    [line] = [line for line in lines if "playback started" in line]
    assert "session client:1: waited 200ms" in line
    trace.subscribe(True)
    events = trace.drain()
    assert [(e.track, e.kind, e.attrs) for e in events] == [
        ("browser", "playback_started", {"wait_ms": 200}),
        # A value that is not a number is dropped rather than traced.
        ("browser", "underrun", {"count": 1, "gap_ms": 80, "lead_ms": None}),
    ]


class RecordOnText(FrameProcessor):
    """Records one ASR event per text frame, standing in for the pipeline's components."""

    def __init__(self, trace: SessionTrace):
        super().__init__()
        self.trace = trace

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            self.trace.record("asr", "final", num_chars=len(frame.text))
        await self.push_frame(frame, direction)


def trace_message(on: bool) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(msg_id="t", type="trace", data={"on": on})


async def test_trace_is_pushed_only_while_subscribed():
    trace = SessionTrace()
    trace.record("asr", "open")
    trace.record("asr", "commit", vad_stop_secs=0.2)
    _, up = await run_test(
        Pipeline([ClientMessages(session="client:1", trace=trace), RecordOnText(trace)]),
        frames_to_send=[
            TextFrame(text="一"),
            SleepFrame(sleep=0.4),
            trace_message(True),
            SleepFrame(sleep=0.4),
            TextFrame(text="二二"),
            SleepFrame(sleep=0.4),
            trace_message(False),
            TextFrame(text="三三三"),
            SleepFrame(sleep=0.6),
        ],
    )

    batches = [
        [event["id"] for event in frame.data["events"]]
        for frame in up
        if isinstance(frame, RTVIServerMessageFrame)
    ]
    # Events kept before subscribing come first, then each new one once.
    assert batches == [[1, 2, 3], [4]]
    assert all(
        frame.data["kind"] == "trace" for frame in up if isinstance(frame, RTVIServerMessageFrame)
    )


@pytest.mark.parametrize("data", [{"language": "zh"}, {"language": "invalid"}, {}])
async def test_legacy_language_changes_are_consumed_without_a_reply(data):
    message = RTVIClientMessageFrame(msg_id="language", type="conversation-language", data=data)
    await run_test(
        ClientMessages(session="client:1", trace=SessionTrace()),
        frames_to_send=[message],
        expected_down_frames=[],
        expected_up_frames=[],
    )
