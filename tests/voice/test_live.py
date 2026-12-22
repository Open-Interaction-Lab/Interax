import pytest

pytest.importorskip("pipecat")

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

from openai.types.live.input_transcript_delta_event import InputTranscriptDeltaEvent
from openai.types.live.output_audio_delta_event import OutputAudioDeltaEvent
from openai.types.live.output_transcript_delta_event import OutputTranscriptDeltaEvent
from openai.types.live.response_event import ResponseEvent
from openai.types.live.session_closed_event import SessionClosedEvent
from openai.types.live.session_started_event import SessionStartedEvent
from pipecat.frames.frames import (
    EndFrame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    TTSTextFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.parallel_pipeline import ParallelPipeline
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.filters.identity_filter import IdentityFilter
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams, LLMService
from pipecat.tests.utils import SleepFrame, run_test

from interax_voice.backend.processor import SEND_TOOL
from interax_voice.live import (
    LiveTranscriptionBridge,
    LLMResponsePendingFrame,
    OpenAILiveLLMService,
)


class FakeLiveConnection:
    def __init__(self) -> None:
        self.events: asyncio.Queue[object | None] = asyncio.Queue()
        self.sent: list[dict[str, Any]] = []
        self.input_audio_sent = False

    def __aiter__(self) -> AsyncIterator[object]:
        return self._receive()

    async def _receive(self) -> AsyncIterator[object]:
        while True:
            event = await self.events.get()
            if event is None:
                return
            yield event

    async def send(self, event: dict[str, Any]) -> None:
        self.sent.append(event)
        if event["type"] == "session.start":
            await self.events.put(
                SessionStartedEvent.model_construct(type="session.started", event_id="started")
            )
        elif event["type"] == "session.input_audio.append" and not self.input_audio_sent:
            self.input_audio_sent = True
            asyncio.create_task(self.emit_live_turn())

    async def emit_live_turn(self) -> None:
        await self.events.put(
            InputTranscriptDeltaEvent.model_construct(
                type="session.input_transcript.delta",
                delta="Please prepare two slides",
                event_id="input-1",
                start_ms=0,
                end_ms=800,
            )
        )
        await asyncio.sleep(0.5)
        await self.events.put(
            OutputTranscriptDeltaEvent.model_construct(
                type="session.output_transcript.delta",
                delta="Yes, I heard the first part.",
                event_id="backchannel-text",
                start_ms=800,
                end_ms=1200,
            )
        )
        await self.events.put(
            OutputAudioDeltaEvent.model_construct(
                type="session.output_audio.delta",
                delta=base64.b64encode(b"\x00\x00" * 480).decode("ascii"),
            )
        )
        await asyncio.sleep(0.4)
        await self.events.put(
            InputTranscriptDeltaEvent.model_construct(
                type="session.input_transcript.delta",
                delta=" about the solar system.",
                event_id="input-2",
                start_ms=800,
                end_ms=1400,
            )
        )
        for payload in [
            {"type": "response.created", "response": {"id": "r1"}},
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "call_id": "call1",
                    "name": "send_message",
                    "arguments": json.dumps(
                        {
                            "agent": "interax",
                            "skill": "live-slides",
                            "message": "Please prepare two slides about the solar system.",
                        }
                    ),
                },
            },
            {"type": "response.completed", "response": {"id": "r1"}},
        ]:
            await self.events.put(
                ResponseEvent.model_construct(
                    type="response.event",
                    event_id="event",
                    delegation_id="d1",
                    event=payload,
                )
            )
        await self.events.put(
            OutputTranscriptDeltaEvent.model_construct(
                type="session.output_transcript.delta",
                delta="I will prepare",
                event_id="output-text-1",
                start_ms=1000,
                end_ms=1400,
            )
        )
        await asyncio.sleep(1.0)
        await self.events.put(
            OutputTranscriptDeltaEvent.model_construct(
                type="session.output_transcript.delta",
                delta=" the slides.",
                event_id="output-text-2",
                start_ms=1400,
                end_ms=1800,
            )
        )
        await self.events.put(
            OutputAudioDeltaEvent.model_construct(
                type="session.output_audio.delta",
                delta=base64.b64encode(b"\x00\x00" * 480).decode("ascii"),
            )
        )


class FakeLiveManager:
    def __init__(self, connection: FakeLiveConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeLiveConnection:
        return self.connection

    async def __aexit__(self, *_: object) -> None:
        await self.connection.events.put(None)


class FakeLiveClient:
    def __init__(self, connection: FakeLiveConnection) -> None:
        self.live = self
        self.connection = connection
        self.closed = False

    def connect(self, **_: object) -> FakeLiveManager:
        return FakeLiveManager(self.connection)

    async def close(self) -> None:
        self.closed = True


async def test_gpt_live_streams_audio_transcripts_and_a2a_delegations(monkeypatch):
    connection = FakeLiveConnection()
    client = FakeLiveClient(connection)
    monkeypatch.setattr("interax_voice.live.AsyncOpenAI", lambda **_: client)
    delegated: list[dict[str, Any]] = []
    service = OpenAILiveLLMService(
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        model="gpt-live-1.1",
        voice="marin",
        backend_agent="interax",
        backend_skill="live-slides",
        system_instruction="Speak briefly.",
    )

    async def send_message(params: FunctionCallParams) -> None:
        delegated.append(dict(params.arguments))
        await params.result_callback(
            {"status": "accepted", "agent": "interax", "task_id": "task-1"},
            properties=FunctionCallResultProperties(run_llm=False),
        )

    service.register_function("send_message", send_message)
    context = LLMContext(tools=[SEND_TOOL])
    service.set_context(context)
    downstream, _ = await run_test(
        service,
        frames_to_send=[
            *[InputAudioRawFrame(b"\x00\x00" * 320, 16000, 1) for _ in range(20)],
            SleepFrame(4.0),
        ],
        pipeline_params=PipelineParams(audio_out_sample_rate=24000),
    )

    session_start = next(event for event in connection.sent if event["type"] == "session.start")
    audio_append = next(
        event for event in connection.sent if event["type"] == "session.input_audio.append"
    )
    commentary = [
        event for event in connection.sent if event["type"] == "session.commentary.append"
    ]
    assert session_start["session"]["model"] == "gpt-live-1.1"
    assert session_start["session"]["delegation"]["type"] == "responses"
    assert session_start["session"]["delegation"]["responses"]["tools"][0]["name"] == "send_message"
    assert "Responses backend" in session_start["session"]["instructions"]
    assert len(base64.b64decode(audio_append["audio"])) > 0
    assert len(delegated) == 1
    assert delegated[0]["agent"] == "interax"
    assert delegated[0]["skill"] == "live-slides"
    assert "Please prepare two slides about the solar system." in delegated[0]["message"]
    assert "Yes, I heard the first part." not in delegated[0]["message"]
    tool_outputs = [
        event["item"]
        for event in connection.sent
        if event["type"] == "response.item.create"
        and event["item"]["type"] == "function_call_output"
    ]
    assert json.loads(tool_outputs[0]["output"])["task_id"] == "task-1"
    assert not any(event["type"] == "response.create" for event in connection.sent)
    assert not commentary
    transcripts = [
        frame
        for frame in downstream
        if isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame))
    ]
    assert any(isinstance(frame, InterimTranscriptionFrame) for frame in transcripts)
    assert all(frame.language is None for frame in transcripts)
    user_finals = [frame.text for frame in transcripts if isinstance(frame, TranscriptionFrame)]
    assert user_finals == ["Please prepare two slides about the solar system."]
    output_text = [frame.text for frame in downstream if isinstance(frame, LLMTextFrame)]
    assert output_text == ["Yes, I heard the first part.", "I will prepare", " the slides."]
    assert not any(isinstance(frame, TTSTextFrame) for frame in downstream)
    assert any(isinstance(frame, OutputAudioRawFrame) for frame in downstream)
    assert sum(isinstance(frame, LLMFullResponseStartFrame) for frame in downstream) == 1
    assert sum(isinstance(frame, LLMFullResponseEndFrame) for frame in downstream) == 1
    assert client.closed


@pytest.fixture
def live_service():
    return OpenAILiveLLMService(
        api_key="test-key",
        base_url="https://api.openai.com/v1",
        model="gpt-live-1.1",
        voice="marin",
        backend_agent="interax",
        system_instruction="Speak briefly.",
    )


@pytest.fixture
async def live_timers(live_service, monkeypatch):
    tasks: list[asyncio.Task[None]] = []

    def start(coroutine):
        task = asyncio.create_task(coroutine)
        tasks.append(task)
        return task

    async def cancel(task: asyncio.Task[None]) -> None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    monkeypatch.setattr(live_service, "create_task", start)
    monkeypatch.setattr(live_service, "cancel_task", cancel)
    yield
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.parametrize(
    "release", ["output", "silence", "interrupt", "upstream_interrupt", "disconnect"]
)
async def test_live_reports_pending_response_before_the_first_output(
    live_service, monkeypatch, release
):
    pushed = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", pushed)
    monkeypatch.setattr(live_service, "create_task", asyncio.create_task)

    async def cancel_task(task: asyncio.Task) -> None:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    monkeypatch.setattr(live_service, "cancel_task", cancel_task)
    if release == "silence":
        monkeypatch.setattr("interax_voice.live.FIRST_OUTPUT_TIMEOUT_SECONDS", 0)
    live_service.use_external_asr = True
    await live_service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    frames = [call.args[0] for call in pushed.call_args_list]
    assert [frame.pending for frame in frames if isinstance(frame, LLMResponsePendingFrame)] == [
        True
    ]
    assert not any(isinstance(frame, LLMFullResponseStartFrame) for frame in frames)

    if release == "output":
        monkeypatch.setattr(live_service, "schedule_response_end", AsyncMock())
        await live_service.process_output_transcript_delta("回答。")
    elif release == "silence":
        await live_service._pending_response_task
    elif release in {"interrupt", "upstream_interrupt"}:
        direction = (
            FrameDirection.UPSTREAM
            if release == "upstream_interrupt"
            else FrameDirection.DOWNSTREAM
        )
        await live_service.process_frame(InterruptionFrame(), direction)
    else:
        connection = FakeLiveConnection()
        await connection.events.put(None)
        live_service._connection = connection
        await live_service.receive_events()

    frames = [call.args[0] for call in pushed.call_args_list]
    pending = [frame.pending for frame in frames if isinstance(frame, LLMResponsePendingFrame)]
    assert pending == [True, False]
    if release == "output":
        start = next(
            i for i, frame in enumerate(frames) if isinstance(frame, LLMFullResponseStartFrame)
        )
        released = next(
            i
            for i, frame in enumerate(frames)
            if isinstance(frame, LLMResponsePendingFrame) and not frame.pending
        )
        assert start < released


@pytest.mark.parametrize("source", ["memory", "silent_update", "spoken_update"])
@pytest.mark.parametrize(
    "text",
    ["记忆与后台任务。" * 400, "a " * 2400, "🌙梦e\u0301\n" * 500],
    ids=["chinese", "ascii", "unicode"],
)
async def test_long_live_context_preserves_text_with_bounded_events(live_service, source, text):
    connection = AsyncMock()
    live_service._connection = connection
    if source == "memory":
        await live_service.append_new_context([{"role": "user", "content": text}])
        expected = "user: " + text
    else:
        await live_service.append_context(
            LLMMessagesAppendFrame(
                messages=[{"role": "user", "content": text}],
                run_llm=source == "spoken_update",
            )
        )
        expected = "user: " + text
    events = [
        call.args[0]
        for call in connection.send.call_args_list
        if call.args[0]["type"].startswith("session.")
    ]
    assert all(len(event["content"].encode("utf-8")) <= 500 for event in events)
    assert "".join(event["content"] for event in events) == expected
    assert all(event["delegation_id"] is None for event in events)
    should_speak = source in {"spoken_update", "backend"}
    assert [event["type"] for event in events] == ["session.thinking.append"] * (
        len(events) - 1
    ) + ["session.commentary.append" if should_speak else "session.thinking.append"]


async def test_failed_context_send_can_be_retried(live_service):
    connection = AsyncMock()
    live_service._connection = connection
    connection.send.side_effect = OSError("connection failed")
    messages = [{"role": "user", "content": "remember this request"}]
    with pytest.raises(OSError):
        await live_service.append_new_context(messages)
    connection.send.reset_mock(side_effect=True)
    await live_service.append_new_context(messages)
    assert connection.send.await_count == 2
    await live_service.append_new_context(messages)
    assert connection.send.await_count == 2


@pytest.mark.parametrize(
    "release", ["output", "failed", "send_error", "interrupt", "eof", "timeout"]
)
async def test_tool_continuation_is_pending_until_the_next_response_or_terminal_event(
    live_service, monkeypatch, live_timers, release
):
    connection = FakeLiveConnection()
    live_service._connection = connection
    live_service._received_output_for_input = True
    live_service._pending_calls = {"call1": "r1"}
    live_service._response_calls = {"r1": {"call1"}}
    frames = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", frames)
    monkeypatch.setattr(live_service, "push_error", AsyncMock())
    if release == "timeout":
        monkeypatch.setattr("interax_voice.live.FIRST_OUTPUT_TIMEOUT_SECONDS", 0)

    def pending() -> list[bool]:
        return [
            call.args[0].pending
            for call in frames.call_args_list
            if isinstance(call.args[0], LLMResponsePendingFrame)
        ]

    send = connection.send

    async def send_with_check(event: dict[str, Any]) -> None:
        if event["type"] == "response.create":
            assert pending() == [True]
            if release == "send_error":
                raise OSError("Live connection closed")
        await send(event)

    monkeypatch.setattr(connection, "send", send_with_check)
    await live_service.process_response_event(
        ResponseEvent.model_construct(
            type="response.event",
            event={"type": "response.completed", "response": {"id": "r1"}},
        )
    )
    result = FunctionCallResultFrame(
        function_name="get_task", tool_call_id="call1", arguments={}, result={"message": ""}
    )
    if release == "send_error":
        with pytest.raises(OSError, match="Live connection closed"):
            await live_service.send_delegation_result(result)
    else:
        await live_service.send_delegation_result(result)
        assert pending() == [True]
        if release == "output":
            monkeypatch.setattr(live_service, "schedule_response_end", AsyncMock())
            await live_service.process_output_transcript_delta("补充说明。")
        elif release == "failed":
            await live_service.process_response_event(
                ResponseEvent.model_construct(
                    type="response.event",
                    event={"type": "response.failed", "response": {"id": "r2"}},
                )
            )
        elif release == "interrupt":
            await live_service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        elif release == "eof":
            await connection.events.put(None)
            await live_service.receive_events()
        else:
            await live_service._pending_response_task
    assert pending() == [True, False]


@pytest.mark.parametrize("result_first", [True, False])
@pytest.mark.parametrize(
    "run_llm, should_continue",
    [
        ((None, None), True),
        ((False,), False),
        ((False, False), False),
        ((False, None), True),
        ((None, False), True),
        ((False, True), True),
    ],
)
async def test_tool_results_resume_responses_once_after_all_calls_finish(
    live_service, monkeypatch, live_timers, result_first, run_llm, should_continue
):
    connection = AsyncMock()
    live_service._connection = connection
    monkeypatch.setattr(live_service, "push_frame", AsyncMock())
    call_ids = [f"call{index}" for index in range(len(run_llm))]
    live_service._pending_calls = dict.fromkeys(call_ids, "r1")
    live_service._response_calls = {"r1": set(call_ids)}
    completed = ResponseEvent.model_construct(
        type="response.event",
        event={"type": "response.completed", "response": {"id": "r1"}},
    )
    if not result_first:
        await live_service.process_response_event(completed)
    for call_id, preference in zip(call_ids, run_llm, strict=True):
        result = FunctionCallResultFrame(
            function_name="get_task",
            tool_call_id=call_id,
            arguments={},
            result={"status": "error"} if preference is True else {"message": ""},
            properties=FunctionCallResultProperties(run_llm=preference),
        )
        await live_service.send_delegation_result(result)
        await live_service.send_delegation_result(result)
    if result_first:
        await live_service.process_response_event(completed)
    events = [call.args[0] for call in connection.send.call_args_list]
    assert [event["type"] for event in events] == (
        ["response.item.create"] * len(call_ids) + ["response.create"] * should_continue
    )
    assert (live_service._pending_response_task is not None) == should_continue
    assert json.loads(events[0]["item"]["output"]) == {"message": ""}


async def test_silent_tool_handoff_clears_the_existing_first_output_wait(
    live_service,
    monkeypatch,
    live_timers,
):
    connection = AsyncMock()
    live_service._connection = connection
    output = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", output)
    live_service._pending_calls = {"call1": "r1"}
    live_service._response_calls = {"r1": {"call1"}}
    await live_service.expect_pending_response()
    await live_service.process_response_event(
        ResponseEvent.model_construct(
            type="response.event",
            event={"type": "response.completed", "response": {"id": "r1"}},
        )
    )
    await live_service.send_delegation_result(
        FunctionCallResultFrame(
            function_name="get_task",
            tool_call_id="call1",
            arguments={},
            result={"status": "result"},
            properties=FunctionCallResultProperties(run_llm=False),
        )
    )
    assert [call.args[0].pending for call in output.await_args_list] == [True, False]
    assert [call.args[0]["type"] for call in connection.send.await_args_list] == [
        "response.item.create",
    ]


@pytest.mark.parametrize("timeout", [True, False])
@pytest.mark.parametrize("completed_first", [True, False])
async def test_cancelled_tool_settles_response(
    live_service, monkeypatch, live_timers, timeout, completed_first
):
    connection = AsyncMock()
    live_service._connection = connection
    live_service._pending_calls = {"call1": "r1"}
    live_service._response_calls = {"r1": {"call1"}}
    monkeypatch.setattr(LLMService, "push_frame", AsyncMock())
    completed = ResponseEvent.model_construct(
        type="response.event",
        event={"type": "response.completed", "response": {"id": "r1"}},
    )
    if completed_first:
        await live_service.process_response_event(completed)
    await live_service.push_frame(
        FunctionCallCancelFrame(function_name="send_message", tool_call_id="call1", run_llm=timeout)
    )
    if not completed_first:
        await live_service.process_response_event(completed)
    events = [call.args[0] for call in connection.send.call_args_list]
    assert json.loads(events[0]["item"]["output"])["status"] == "cancelled"
    assert sum(event["type"] == "response.create" for event in events) == int(timeout)
    assert not live_service._pending_calls
    assert not live_service._response_calls


@pytest.mark.parametrize("terminal", ["response.failed", "response.incomplete"])
async def test_failed_response_can_retire_while_tool_output_is_sending(
    live_service, monkeypatch, terminal
):
    connection = AsyncMock()
    live_service._connection = connection
    live_service._pending_calls = {"call1": "r1"}
    live_service._response_calls = {"r1": {"call1"}}
    sending = asyncio.Event()
    release = asyncio.Event()

    async def send(event):
        sending.set()
        await release.wait()

    connection.send.side_effect = send
    monkeypatch.setattr(live_service, "push_error", AsyncMock())
    delivery = asyncio.create_task(
        live_service.send_delegation_result(
            FunctionCallResultFrame(
                function_name="send_message",
                tool_call_id="call1",
                arguments={},
                result={"status": "accepted"},
            )
        )
    )
    await sending.wait()
    await live_service.process_response_event(
        ResponseEvent.model_construct(
            type="response.event", event={"type": terminal, "response": {"id": "r1"}}
        )
    )
    release.set()
    await delivery
    assert not live_service._pending_calls
    assert not live_service._response_calls
    assert connection.send.await_count == 1


async def test_output_delta_is_forwarded_while_user_transcript_is_pending(
    live_service, monkeypatch
):
    pushed = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", pushed)
    monkeypatch.setattr(live_service, "schedule_response_end", AsyncMock())
    live_service._input_turn_active = True
    await live_service.process_output_transcript_delta("我来制作关于梦的 PPT。")
    assert [
        call.args[0].text
        for call in pushed.call_args_list
        if isinstance(call.args[0], LLMTextFrame)
    ] == ["我来制作关于梦的 PPT。"]


async def test_independent_asr_suppresses_native_captions(live_service, monkeypatch):
    live_service.use_external_asr = True
    pushed = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", pushed)
    monkeypatch.setattr(live_service, "create_task", asyncio.create_task)
    monkeypatch.setattr(live_service, "finish_response", AsyncMock())
    await live_service.process_input_transcript_delta("请做关于梦的 PPT")
    live_service._transcript_end_task.cancel()
    await asyncio.gather(live_service._transcript_end_task, return_exceptions=True)
    assert not any(
        isinstance(call.args[0], (TranscriptionFrame, InterimTranscriptionFrame))
        for call in pushed.call_args_list
    )


async def test_external_asr_keeps_vad_pending_when_live_transcript_arrives_late(
    live_service, monkeypatch, live_timers
):
    live_service.use_external_asr = True
    pushed = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", pushed)
    await live_service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await live_service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await live_service.process_input_transcript_delta("迟到的转写。")
    assert [
        call.args[0].pending
        for call in pushed.call_args_list
        if isinstance(call.args[0], LLMResponsePendingFrame)
    ] == [True]


@pytest.mark.parametrize("terminal", ["eof", "error", "closed", "end"])
async def test_ending_live_cancels_a_pending_native_input_transcript(
    live_service, monkeypatch, live_timers, terminal
):
    pushed = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", pushed)
    monkeypatch.setattr(live_service, "push_error", AsyncMock())
    monkeypatch.setattr("interax_voice.live.TRANSCRIPT_IDLE_SECONDS", 0)
    connection = FakeLiveConnection()
    live_service._connection = connection
    await live_service.process_input_transcript_delta("断连前的转写。")
    transcript_timer = live_service._transcript_end_task
    if terminal == "end":
        await live_service.process_frame(EndFrame(), FrameDirection.DOWNSTREAM)
    elif terminal == "error":

        async def receive():
            yield InputTranscriptDeltaEvent.model_construct(
                type="session.input_transcript.delta", delta="还有一句。"
            )
            raise OSError("Live connection closed")

        monkeypatch.setattr(connection, "_receive", receive)
        await live_service.receive_events()
        transcript_timer = live_service._transcript_end_task or transcript_timer
    else:
        if terminal == "closed":
            await connection.events.put(SessionClosedEvent.model_construct(type="session.closed"))
        else:
            await connection.events.put(None)
        await live_service.receive_events()
    await asyncio.gather(transcript_timer, return_exceptions=True)
    assert not any(
        isinstance(call.args[0], (LLMResponsePendingFrame, TranscriptionFrame))
        for call in pushed.call_args_list
    )


async def test_asr_caption_bridge_keeps_finals_and_filters_duplicate_audio():
    bridge = LiveTranscriptionBridge()
    interim = InterimTranscriptionFrame("请做关于梦的", "user", "")
    final = TranscriptionFrame("请做关于梦的 PPT", "user", "")
    frames, _ = await run_test(
        bridge,
        frames_to_send=[
            VADUserStartedSpeakingFrame(),
            InputAudioRawFrame(b"\x00\x00" * 320, 16000, 1),
            interim,
            VADUserStoppedSpeakingFrame(),
            final,
        ],
    )
    assert interim in frames and final in frames
    assert not any(isinstance(frame, InputAudioRawFrame) for frame in frames)
    assert any(isinstance(frame, VADUserStartedSpeakingFrame) for frame in frames)


async def test_close_stops_receiver_before_closing_connection(live_service, monkeypatch):
    receiver = asyncio.create_task(asyncio.Event().wait())
    live_service._receiver = receiver
    order = []

    async def cancel(task):
        order.append("cancel_receiver")
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    async def send(event):
        assert receiver.done()
        order.append(event["type"])

    live_service._connection = AsyncMock()
    live_service._connection.send.side_effect = send
    monkeypatch.setattr(live_service, "cancel_task", cancel)
    await live_service.close_live_session()
    assert order == ["cancel_receiver", "session.close"]


async def test_slow_caption_asr_does_not_delay_or_duplicate_live_audio():
    audio_received = asyncio.Event()

    class SlowASR(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame):
                await asyncio.wait_for(audio_received.wait(), timeout=1)
                await self.push_frame(TranscriptionFrame("关于梦的 PPT", "user", ""))
            await self.push_frame(frame, direction)

    class AudioObserver(FrameProcessor):
        async def process_frame(self, frame, direction):
            await super().process_frame(frame, direction)
            if direction == FrameDirection.DOWNSTREAM and isinstance(frame, InputAudioRawFrame):
                audio_received.set()
            await self.push_frame(frame, direction)

    frames, _ = await run_test(
        Pipeline(
            [
                ParallelPipeline(
                    [IdentityFilter()],
                    [SlowASR(), LiveTranscriptionBridge()],
                ),
                AudioObserver(),
            ]
        ),
        frames_to_send=[InputAudioRawFrame(b"\x00\x00" * 320, 16000, 1), SleepFrame(0.1)],
    )
    assert audio_received.is_set()
    assert sum(isinstance(frame, InputAudioRawFrame) for frame in frames) == 1
    assert [frame.text for frame in frames if isinstance(frame, TranscriptionFrame)] == [
        "关于梦的 PPT"
    ]


@pytest.mark.parametrize("is_followup", [True, False])
async def test_structured_live_tool_call_preserves_a2a_arguments_without_chat_history(
    live_service, monkeypatch, is_followup
):
    connection = FakeLiveConnection()
    live_service._connection = connection
    live_service.set_initial_history(
        [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "你想聊什么？"},
        ]
    )
    arguments = {
        "agent": "interax",
        "message": "制作关于 Poker 双翻的演示文稿，共三页，用于个人学习浏览。每页独立成页。",
        "skill": "live-slides",
    }
    if is_followup:
        arguments = {
            "agent": "interax",
            "message": "第二页补充一个双翻底池分配的具体例子，保留三页。",
            "context_id": "ctx-existing",
            "task_id": "task-existing",
        }
    event = ResponseEvent.model_construct(
        type="response.event",
        event_id="tool-event",
        delegation_id="d1",
        event={
            "type": "response.output_item.done",
            "item": {
                "type": "function_call",
                "id": "fc1",
                "call_id": "call1",
                "name": "send_message",
                "arguments": json.dumps(arguments),
            },
        },
    )
    await connection.events.put(
        ResponseEvent.model_construct(
            type="response.event",
            delegation_id="d1",
            event={"type": "response.created", "response": {"id": "r1"}},
        )
    )
    await connection.events.put(event)
    await connection.events.put(event)
    await connection.events.put(None)
    calls = AsyncMock()
    monkeypatch.setattr(live_service, "run_function_calls", calls)
    await live_service.receive_events()
    assert calls.await_count == 1
    assert calls.call_args.args[0][0].arguments == arguments


async def test_final_transcript_survives_base_speaking_flag_changes(live_service, monkeypatch):
    pushed = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", pushed)
    live_service._input_turn_active = True
    live_service._input_transcript = "用户的完整发言"
    live_service._user_speaking = False
    monkeypatch.setattr(live_service, "create_task", asyncio.create_task)
    await live_service.finish_user_turn_now()
    live_service._pending_response_task.cancel()
    await asyncio.gather(live_service._pending_response_task, return_exceptions=True)
    transcripts = [
        call for call in pushed.call_args_list if isinstance(call.args[0], TranscriptionFrame)
    ]
    assert len(transcripts) == 2
    assert {call.args[1] for call in transcripts} == {
        FrameDirection.UPSTREAM,
        FrameDirection.DOWNSTREAM,
    }
    assert all(call.args[0].text == "用户的完整发言" for call in transcripts)
    assert live_service._input_turn_active is False


async def test_tool_continuation_resets_pending_timer_instead_of_reusing_round_one(
    live_service, monkeypatch
):
    from interax_voice import live as live_module

    monkeypatch.setattr(live_module, "FIRST_OUTPUT_TIMEOUT_SECONDS", 0.08)
    pushed: list[Any] = []

    async def capture(frame, direction=FrameDirection.DOWNSTREAM):
        pushed.append(frame)

    monkeypatch.setattr(live_service, "push_frame", capture)
    monkeypatch.setattr(live_service, "create_task", asyncio.create_task)

    async def cancel_task(task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    monkeypatch.setattr(live_service, "cancel_task", cancel_task)

    await live_service.expect_pending_response()
    await asyncio.sleep(0.05)
    # Round 1 only invoked a tool and never produced output; round 2 must get a fresh timeout.
    await live_service.expect_pending_response(tool_continuation=True)
    await asyncio.sleep(0.045)
    pending_frames = [f for f in pushed if isinstance(f, live_module.LLMResponsePendingFrame)]
    assert [f.pending for f in pending_frames] == [True]
    await live_service.finish_pending_response()
    pending_frames = [f for f in pushed if isinstance(f, live_module.LLMResponsePendingFrame)]
    assert [f.pending for f in pending_frames] == [True, False]
