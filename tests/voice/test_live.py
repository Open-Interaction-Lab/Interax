import pytest

pytest.importorskip("pipecat")

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, Mock

import aiohttp
from openai.types.live.error_event import ErrorEvent
from openai.types.live.input_transcript_delta_event import InputTranscriptDeltaEvent
from openai.types.live.output_audio_delta_event import OutputAudioDeltaEvent
from openai.types.live.output_transcript_delta_event import OutputTranscriptDeltaEvent
from openai.types.live.response_event import ResponseEvent
from openai.types.live.session_closed_event import SessionClosedEvent
from openai.types.live.session_started_event import SessionStartedEvent
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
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
from interax_voice.pipeline import create_pipeline
from interax_voice.services import OpenAILiveLLMConfig

from .test_pipeline import (
    CONNECT_WAIT,
    LLM_KEY_ENV,
    PIPELINE_PARAMS,
    FakeASR,
    FakeInterax,
    FakeModels,
    FakeTransport,
    fake_upstreams,
    utterance,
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


@pytest.mark.parametrize("quick_answer", [False, True], ids=["after-idle", "before-idle"])
@pytest.mark.parametrize("prefix", ["", "<answer> "], ids=["single-tag", "adjacent-tags"])
async def test_live_clarification_blocks_until_the_user_answers(
    monkeypatch: pytest.MonkeyPatch,
    quick_answer: bool,
    prefix: str,
) -> None:
    class ClarifyingConnection(FakeLiveConnection):
        async def emit_live_turn(self) -> None:
            async def user_input(text: str) -> None:
                await self.events.put(
                    InputTranscriptDeltaEvent.model_construct(
                        type="session.input_transcript.delta",
                        delta=text,
                    )
                )

            async def delegate(call_id: str, message: str) -> None:
                for event in [
                    {"type": "response.created", "response": {"id": call_id}},
                    {
                        "type": "response.output_item.done",
                        "item": {
                            "type": "function_call",
                            "call_id": call_id,
                            "name": "send_message",
                            "arguments": json.dumps({"agent": "interax", "message": message}),
                        },
                    },
                    {"type": "response.completed", "response": {"id": call_id}},
                ]:
                    await self.events.put(
                        ResponseEvent.model_construct(
                            type="response.event",
                            delegation_id=call_id,
                            event=event,
                        )
                    )

            await user_input("Make a chart")
            await asyncio.sleep(0.1 if quick_answer else 1.3)
            for delta in (prefix + "<needs_", "clarification>Who is it for?"):
                await self.events.put(
                    OutputTranscriptDeltaEvent.model_construct(
                        type="session.output_transcript.delta",
                        delta=delta,
                    )
                )
            await asyncio.sleep(0.15)
            await delegate("during-question", "Too early")
            if not quick_answer:
                await asyncio.sleep(2.05)
                await delegate("after-idle", "Still too early")
                await asyncio.sleep(0.15)
                await user_input(" ")
                await delegate("after-empty-transcript", "Still too early")
            await asyncio.sleep(0.1)
            await user_input("For beginners")
            await delegate("after-answer", "Prepare it for beginners")

    connection = ClarifyingConnection()
    monkeypatch.setattr("interax_voice.live.AsyncOpenAI", lambda **_: FakeLiveClient(connection))
    monkeypatch.setenv(LLM_KEY_ENV, "test-key")
    backend = FakeInterax()
    backend.completed = False
    async with (
        fake_upstreams(FakeASR([], {}), FakeModels([]), backend) as config,
        aiohttp.ClientSession() as http,
    ):
        config.llm = OpenAILiveLLMConfig(api_key_env=LLM_KEY_ENV, use_external_asr=False)
        await run_test(
            create_pipeline(config, FakeTransport(), http, "client:1"),
            frames_to_send=[
                SleepFrame(CONNECT_WAIT),
                *utterance(),
                SleepFrame(1.0 if quick_answer else 4.3),
            ],
            pipeline_params=PIPELINE_PARAMS,
        )

    expected = {
        "during-question": "blocked_by_clarification",
        "after-answer": "accepted",
    }
    if not quick_answer:
        expected.update(
            {
                "after-idle": "blocked_by_clarification",
                "after-empty-transcript": "blocked_by_clarification",
            }
        )
    assert {
        item["call_id"]: json.loads(item["output"])["status"]
        for event in connection.sent
        if event["type"] == "response.item.create"
        and (item := event["item"])["type"] == "function_call_output"
    } == expected
    assert backend.calls == [
        (
            "SendMessage",
            {
                "agent": "interax",
                "message": "Prepare it for beginners",
                "metadata": {"conversation_language": "en"},
            },
        ),
    ]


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
    assert sum(event["type"] == "response.create" for event in connection.sent) == 1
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
        await live_service._pending_response.timer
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


async def test_live_is_not_sent_its_own_conversation(live_service, monkeypatch, live_timers):
    connection = AsyncMock()
    live_service._connection = connection
    monkeypatch.setattr(live_service, "push_frame", AsyncMock())
    monkeypatch.setattr(live_service, "broadcast_frame", AsyncMock())
    for delta in ("Show me", " a heat pump"):
        await live_service.process_input_transcript_delta(delta)
    for delta in ("Sure — a diagram", " or an animation?"):
        await live_service.process_output_transcript_delta(delta)
    await live_service.append_new_context(
        [
            {"role": "user", "content": "The user likes animations.\n\nShow me a heat pump"},
            {"role": "assistant", "content": "Sure — a diagram or an animation?"},
            {"role": "user", "content": "Show me a heat pump"},
            {"role": "assistant", "content": "Narration from the lecture."},
        ]
    )
    sent = [
        call.args[0]["content"]
        for call in connection.send.await_args_list
        if call.args[0]["type"] == "session.thinking.append"
    ]
    assert sent == ["user: The user likes animations.", "assistant: Narration from the lecture."]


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
    monkeypatch.setattr(live_service, "run_function_calls", AsyncMock())
    await emit_response_event(live_service, "r1", "response.created")
    await emit_tool_call(live_service, "r1", "call1")
    frames = AsyncMock()
    errors = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", frames)
    monkeypatch.setattr(live_service, "push_error", errors)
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
    await emit_response_event(live_service, "r1", "response.completed")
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
            await emit_response_event(live_service, "r2", "response.created", delegation_id="r1")
            await emit_response_event(live_service, "r2", "response.failed", delegation_id="r1")
        elif release == "interrupt":
            await live_service.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        elif release == "eof":
            await connection.events.put(None)
            await live_service.receive_events()
        else:
            await live_service._pending_response.timer
    assert pending() == [True, False]
    assert sum(event["type"] == "response.create" for event in connection.sent) == (
        0 if release == "send_error" else 2 if release == "timeout" else 1
    )
    if release == "timeout":
        errors.assert_awaited_once_with("OpenAI Live response timed out after retry")
    elif release == "send_error":
        assert errors.await_count == 1
        assert errors.await_args is not None
        assert errors.await_args.args == ("OpenAI Live response continuation failed",)
    elif release in {"output", "interrupt"}:
        errors.assert_not_awaited()


@pytest.mark.parametrize("result_first", [True, False])
@pytest.mark.parametrize(
    "run_llm, expects_reply",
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
    live_service, monkeypatch, live_timers, result_first, run_llm, expects_reply
):
    connection = AsyncMock()
    live_service._connection = connection
    monkeypatch.setattr(live_service, "push_frame", AsyncMock())
    monkeypatch.setattr(live_service, "run_function_calls", AsyncMock())
    call_ids = [f"call{index}" for index in range(len(run_llm))]
    await emit_response_event(live_service, "r1", "response.created")
    for call_id in call_ids:
        await emit_tool_call(live_service, "r1", call_id)
    if not result_first:
        await emit_response_event(live_service, "r1", "response.completed")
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
        await emit_response_event(live_service, "r1", "response.completed")
    events = [call.args[0] for call in connection.send.call_args_list]
    assert [event["type"] for event in events] == (
        ["response.item.create"] * len(call_ids) + ["response.create"]
    )
    assert (live_service._pending_response is not None) == expects_reply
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
    monkeypatch.setattr(live_service, "run_function_calls", AsyncMock())
    await live_service.expect_pending_response()
    await emit_response_event(live_service, "r1", "response.created")
    await emit_tool_call(live_service, "r1", "call1")
    await emit_response_event(live_service, "r1", "response.completed")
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
        "response.create",
    ]


async def emit_response_event(
    service: OpenAILiveLLMService,
    response_id: str,
    event_type: str,
    *,
    delegation_id: str | None = None,
) -> None:
    await service.process_response_event(
        ResponseEvent.model_construct(
            type="response.event",
            delegation_id=delegation_id or response_id,
            event={"type": event_type, "response": {"id": response_id}},
        )
    )


async def emit_tool_call(service: OpenAILiveLLMService, response_id: str, call_id: str) -> None:
    await service.process_response_event(
        ResponseEvent.model_construct(
            type="response.event",
            delegation_id=response_id,
            event={
                "type": "response.output_item.done",
                "response_id": response_id,
                "item": {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": "get_task",
                    "arguments": "{}",
                },
            },
        )
    )


def tool_result(
    call_id: str, *, run_llm: bool = True, is_final: bool = True
) -> FunctionCallResultFrame:
    return FunctionCallResultFrame(
        function_name="get_task",
        tool_call_id=call_id,
        arguments={},
        result={"status": "result"},
        properties=FunctionCallResultProperties(run_llm=run_llm, is_final=is_final),
    )


@pytest.fixture
def live_wire(live_service, monkeypatch, live_timers):
    connection = FakeLiveConnection()
    live_service._connection = connection
    live_service.use_external_asr = True
    # The tool bridge replies by publishing Pipecat result frames in these tests.
    monkeypatch.setattr(live_service, "run_function_calls", AsyncMock())
    output = AsyncMock()
    monkeypatch.setattr(LLMService, "push_frame", output)
    return connection, output


def pending_updates(output: AsyncMock) -> list[bool]:
    return [
        call.args[0].pending
        for call in output.await_args_list
        if isinstance(call.args[0], LLMResponsePendingFrame)
    ]


async def emit_vad_turn(service: OpenAILiveLLMService) -> None:
    await service.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
    await service.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)


@pytest.mark.parametrize("completed_first", [True, False])
async def test_live_waits_past_first_output_timeout_for_tool_result(
    live_service, live_wire, monkeypatch, completed_first
):
    connection, output = live_wire
    monkeypatch.setattr("interax_voice.live.FIRST_OUTPUT_TIMEOUT_SECONDS", 0)
    await emit_vad_turn(live_service)
    await emit_response_event(live_service, "r1", "response.created")
    await emit_tool_call(live_service, "r1", "call1")
    if completed_first:
        await emit_response_event(live_service, "r1", "response.completed")

    await asyncio.wait_for(live_service._pending_response.timer, timeout=2)
    assert connection.sent == []
    assert pending_updates(output) == [True]

    await live_service.push_frame(tool_result("call1"))
    if not completed_first:
        assert [event["type"] for event in connection.sent] == ["response.item.create"]
        await emit_response_event(live_service, "r1", "response.completed")
    await live_service.process_output_transcript_delta("工具已返回。")
    assert [event["type"] for event in connection.sent] == [
        "response.item.create",
        "response.create",
    ]
    assert pending_updates(output) == [True, False]


async def test_late_silent_tool_result_leaves_next_turn_free_to_retry_once(
    live_service, live_wire, monkeypatch
):
    connection, output = live_wire
    monkeypatch.setattr("interax_voice.live.FIRST_OUTPUT_TIMEOUT_SECONDS", 0)
    await emit_vad_turn(live_service)
    await emit_response_event(live_service, "old", "response.created")
    await emit_tool_call(live_service, "old", "old-call")
    await emit_response_event(live_service, "old", "response.completed")
    await emit_vad_turn(live_service)

    await live_service.push_frame(tool_result("old-call", run_llm=False))
    await emit_response_event(
        live_service, "old-continuation", "response.created", delegation_id="old"
    )
    silence = base64.b64encode(b"\x00\x00" * 480).decode("ascii")
    await live_service.process_output_audio_delta(silence)
    assert pending_updates(output) == [True, False, True]
    await asyncio.wait_for(live_service._pending_response.timer, timeout=2)
    assert [event["type"] for event in connection.sent] == [
        "response.item.create",
        "response.create",
        "response.create",
    ]
    assert pending_updates(output) == [True, False, True, False]


async def test_live_does_not_retry_while_sending_tool_continuation(
    live_service, live_wire, monkeypatch
):
    connection, output = live_wire
    monkeypatch.setattr("interax_voice.live.FIRST_OUTPUT_TIMEOUT_SECONDS", 0)
    await emit_vad_turn(live_service)
    await emit_response_event(live_service, "r1", "response.created")
    await emit_tool_call(live_service, "r1", "call1")
    await emit_response_event(live_service, "r1", "response.completed")

    send = connection.send
    sending = asyncio.Event()
    release = asyncio.Event()

    async def hold_continuation(event: dict[str, Any]) -> None:
        await send(event)
        if event["type"] == "response.create" and not sending.is_set():
            sending.set()
            await release.wait()

    monkeypatch.setattr(connection, "send", hold_continuation)
    delivery = asyncio.create_task(live_service.push_frame(tool_result("call1")))
    try:
        await asyncio.wait_for(sending.wait(), timeout=2)
        assert live_service._pending_response.timer is None
        assert [event["type"] for event in connection.sent] == [
            "response.item.create",
            "response.create",
        ]
        assert pending_updates(output) == [True]
    finally:
        release.set()
        await delivery
    await live_service.process_output_transcript_delta("工具已返回。")
    assert pending_updates(output) == [True, False]


@pytest.mark.parametrize("completed_first", [True, False])
async def test_live_submits_out_of_order_final_results_once_before_continuing(
    live_service, live_wire, monkeypatch, completed_first
):
    connection, _ = live_wire
    await emit_vad_turn(live_service)
    await emit_response_event(live_service, "r1", "response.created")
    await emit_tool_call(live_service, "r1", "call1")
    await emit_tool_call(live_service, "r1", "call2")
    if completed_first:
        await emit_response_event(live_service, "r1", "response.completed")

    sending = asyncio.Event()
    release = asyncio.Event()
    send = connection.send

    async def hold_first_send(event: dict[str, Any]) -> None:
        if not sending.is_set():
            sending.set()
            await release.wait()
        await send(event)

    monkeypatch.setattr(connection, "send", hold_first_send)
    second_result = asyncio.create_task(live_service.push_frame(tool_result("call2")))
    try:
        await asyncio.wait_for(sending.wait(), timeout=2)
        await live_service.push_frame(tool_result("call1", is_final=False))
        await live_service.push_frame(tool_result("call2"))
        await live_service.push_frame(tool_result("call1"))
        if not completed_first:
            await emit_response_event(live_service, "r1", "response.completed")
        sent_before_release = connection.sent.copy()
    finally:
        release.set()
        await second_result
    await live_service.push_frame(tool_result("call2"))
    await emit_response_event(live_service, "r1", "response.completed")
    assert [event["type"] for event in sent_before_release] == ["response.item.create"]
    assert sent_before_release[0]["item"]["call_id"] == "call1"
    assert [event["type"] for event in connection.sent] == [
        "response.item.create",
        "response.item.create",
        "response.create",
    ]
    assert [event["item"]["call_id"] for event in connection.sent[:2]] == ["call1", "call2"]


async def test_silent_audio_does_not_count_as_speech(live_service, monkeypatch, live_timers):
    output = AsyncMock()
    monkeypatch.setattr(live_service, "push_frame", output)
    monkeypatch.setattr("interax_voice.live.RESPONSE_IDLE_SECONDS", 0.05)
    silent = base64.b64encode(b"\x00\x00" * 480).decode("ascii")
    speech = base64.b64encode(b"\x00\x10" * 480).decode("ascii")

    def speaking_changes() -> list[type]:
        return [
            type(call.args[0])
            for call in output.await_args_list
            if isinstance(call.args[0], (BotStartedSpeakingFrame, BotStoppedSpeakingFrame))
        ]

    await live_service.process_output_audio_delta(silent)
    assert speaking_changes() == []
    await live_service.process_output_audio_delta(speech)
    for _ in range(10):
        await asyncio.sleep(0.02)
        await live_service.process_output_audio_delta(silent)
    assert speaking_changes() == [BotStartedSpeakingFrame, BotStoppedSpeakingFrame]
    audio = [c for c in output.await_args_list if isinstance(c.args[0], OutputAudioRawFrame)]
    assert len(audio) == 12


async def test_failed_live_response_retry_is_reported(
    live_service, monkeypatch, live_timers
) -> None:
    connection = AsyncMock()
    connection.send.side_effect = OSError("Live connection closed")
    frames = AsyncMock()
    errors = AsyncMock()
    live_service._connection = connection
    monkeypatch.setattr(live_service, "push_frame", frames)
    monkeypatch.setattr(live_service, "push_error", errors)
    monkeypatch.setattr("interax_voice.live.FIRST_OUTPUT_TIMEOUT_SECONDS", 0)

    await live_service.expect_pending_response()
    await live_service._pending_response.timer

    errors.assert_awaited_once()
    assert errors.await_args is not None
    assert errors.await_args.args == ("OpenAI Live response retry failed",)
    assert isinstance(errors.await_args.kwargs["exception"], OSError)
    assert [
        frame.args[0].pending
        for frame in frames.call_args_list
        if isinstance(frame.args[0], LLMResponsePendingFrame)
    ] == [True, False]


@pytest.mark.parametrize("timeout", [True, False])
@pytest.mark.parametrize("completed_first", [True, False])
async def test_cancelled_tool_settles_response(
    live_service, monkeypatch, live_timers, timeout, completed_first
):
    connection = AsyncMock()
    live_service._connection = connection
    monkeypatch.setattr(LLMService, "push_frame", AsyncMock())
    monkeypatch.setattr(live_service, "run_function_calls", AsyncMock())
    await emit_response_event(live_service, "r1", "response.created")
    await emit_tool_call(live_service, "r1", "call1")
    if completed_first:
        await emit_response_event(live_service, "r1", "response.completed")
    await live_service.push_frame(
        FunctionCallCancelFrame(function_name="send_message", tool_call_id="call1", run_llm=timeout)
    )
    if not completed_first:
        await emit_response_event(live_service, "r1", "response.completed")
    events = [call.args[0] for call in connection.send.call_args_list]
    assert json.loads(events[0]["item"]["output"])["status"] == "cancelled"
    assert sum(event["type"] == "response.create" for event in events) == 1
    assert (live_service._pending_response is not None) == timeout
    assert not live_service._pending_calls
    assert not live_service._responses


@pytest.mark.parametrize("terminal", ["response.failed", "response.incomplete"])
async def test_failed_response_can_retire_while_tool_output_is_sending(
    live_service, monkeypatch, terminal
):
    connection = AsyncMock()
    live_service._connection = connection
    monkeypatch.setattr(live_service, "run_function_calls", AsyncMock())
    await emit_response_event(live_service, "r1", "response.created")
    await emit_tool_call(live_service, "r1", "call1")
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
    await emit_response_event(live_service, "r1", terminal)
    release.set()
    await delivery
    assert not live_service._pending_calls
    assert not live_service._responses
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
    timer = live_service._pending_response.timer
    timer.cancel()
    await asyncio.gather(timer, return_exceptions=True)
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
    live_service, live_wire
):
    connection, output = live_wire
    await emit_vad_turn(live_service)
    await emit_response_event(live_service, "r1", "response.created")
    await emit_tool_call(live_service, "r1", "call1")
    await emit_response_event(live_service, "r1", "response.completed")
    original_timer = live_service._pending_response.timer
    await live_service.push_frame(tool_result("call1"))
    assert original_timer.cancelled()
    assert live_service._pending_response.timer is not None
    assert live_service._pending_response.timer is not original_timer
    assert [event["type"] for event in connection.sent] == [
        "response.item.create",
        "response.create",
    ]
    assert pending_updates(output) == [True]
    await live_service.process_output_transcript_delta("工具已返回。")
    assert pending_updates(output) == [True, False]


async def test_live_delegation_created_event_is_logged(live_service, monkeypatch) -> None:
    from types import SimpleNamespace

    from interax_voice import live as live_module

    info = Mock()
    monkeypatch.setattr(live_module, "logger", SimpleNamespace(info=info))
    event = ResponseEvent.model_construct(
        type="response.event",
        event_id="delegation-created",
        delegation_id="delegation-42",
        event={"type": "session.delegation.created"},
    )

    await live_service.process_response_event(event)

    info.assert_called_once_with("OpenAI Live delegation created: {}", "delegation-42")


async def test_first_output_timeout_retries_when_live_has_no_active_response(
    live_service, monkeypatch
) -> None:
    from interax_voice import live as live_module

    monkeypatch.setattr(live_module, "FIRST_OUTPUT_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(live_service, "create_task", asyncio.create_task)
    connection = FakeLiveConnection()
    live_service._connection = connection

    await live_service.expect_pending_response()
    await asyncio.wait_for(live_service._pending_response.timer, timeout=2)

    assert [event["type"] for event in connection.sent] == ["response.create"]
    assert live_service._pending_response is None


async def test_first_output_timeout_does_not_retry_an_active_live_response(
    live_service, monkeypatch
) -> None:
    from interax_voice import live as live_module

    monkeypatch.setattr(live_module, "FIRST_OUTPUT_TIMEOUT_SECONDS", 0)
    monkeypatch.setattr(live_service, "create_task", asyncio.create_task)
    connection = FakeLiveConnection()
    live_service._connection = connection
    await emit_response_event(live_service, "response-active", "response.created")

    await live_service.expect_pending_response()
    await asyncio.wait_for(live_service._pending_response.timer, timeout=2)

    assert connection.sent == []
    assert live_service._pending_response is None


@pytest.mark.parametrize("terminal", ["eof", "closed"])
async def test_live_disconnect_reports_permanent_failure_and_releases_startup(
    live_service, monkeypatch, terminal
) -> None:
    connection = FakeLiveConnection()
    live_service._connection = connection
    error = AsyncMock()
    monkeypatch.setattr(live_service, "push_error", error)
    if terminal == "closed":
        await connection.events.put(SessionClosedEvent.model_construct(type="session.closed"))
    else:
        await connection.events.put(None)

    await live_service.receive_events()

    assert live_service._session_started.is_set()
    assert live_service._startup_error == "OpenAI Live connection closed unexpectedly"
    error.assert_awaited_once_with(
        "OpenAI Live connection closed unexpectedly", force_treat_as_permanent=True
    )


@pytest.mark.parametrize(
    ("message", "code", "expected"),
    [
        ("Incorrect API key", "invalid_api_key", "Incorrect API key"),
        (" ", "invalid_api_key", "OpenAI Live error: invalid_api_key"),
        ("", "", "OpenAI Live session failed"),
    ],
)
async def test_live_provider_error_always_has_a_readable_message(
    live_service, monkeypatch, message, code, expected
) -> None:
    connection = FakeLiveConnection()
    live_service._connection = connection
    error = AsyncMock()
    monkeypatch.setattr(live_service, "push_error", error)
    await connection.events.put(
        ErrorEvent.model_validate(
            {
                "type": "error",
                "event_id": "error-1",
                "error": {"type": "invalid_request_error", "code": code, "message": message},
            }
        )
    )

    await live_service.receive_events()

    assert live_service._session_started.is_set()
    assert live_service._startup_error == expected
    error.assert_awaited_once_with(expected, force_treat_as_permanent=True)


@pytest.mark.parametrize("next_turn", [False, True])
async def test_failed_tool_output_releases_only_its_own_turn(
    live_service, live_wire, monkeypatch, next_turn: bool
) -> None:
    connection, output = live_wire
    monkeypatch.setattr("interax_voice.live.FIRST_OUTPUT_TIMEOUT_SECONDS", 0)
    await emit_vad_turn(live_service)
    await emit_response_event(live_service, "old", "response.created")
    await emit_tool_call(live_service, "old", "first")
    await emit_tool_call(live_service, "old", "sibling")
    await emit_response_event(live_service, "old", "response.completed")
    await asyncio.wait_for(live_service._pending_response.timer, timeout=2)
    retry = None
    if next_turn:
        await emit_vad_turn(live_service)
        retry = live_service._pending_response.timer

    send = connection.send

    async def fail_output(event: dict[str, Any]) -> None:
        if event["type"] == "response.item.create":
            raise OSError("output not delivered")
        await send(event)

    monkeypatch.setattr(connection, "send", fail_output)
    with pytest.raises(OSError, match="output not delivered"):
        await live_service.push_frame(tool_result("first"))
    monkeypatch.setattr(connection, "send", send)
    await live_service.push_frame(tool_result("sibling"))
    await live_service.push_frame(tool_result("first"))
    if next_turn:
        assert retry is not None
        await asyncio.wait_for(retry, timeout=2)
        assert pending_updates(output) == [True, False, True, False]
        assert connection.sent == [{"type": "response.create"}]
    else:
        assert pending_updates(output) == [True, False]
        assert connection.sent == []
