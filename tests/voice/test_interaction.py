"""A2A snapshot, notification, model scheduling and transport regression tests."""

import asyncio
import copy
import json
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("pipecat")
pytest.importorskip("a2a")

import httpx
from a2a.types import a2a_pb2 as pb
from google.protobuf.json_format import ParseDict
from pipecat.frames.frames import (
    EndFrame,
    FunctionCallFromLLM,
    FunctionCallResultFrame,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import AssistantTurnStoppedMessage
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import FunctionCallParams

from a2a_adapters import MESSAGE_IDEMPOTENCY_EXTENSION
from interax_voice.backend.client import A2AConnection, merge_event
from interax_voice.backend.interface import BackendInterface
from interax_voice.backend.processor import SEND_TOOL, BackendTaskProcessor
from interax_voice.backend.renderable_html import HTML_EXTENSION, RenderableHtml
from interax_voice.backend.state import TaskView as ModelTaskView
from interax_voice.backend.timeline import (
    PROFILE,
    TIMELINE,
    NotificationTimeline,
    TimelineRecords,
)
from interax_voice.backend.ui import RtviBackendBridge
from interax_voice.config import A2AConfig
from interax_voice.jobs import JobStore
from interax_voice.trace import SessionTrace


class TaskView(ModelTaskView):
    """Exercise the timeline decoder and model projection together in snapshot tests."""

    def __init__(self):
        super().__init__()
        self.timeline = TimelineRecords()

    def update(self, task, records=None, timeline_id=None):
        self.timeline.update(task)
        return super().update(
            task, list(self.timeline.notifications.values()), self.timeline.timeline_id
        )


@pytest.fixture(autouse=True)
def isolated_frame_state(monkeypatch):
    # These tests exercise model consumer state without starting Pipecat worker tasks. Complete
    # frame transport and lifecycle are covered by test_pipeline.py.
    monkeypatch.setattr(FrameProcessor, "process_frame", AsyncMock())


def snapshot(state="working", notices=(), *, task_id="t1", answer="ready"):
    artifacts = [{"artifactId": "answer", "parts": [{"text": answer, "mediaType": "text/plain"}]}]
    if notices:
        artifacts.append(
            {
                "artifactId": "arbitrary-timeline-name",
                "extensions": [TIMELINE],
                "parts": [
                    {
                        "mediaType": "application/x-ndjson",
                        "text": "".join(json.dumps(n) + "\n" for n in notices),
                    }
                ],
            }
        )
    return {
        "id": task_id,
        "contextId": "ctx",
        "status": {"state": "TASK_STATE_" + state.upper()},
        "artifacts": artifacts,
    }


def notice(seq, level="respond", text="First content is available"):
    return {
        "seq": seq,
        "level": level,
        "text": text,
        "createdAt": "2026-11-06T00:00:00Z",
        "artifacts": [{"artifactId": "answer"}],
    }


def test_snapshot_dedup_keeps_each_respond_and_merges_terminal_after_artifacts():
    view = TaskView()
    task = snapshot(notices=[notice(1), notice(2, "info")])
    assert len(view.update(task)) == 2
    assert view.update(copy.deepcopy(task)) == []
    assert len(view.pending) == 1
    view.update(snapshot("completed", [notice(1), notice(2, "info"), notice(3)], answer="Final"))
    assert len(view.pending) == 3
    assert view.reference["artifacts"]["answer"] == ["Final"]
    assert "arbitrary-timeline-name" not in view.reference["artifacts"]
    assert [o.reason for o in view.pending.values()] == ["respond", "respond", "completed"]


def test_reentering_input_required_is_a_new_obligation_but_timestamp_changes_are_not():
    view = TaskView()
    task = snapshot("input_required")
    view.update(task)
    task = copy.deepcopy(task)
    task["status"]["timestamp"] = "2026-11-06T00:00:00Z"
    view.update(task)
    assert len(view.pending) == 1
    view.update(snapshot("working"))
    view.update(snapshot("input_required"))
    assert len(view.pending) == 2


@pytest.mark.parametrize(
    "state", ["completed", "failed", "canceled", "rejected", "input_required", "auth_required"]
)
def test_critical_states_create_processing_obligations(state):
    view = TaskView()
    view.update(snapshot(state))
    assert [o.reason for o in view.pending.values()] == [state]


@pytest.mark.parametrize("state", ["submitted", "working", "unspecified", "future"])
def test_other_states_and_unknown_notice_levels_do_not_wake_model(state):
    view = TaskView()
    view.update(snapshot(state, [notice(1, "future")]))
    assert not view.pending


@pytest.mark.parametrize("records", [[notice(2)], [notice(1), notice(3)], [notice(1), notice(1)]])
def test_gapped_or_repeated_timeline_is_rejected_without_mutation(records):
    view = TaskView()
    with pytest.raises(ValueError):
        view.update(snapshot(notices=records))
    assert not view.task and not view.pending


def test_timeline_immutability_and_references():
    view = TaskView()
    view.update(snapshot(notices=[notice(1)]))
    with pytest.raises(ValueError, match="changed"):
        view.update(snapshot(notices=[notice(1, text="changed")]))
    broken = notice(2)
    broken["artifacts"] = [{"artifactId": "missing"}]
    with pytest.raises(ValueError, match="unavailable"):
        view.update(snapshot(notices=[notice(1), broken]))
    assert len(view.notifications) == 1


def test_ordered_equal_appends_are_not_deduplicated():
    initial = snapshot()
    update = pb.StreamResponse(
        artifact_update=pb.TaskArtifactUpdateEvent(
            task_id="t1",
            context_id="ctx",
            append=True,
            artifact=pb.Artifact(artifact_id="answer", parts=[pb.Part(text="same")]),
        )
    )
    result = merge_event(merge_event(initial, update), update)
    assert len(result["artifacts"][0]["parts"]) == 3
    assert len(initial["artifacts"][0]["parts"]) == 1
    update.artifact_update.artifact.artifact_id = "missing"
    with pytest.raises(ValueError, match="baseline"):
        merge_event(initial, update)


class Aggregator(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.context = LLMContext()
        self.frames = []

    async def queue_frame(self, frame, direction=FrameDirection.DOWNSTREAM, callback=None):
        assert isinstance(frame, LLMMessagesAppendFrame)
        self.frames.append(frame)
        self.context.add_messages(frame.messages)


async def make_processor(**kwargs):
    aggregator = Aggregator()
    backend = BackendInterface(config=A2AConfig(), extensions=(PROFILE, TIMELINE, HTML_EXTENSION))
    timeline = NotificationTimeline(backend)
    html = RenderableHtml(backend)
    await timeline.start()
    await html.start()
    processor = BackendTaskProcessor(
        backend=backend,
        timeline=timeline,
        html=html,
        user_aggregator=aggregator,
        context=aggregator.context,
        **kwargs,
    )
    processor.push_frame = AsyncMock()
    await processor.start()

    @processor.event_handler("on_closed")
    async def close_dependencies(processor):
        await html.close()
        await timeline.close()
        await backend.close()

    return processor, aggregator


async def test_local_reminder_shares_task_turn_and_survives_interruption():
    jobs = JobStore()
    job = await jobs.create(title="太阳系", goal="两页", remind_in_seconds=0)
    processor, aggregator = await make_processor(
        local_work=jobs.local_work,
        acknowledge_local=jobs.acknowledge,
    )
    try:
        await update_task(processor, "a", snapshot(notices=[notice(1)]))
        processor._user_speaking = True
        await processor.schedule()
        assert not any(frame.run_llm for frame in aggregator.frames)
        processor._user_speaking = False
        await processor.schedule()
        assert sum(bool(frame.run_llm) for frame in aggregator.frames) == 1
        scheduled = aggregator.frames[-1].messages[0]["content"]
        assert "job_reminder" in scheduled and "respond" in scheduled
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        assert jobs.local_work().notices
        processor._response_deadline = 0
        await processor.schedule()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.on_assistant_turn_stopped(
            aggregator, AssistantTurnStoppedMessage(content="", interrupted=False, timestamp="now")
        )
        assert not jobs.local_work().notices
        assert not processor.views[("a", "t1")].pending
        assert jobs.get(job.id).status == "pending"
    finally:
        await processor.cleanup()


async def test_old_model_turn_cannot_consume_rescheduled_reminder():
    jobs = JobStore()
    job = await jobs.create(title="太阳系", goal="两页", remind_in_seconds=0)
    processor, aggregator = await make_processor(
        local_work=jobs.local_work,
        acknowledge_local=jobs.acknowledge,
    )
    try:
        await processor.schedule()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await jobs.update(job.id, remind_in_seconds=0)
        latest = jobs.local_work().notices
        await processor.on_assistant_turn_stopped(
            aggregator,
            AssistantTurnStoppedMessage(content="稍后再问", interrupted=False, timestamp="now"),
        )
        assert jobs.local_work().notices == latest
    finally:
        await processor.cleanup()


async def test_slow_reminder_acknowledgment_does_not_schedule_duplicate_turn():
    jobs = JobStore()
    await jobs.create(title="太阳系", goal="两页", remind_in_seconds=0)
    saving, release = asyncio.Event(), asyncio.Event()

    async def acknowledge(identities):
        saving.set()
        await release.wait()
        await jobs.acknowledge(identities)

    processor, aggregator = await make_processor(
        local_work=jobs.local_work,
        acknowledge_local=acknowledge,
    )
    try:
        await processor.schedule()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        completed = asyncio.create_task(
            processor.on_assistant_turn_stopped(
                aggregator,
                AssistantTurnStoppedMessage(content="", interrupted=False, timestamp="now"),
            )
        )
        await saving.wait()
        processor._last_activity = 0
        await processor.schedule()
        assert sum(bool(frame.run_llm) for frame in aggregator.frames) == 1
        release.set()
        await completed
        await processor.schedule()
        assert sum(bool(frame.run_llm) for frame in aggregator.frames) == 1
    finally:
        release.set()
        await processor.cleanup()


async def test_backend_tools_do_not_accept_job_parameters():
    from interax_voice.backend.processor import SEND_TOOL

    processor, _ = await make_processor()
    connection = AsyncMock()
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    callback = AsyncMock()
    try:
        assert "job_id" not in SEND_TOOL.properties
        await processor.handle_tool(
            params(
                "send_message",
                {"agent": "a", "message": "两页", "job_id": "local"},
                callback,
            )
        )
        connection.command.assert_not_awaited()
        assert callback.call_args.args[0]["status"] == "error"
    finally:
        await processor.cleanup()


async def test_job_save_failure_does_not_block_backend_submission():
    jobs = JobStore(save=AsyncMock(side_effect=OSError("disk unavailable")))
    with pytest.raises(OSError):
        await jobs.create(title="讲解", goal="两页")
    processor, _ = await make_processor(local_work=jobs.local_work)
    connection = AsyncMock()
    connection.command.return_value = {"kind": "task", "task": snapshot()}
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    callback = AsyncMock()
    try:
        await processor.handle_tool(
            params("send_message", {"agent": "a", "message": "两页"}, callback)
        )
        assert callback.call_args.args[0]["status"] == "accepted"
        assert "job_id" not in callback.call_args.args[0]
        connection.command.assert_awaited_once()
    finally:
        await processor.cleanup()


async def update_task(processor, agent, task):
    await processor.backend._update_task(agent, task)
    await processor.flush()


async def test_info_is_silent_respond_and_terminal_share_a_turn_without_losing_identity():
    processor, aggregator = await make_processor()
    await update_task(processor, "agent", snapshot(notices=[notice(1, "info")]))
    await processor.schedule()
    assert not any(f.run_llm for f in aggregator.frames)
    await update_task(processor, "agent", snapshot("completed", [notice(1, "info"), notice(2)]))
    await processor.schedule()
    assert sum(bool(f.run_llm) for f in aggregator.frames) == 1
    assert len(processor.views[("agent", "t1")].pending) == 2
    await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await processor.on_assistant_turn_stopped(
        aggregator, AssistantTurnStoppedMessage(content="", interrupted=False, timestamp="now")
    )
    assert not processor.views[("agent", "t1")].pending
    assert not any(
        isinstance(m, dict) and m.get("role") == "developer" for m in aggregator.context.messages
    )
    await processor.cleanup()


async def test_interrupted_processing_keeps_obligations_and_ignores_the_interrupted_turn():
    processor, aggregator = await make_processor()
    await update_task(processor, "agent", snapshot(notices=[notice(1)]))
    await processor.schedule()
    await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await processor.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
    await processor.on_assistant_turn_stopped(
        aggregator,
        AssistantTurnStoppedMessage(content="partial", interrupted=True, timestamp="now"),
    )
    assert len(processor.views[("agent", "t1")].pending) == 1
    processor._last_activity = processor._last_announcement = processor._response_deadline = 0
    await processor.schedule()
    assert sum(bool(f.run_llm) for f in aggregator.frames) == 2
    await processor.cleanup()


async def test_new_notice_during_inference_is_not_acknowledged_by_earlier_turn():
    processor, aggregator = await make_processor()
    await update_task(processor, "agent", snapshot(notices=[notice(1)]))
    await processor.schedule()
    await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await update_task(processor, "agent", snapshot(notices=[notice(1), notice(2)]))
    await processor.on_assistant_turn_stopped(
        aggregator, AssistantTurnStoppedMessage(content="ready", interrupted=False, timestamp="now")
    )
    assert [o.identity for o in processor.views[("agent", "t1")].pending.values()] == [
        "notice:arbitrary-timeline-name:2"
    ]
    await processor.cleanup()


@pytest.mark.parametrize("spoken", ["课件已经完成了，一共八页。", ""])
async def test_interrupted_completion_is_not_replayed_after_audible_announcement(spoken):
    processor, aggregator = await make_processor()
    try:
        await update_task(processor, "agent", snapshot("completed"))
        await processor.schedule()
        await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
        await processor.process_frame(InterruptionFrame(), FrameDirection.DOWNSTREAM)
        await processor.on_assistant_turn_stopped(
            aggregator,
            AssistantTurnStoppedMessage(content=spoken, interrupted=True, timestamp="now"),
        )
        assert bool(processor.views[("agent", "t1")].pending) == (not spoken)
        processor._last_activity = processor._last_announcement = processor._response_deadline = 0
        await processor.schedule()
        assert sum(bool(f.run_llm) for f in aggregator.frames) == (1 if spoken else 2)
    finally:
        await processor.cleanup()


async def test_task_identity_includes_agent_and_allows_concurrent_tasks_in_one_context():
    processor, _ = await make_processor()
    await update_task(processor, "a", snapshot())
    await update_task(processor, "b", snapshot())
    await update_task(processor, "a", snapshot(task_id="t2"))
    assert len(processor.views) == 3
    await processor.cleanup()


def params(name, args, callback, call_id="c1"):
    return FunctionCallParams(
        function_name=name,
        tool_call_id=call_id,
        arguments=args,
        llm=cast(Any, None),
        pipeline_worker=cast(Any, None),
        context=LLMContext(),
        result_callback=callback,
    )


@pytest.mark.parametrize("mixed,fail_first", [(False, False), (True, False), (False, True)])
async def test_send_tool_groups_only_suppress_successful_task_only_continuations(mixed, fail_first):
    processor, _ = await make_processor()
    connection = AsyncMock()
    connection.command.return_value = {"kind": "task", "task": snapshot()}
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    names = ["send_message", "web_search" if mixed else "send_message"]
    await processor.on_llm_frame(
        processor,
        FunctionCallsStartedFrame(
            function_calls=[
                FunctionCallFromLLM(
                    function_name=n, tool_call_id=f"c{i}", arguments={}, context=None
                )
                for i, n in enumerate(names)
            ]
        ),
    )
    callback = AsyncMock()
    await processor.handle_tool(
        params(
            "send_message", {"agent": "a", "message": "" if fail_first else "work"}, callback, "c0"
        )
    )
    if not mixed:
        await processor.handle_tool(
            params("send_message", {"agent": "a", "message": "work2"}, callback, "c1")
        )
    results = callback.call_args_list
    frame = None
    for index, call in enumerate(results):
        frame = FunctionCallResultFrame(
            function_name="send_message",
            tool_call_id=f"c{index}",
            arguments={},
            result=call.args[0],
            properties=call.kwargs["properties"],
        )
        await processor.process_frame(frame, FrameDirection.DOWNSTREAM)
    assert frame is not None
    assert frame.properties is not None
    assert (frame.properties.run_llm is None) == (mixed or fail_first)
    await processor.cleanup()


async def test_direct_message_runs_model_without_creating_task():
    processor, _ = await make_processor()
    connection = AsyncMock()
    connection.command.return_value = {
        "kind": "message",
        "message": {"parts": [{"text": "answer"}]},
    }
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    processor._call_event_handler = AsyncMock(wraps=processor._call_event_handler)
    callback = AsyncMock()
    await processor.handle_tool(
        params("send_message", {"agent": "a", "message": "question"}, callback)
    )
    assert callback.call_args.args[0]["status"] == "result"
    assert callback.call_args.kwargs["properties"].run_llm is None
    processor._call_event_handler.assert_awaited_once()
    assert processor._call_event_handler.call_args.args[0] == "on_a2a_message"
    assert processor._call_event_handler.call_args.args[2]["message"]["parts"] == [
        {"text": "answer"}
    ]
    assert not processor.views
    await processor.cleanup()


async def test_send_tool_passes_selected_skill_to_the_backend():
    processor, _ = await make_processor()
    connection = AsyncMock()
    connection.command.return_value = {"kind": "task", "task": snapshot()}
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    callback = AsyncMock()
    await processor.handle_tool(
        params(
            "send_message",
            {"agent": "a", "message": "make slides", "skill": "live-slides"},
            callback,
        )
    )
    assert callback.call_args.args[0]["status"] == "accepted"
    assert connection.command.call_args.kwargs["skill"] == "live-slides"
    assert "skill" in SEND_TOOL.properties and "skill" not in SEND_TOOL.required
    await processor.cleanup()


@pytest.mark.parametrize("state", ["failed", "rejected", "canceled", "completed", "working"])
async def test_submission_tool_bridge_and_trace_preserve_task_state(state: str) -> None:
    trace = SessionTrace()
    trace.subscribe(True)
    processor, _ = await make_processor(trace=trace)
    connection = AsyncMock()
    connection.command.return_value = {"kind": "task", "task": snapshot(state)}
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    events = AsyncMock()
    bridge = RtviBackendBridge(processor.backend, emit=events)
    await bridge.start()
    callback = AsyncMock()
    try:
        await processor.handle_tool(
            params("send_message", {"agent": "a", "message": "Make slides"}, callback)
        )
        await bridge.flush()
        result = callback.call_args.args[0]
        failed = state in {"failed", "rejected"}
        assert result["status"] == ("error" if failed else "accepted")
        assert (result["agent"], result["task_id"], result["context_id"]) == ("a", "t1", "ctx")
        assert result["task_state"] == state
        if failed:
            assert "request_id" not in result
            assert processor.backend.task_state("a", "t1") == state
        (receipt,) = [
            c.args[0] for c in events.call_args_list if c.args[0]["type"] == "a2a_submission"
        ]
        assert receipt == {"type": "a2a_submission", "toolCallId": "c1", "result": result}
        (submit,) = [e for e in trace.drain() if e.track == "delegation" and e.kind == "submit"]
        assert submit.attrs["outcome"] == ("failed" if failed else "accepted")
    finally:
        await bridge.close()
        await processor.cleanup()


@pytest.mark.parametrize("context_id", ["", "ctx"])
@pytest.mark.parametrize(
    "outcome", ["recovered", "unconfirmed", "disconnected", "internal_error", "unsupported"]
)
async def test_timed_out_send_recovers_through_the_regular_delegation_callbacks(
    outcome: str,
    context_id: str,
) -> None:
    on_task_result = AsyncMock()
    trace = SessionTrace()
    trace.subscribe(True)
    processor, _ = await make_processor(on_task_result=on_task_result, trace=trace)
    events = AsyncMock()
    bridge = RtviBackendBridge(processor.backend, emit=events)
    await bridge.start()
    backend = processor.backend
    messages = []

    async def send(request: httpx.Request) -> httpx.Response:
        rpc = json.loads(request.content)
        messages.append(rpc["params"]["message"])
        if len(messages) == 1 or outcome == "unconfirmed":
            raise httpx.ReadTimeout("Lost response", request=request)
        if outcome == "disconnected":
            raise httpx.ConnectError("Recovery disconnected", request=request)
        if outcome == "internal_error":
            return httpx.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": rpc["id"],
                    "error": {"code": -32603, "message": "Internal error"},
                },
            )
        return httpx.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": rpc["id"],
                "result": {"task": snapshot("completed")},
            },
        )

    card = pb.AgentCard(
        name="Agent",
        supported_interfaces=[
            pb.AgentInterface(
                url="http://test/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
            )
        ],
    )
    if outcome != "unsupported":
        card.capabilities.extensions.add(uri=MESSAGE_IDEMPOTENCY_EXTENSION)
    http = httpx.AsyncClient(transport=httpx.MockTransport(send))
    backend._registry.connections["a"] = A2AConnection(
        "a", http, card, A2AConfig(), backend._update_task, backend._connection_event
    )
    processor._call_event_handler = AsyncMock(wraps=processor._call_event_handler)
    callback = AsyncMock()
    args = {"agent": "a", "message": "Add a diagram"}
    if context_id:
        args["context_id"] = context_id
    try:
        await processor.handle_tool(params("send_message", args, callback))
        result = callback.call_args.args[0]
        assert messages[0]["messageId"]
        on_task_result.assert_awaited_once_with("send_message", "c1", result)
        if outcome == "recovered":
            assert messages == [messages[0], messages[0]]
            assert result["status"] == "accepted"
            assert result["task_id"] == "t1"
            assert backend.snapshot("a", "t1") == snapshot("completed")
            assert ("a", "t1") in processor.views
            processor._call_event_handler.assert_awaited_once_with("on_a2a_message", args, result)
        else:
            assert messages == [messages[0]] * (1 if outcome == "unsupported" else 2)
            assert result["status"] == "error"
            assert result["request_id"] == messages[0]["messageId"]
            assert not processor.views
            processor._call_event_handler.assert_not_called()
        await bridge.flush()
        (receipt,) = [
            c.args[0] for c in events.call_args_list if c.args[0]["type"] == "a2a_submission"
        ]
        assert receipt["result"] == result
        (submit,) = [e for e in trace.drain() if e.track == "delegation" and e.kind == "submit"]
        assert submit.attrs["outcome"] == ("accepted" if outcome == "recovered" else "unconfirmed")
    finally:
        await bridge.close()
        await processor.cleanup()
        await backend.close()


async def test_interruption_cancels_waiter_but_not_submission():
    processor, _ = await make_processor()
    started, release = asyncio.Event(), asyncio.Event()

    async def submit(*args, **kwargs):
        started.set()
        await release.wait()
        await update_task(processor, "a", snapshot())
        return {"kind": "task", "task": snapshot()}

    connection = AsyncMock()
    connection.command.side_effect = submit
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    callback = AsyncMock()
    task = asyncio.create_task(
        processor.handle_tool(params("send_message", {"agent": "a", "message": "work"}, callback))
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    release.set()
    await processor.cleanup()
    assert ("a", "t1") in processor.views
    callback.assert_not_called()


async def test_client_stream_merges_updates_and_does_not_cancel_remote_work_on_close():
    updates, events = AsyncMock(), AsyncMock()
    http = httpx.AsyncClient()
    card = pb.AgentCard(
        name="Agent",
        supported_interfaces=[
            pb.AgentInterface(
                url="http://example/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
            )
        ],
        capabilities=pb.AgentCapabilities(streaming=True),
    )
    connection = A2AConnection("a", http, card, A2AConfig(poll_interval_s=0.01), updates, events)
    sdk = AsyncMock()

    async def stream(request):
        yield pb.StreamResponse(task=ParseDict(snapshot(), pb.Task()))
        yield pb.StreamResponse(
            status_update=pb.TaskStatusUpdateEvent(
                task_id="t1", context_id="ctx", status=pb.TaskStatus(state=pb.TASK_STATE_COMPLETED)
            )
        )

    sdk.subscribe = stream
    connection.client = sdk
    await connection._watch("t1")
    assert updates.call_args.args[1]["status"]["state"] == "TASK_STATE_COMPLETED"
    await connection.close()
    sdk.cancel_task.assert_not_called()


@pytest.mark.parametrize("contexts", [None, []])
async def test_real_adapter_send_sse_steer_continue_and_cancel(tmp_path, monkeypatch, contexts):
    """Use actual SDK HTTP/SSE, Adapter storage and a controlled backend over loopback TCP."""
    import socket

    import uvicorn

    from a2a_adapters.server import create_app
    from interax_voice.backend.renderable_html import HTML_EXTENSION
    from interax_voice.config import AgentConfig
    from interax_work.applications import AgentApplication
    from interax_work.harness import SessionService
    from tests.test_a2a_adapter import MemoryBackend, patch_memory_snapshots, serve

    # A server fixture must not reconfigure process-wide loggers used by later tests.
    monkeypatch.setattr(uvicorn.Config, "configure_logging", lambda self: None)
    patch_memory_snapshots(monkeypatch)
    backend = MemoryBackend()
    backend.applications.register(
        AgentApplication(name="slides-alias", skill="live-slides", description="定制品牌课件")
    )
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    app = create_app(
        cast(SessionService, backend),
        database=tmp_path / "tasks.sqlite3",
        public_url=url,
        token="test-token",
        poll_interval=0.01,
    )
    monkeypatch.setenv("A2A_TEST_TOKEN", "test-token")
    views = {}

    async def update(event):
        task = event.update.task
        views.setdefault((event.update.agent, task["id"]), ModelTaskView()).update(
            task, event.records, event.timeline_id
        )

    interface = BackendInterface(
        config=A2AConfig(
            agents={"slides": AgentConfig(url=url, token_env="A2A_TEST_TOKEN")},
            poll_interval_s=0.02,
        ),
        extensions={PROFILE, TIMELINE, HTML_EXTENSION},
        contexts=contexts,
    )
    timeline = NotificationTimeline(interface)
    await timeline.start()
    subscription = timeline.subscribe(update)
    async with serve(app, listener):
        try:
            descriptions = await interface.describe()
            assert descriptions[0]["agent"] == "slides"
            skills = {skill["id"]: skill for skill in descriptions[0]["skills"]}
            assert set(skills) == {*backend.applications.names(), "quick-answer"}
            slides = skills["slides-alias"]
            assert "定制品牌课件" in slides["description"]
            assert "HTML" in slides["description"]
            assert slides["examples"]
            assert slides["input_modes"] == ["text/plain", "application/json"]
            assert "application/json" in slides["output_modes"]
            quick = skills["quick-answer"]
            assert quick["output_modes"] == ["text/plain"]
            assert quick["input_modes"] == ["text/plain", "application/json"]
            assert quick["description"] and quick["examples"]
            assert quick["examples"] != slides["examples"]
            assert (
                HTML_EXTENSION
                in interface._registry.connections["slides"].http.headers["A2A-Extensions"]
            )
            connection = await interface._registry.connection("slides")
            assert TIMELINE in connection.http.headers["A2A-Extensions"]
            with pytest.raises(Exception, match="Unknown skill_hint"):
                await interface.send_message("slides", message="Make a page", skill="missing")
            first = await interface.send_message("slides", message="Make a page", skill="default")
            task_id, context_id = first["task"]["id"], first["task"]["contextId"]
            steered = await interface.send_message("slides", message="Use blue", task_id=task_id)
            assert steered["task"]["id"] == task_id
            await interface.unobserve("slides", task_id)
            assert task_id not in connection.workers
            await interface.observe("slides", task_id)
            assert task_id in connection.workers
            await timeline.flush()
            await subscription.flush()
            backend.finish(backend.submissions[-1][0])
            async with asyncio.timeout(5):
                while views[("slides", task_id)].task["status"]["state"] != "TASK_STATE_COMPLETED":
                    await asyncio.sleep(0.02)
            view = views[("slides", task_id)]
            assert {o.reason for o in view.pending.values()} == {"respond", "completed"}
            assert len(view.notifications) >= 2
            again = await interface.send_message(
                "slides", message="Add another page", context_id=context_id
            )
            assert again["task"]["id"] != task_id
            assert again["task"]["contextId"] == context_id
            cancelled = await interface.cancel_task("slides", task_id=again["task"]["id"])
            assert cancelled["task"]["status"]["state"] == "TASK_STATE_CANCELED"
            assert len(backend.closed) == 1
            third = await interface.send_message(
                "slides", message="One more", context_id=context_id
            )
            assert third["task"]["id"] not in {task_id, again["task"]["id"]}
            await interface.close()
            assert len(backend.closed) == 1  # Disconnect is not cancellation.
        finally:
            await subscription.close()
            await timeline.close()
            await interface.close()


async def test_real_adapter_recovers_a_late_same_context_delegation(tmp_path, monkeypatch):
    from a2a_adapters.server import create_app
    from interax_work.harness import SessionService
    from tests.test_a2a_adapter import MemoryBackend, patch_memory_snapshots, terminal

    patch_memory_snapshots(monkeypatch)
    service = MemoryBackend()
    app = create_app(
        cast(SessionService, service),
        database=tmp_path / "tasks.sqlite3",
        public_url="http://test",
        poll_interval=0.01,
    )
    release = asyncio.Event()
    accepting = asyncio.Event()
    delegate = service.delegate

    async def delayed_delegate(
        session_id: str, goal: str, *, conversation_language: str | None = None
    ) -> str:
        if goal == "Add a diagram":
            accepting.set()
            await release.wait()
        return await delegate(session_id, goal, conversation_language=conversation_language)

    monkeypatch.setattr(service, "delegate", delayed_delegate)
    asgi = httpx.ASGITransport(app=app)
    sent_ids: list[str] = []
    requests: set[asyncio.Task[httpx.Response]] = set()

    async def send(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            rpc = json.loads(request.content)
            message = rpc["params"].get("message", {})
            if message.get("parts", [{}])[0].get("text") == "Add a diagram":
                sent_ids.append(message["messageId"])
                if len(sent_ids) == 1:
                    pending = asyncio.create_task(asgi.handle_async_request(request))
                    requests.add(pending)
                    await asyncio.wait_for(accepting.wait(), timeout=2)
                    raise httpx.ReadTimeout("Response delayed", request=request)
                release.set()
        return await asgi.handle_async_request(request)

    async with app.router.lifespan_context(app):
        async with BackendInterface(config=A2AConfig()) as backend:
            http = httpx.AsyncClient(
                transport=httpx.MockTransport(send),
                base_url="http://test",
            )
            response = await http.get("/.well-known/agent-card.json")
            card = ParseDict(response.json(), pb.AgentCard())
            backend._registry.connections["a"] = A2AConnection(
                "a",
                http,
                card,
                A2AConfig(),
                backend._update_task,
                backend._connection_event,
            )
            try:
                first = await backend.send_message("a", "Original request")
                task = first["task"]
                service.finish(service.submissions[-1][0])
                await terminal(app.state.a2a_runtime, task["id"])
                updated = await backend.send_message(
                    "a", "Add a diagram", context_id=task["contextId"]
                )
                assert updated["task"]["id"] != task["id"]
                assert updated["task"]["contextId"] == task["contextId"]
                assert len(sent_ids) == 2 and sent_ids[0] == sent_ids[1]
                assert [goal for _, _, goal in service.submissions] == [
                    "Original request",
                    "Add a diagram",
                ]
                assert backend.snapshot("a", updated["task"]["id"]) is not None
            finally:
                release.set()
                await asyncio.gather(*requests)


async def test_stream_without_snapshot_falls_back_to_polling():
    updates = AsyncMock()
    http = httpx.AsyncClient()
    card = pb.AgentCard(
        name="Agent",
        supported_interfaces=[
            pb.AgentInterface(
                url="http://example/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
            )
        ],
        capabilities=pb.AgentCapabilities(streaming=True),
    )
    connection = A2AConnection(
        "a", http, card, A2AConfig(poll_interval_s=0.01), updates, AsyncMock()
    )
    sdk = AsyncMock()
    calls = []

    async def stream(request):
        calls.append(request.id)
        yield pb.StreamResponse(
            artifact_update=pb.TaskArtifactUpdateEvent(
                task_id="t1",
                context_id="ctx",
                append=True,
                artifact=pb.Artifact(artifact_id="answer", parts=[pb.Part(text="unsafe")]),
            )
        )

    sdk.subscribe = stream
    sdk.get_task.side_effect = [
        ParseDict(snapshot(), pb.Task()),
        ParseDict(snapshot("completed"), pb.Task()),
    ]
    connection.client = sdk
    await connection._watch("t1")
    assert calls == ["t1"]
    assert sdk.get_task.await_count == 2
    assert "unsafe" not in json.dumps([call.args[1] for call in updates.call_args_list])
    await connection.close()


async def test_reconnection_recovers_notifications_without_replaying_processed_ones():
    view = TaskView()
    initial = snapshot(notices=[notice(1)])
    view.update(initial)
    view.pending.clear()  # First notice already handled.

    async def update(agent, task):
        view.update(task)

    http = httpx.AsyncClient()
    card = pb.AgentCard(
        name="Agent",
        supported_interfaces=[
            pb.AgentInterface(
                url="http://example/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
            )
        ],
        capabilities=pb.AgentCapabilities(streaming=True),
    )
    connection = A2AConnection(
        "a", http, card, A2AConfig(poll_interval_s=0.01), update, AsyncMock()
    )
    sdk = AsyncMock()

    async def stream(request):
        yield pb.StreamResponse(task=ParseDict(initial, pb.Task()))
        raise httpx.ReadError("disconnected")

    sdk.subscribe = stream
    sdk.get_task.return_value = ParseDict(snapshot("completed", [notice(1), notice(2)]), pb.Task())
    connection.client = sdk
    await connection._watch("t1")
    assert {o.reason for o in view.pending.values()} == {"respond", "completed"}
    assert len(view.pending) == 2
    await connection.close()


def test_incomplete_json_is_not_exposed_to_model_reference():
    from interax_voice.backend.state import reference_parts

    assert reference_parts([{"mediaType": "application/json", "text": '{"x":'}]) == []
    assert reference_parts([{"mediaType": "application/json", "text": '{"x":1}'}]) == [{"x": 1}]


def test_native_history_is_reference_data_not_a_fabricated_a2a_tool_call():
    from interax_voice.conversations import Turn, seed_messages

    messages = seed_messages(
        [
            Turn(role="user", text="Make slides"),
            Turn(role="delegation", text="Slides", request_id="native-r1"),
        ],
        10,
    )
    messages = cast(list[dict[str, Any]], messages)
    assert len(messages) == 2
    assert all("tool_calls" not in m for m in messages)
    assert "Historical native delegation" in messages[1]["content"]


async def test_long_inference_blocks_scheduling_after_response_deadline():
    processor, aggregator = await make_processor()
    await update_task(processor, "agent", snapshot(notices=[notice(1)]))
    await processor.schedule()
    await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await update_task(processor, "agent", snapshot(notices=[notice(1), notice(2)]))
    processor._response_deadline = processor._last_announcement = 0
    before = len(aggregator.frames)
    await processor.schedule()
    assert len(aggregator.frames) == before
    assert len(processor._inflight) == 1
    await processor.cleanup()


async def test_query_continuation_only_acknowledges_returned_obligations():
    processor, aggregator = await make_processor()
    await update_task(processor, "agent", snapshot(notices=[notice(1)]))
    identity = next(iter(processor.views[("agent", "t1")].pending))
    await update_task(processor, "agent", snapshot(notices=[notice(1), notice(2)]))
    await processor.process_frame(
        FunctionCallResultFrame(
            function_name="get_task",
            tool_call_id="query",
            arguments={"agent": "agent", "task_id": "t1"},
            result={
                "status": "result",
                "agent": "agent",
                "task_id": "t1",
                "processing": [{"identity": identity}],
            },
        ),
        FrameDirection.DOWNSTREAM,
    )
    # The spoken intention preceding the query is not its result-processing turn.
    await processor.on_assistant_turn_stopped(
        aggregator,
        AssistantTurnStoppedMessage(content="Checking", interrupted=False, timestamp="now"),
    )
    assert len(processor.views[("agent", "t1")].pending) == 2
    await processor.process_frame(LLMFullResponseStartFrame(), FrameDirection.DOWNSTREAM)
    await processor.on_assistant_turn_stopped(
        aggregator, AssistantTurnStoppedMessage(content="Ready", interrupted=False, timestamp="now")
    )
    pending = processor.views[("agent", "t1")].pending
    assert identity not in pending and len(pending) == 1
    await processor.cleanup()


async def test_pipeline_shutdown_stops_scheduling_before_processor_receives_end():
    processor, aggregator = await make_processor()
    await update_task(processor, "agent", snapshot("completed"))
    await processor.on_pipeline_frame(processor, EndFrame())
    await processor.schedule()
    assert not aggregator.frames
    assert processor.views[("agent", "t1")].pending
    await processor.cleanup()


async def test_model_consumer_can_use_bare_backend_without_extensions():
    backend = BackendInterface(config=A2AConfig())
    aggregator = Aggregator()
    processor = BackendTaskProcessor(
        backend=backend, user_aggregator=aggregator, context=aggregator.context
    )
    await processor.start()
    try:
        await backend._update_task("a", snapshot("completed"))
        await processor.flush()
        await processor.schedule()
        assert any(frame.run_llm for frame in aggregator.frames)
        await processor.cleanup()
        await backend._update_task("a", snapshot("completed", task_id="t2"))
        assert backend.snapshot("a", "t2") is not None
    finally:
        await processor.cleanup()
        await backend.close()


async def test_invalid_timeline_still_creates_model_obligation_for_task_failure():
    processor, _ = await make_processor()
    try:
        await update_task(processor, "a", snapshot(notices=[notice(1)]))
        await update_task(processor, "a", snapshot("failed", [notice(1, text="changed")]))
        view = processor.views[("a", "t1")]
        assert {item.reason for item in view.pending.values()} == {"respond", "failed"}
        assert view.notifications[1]["text"] == notice(1)["text"]
    finally:
        await processor.cleanup()


async def test_two_frontends_consume_only_their_contexts_including_timeline():
    processors = []
    try:
        for context_id in ("main", "preparation"):
            aggregator = Aggregator()
            backend = BackendInterface(config=A2AConfig(), contexts=[("a", context_id)])
            timeline = NotificationTimeline(backend)
            await timeline.start()
            processor = BackendTaskProcessor(
                backend=backend,
                timeline=timeline,
                user_aggregator=aggregator,
                context=aggregator.context,
            )
            await processor.start()
            processors.append((processor, aggregator, timeline))
        for processor, aggregator, _ in processors:
            for context_id in ("main", "preparation"):
                value = {
                    **snapshot(
                        "completed",
                        [notice(1, text=context_id)],
                        task_id=context_id,
                        answer=context_id,
                    ),
                    "contextId": context_id,
                }
                await update_task(processor, "a", value)
                # Direct update callers must also respect the same scope.
                await processor.update_task("a", value)
            await processor.schedule()
            own = next(iter(processor.backend.contexts))[1]
            other = "preparation" if own == "main" else "main"
            assert set(processor.views) == {("a", own)}
            text = json.dumps(aggregator.context.messages)
            assert own in text
            assert other not in text
    finally:
        for processor, _, timeline in processors:
            await processor.cleanup()
            await timeline.close()
            await processor.backend.close()


@pytest.mark.parametrize("kind", ["task", "message"])
async def test_model_tool_cannot_import_content_from_untracked_context(kind):
    aggregator = Aggregator()
    async with BackendInterface(config=A2AConfig(), contexts=[("a", "main")]) as backend:
        processor = BackendTaskProcessor(
            backend=backend, user_aggregator=aggregator, context=aggregator.context
        )
        await processor.start()
        connection = AsyncMock()
        content = (
            {**snapshot(answer="private preparation"), "contextId": "other"}
            if kind == "task"
            else {"contextId": "other", "parts": [{"text": "private preparation"}]}
        )
        connection.command.return_value = {"kind": kind, kind: content}
        backend._registry.connection = AsyncMock(return_value=connection)
        try:
            callback = AsyncMock()
            await processor.handle_tool(
                params(
                    "get_task" if kind == "task" else "send_message",
                    {"agent": "a", "task_id": "t1"}
                    if kind == "task"
                    else {"agent": "a", "context_id": "other", "message": "continue"},
                    callback,
                )
            )
            result = callback.call_args.args[0]
            assert result["status"] == "outside_context"
            assert "private preparation" not in json.dumps(result)
            assert not processor.views
            assert not aggregator.context.messages
            assert backend.contexts == frozenset({("a", "main")})
        finally:
            await processor.cleanup()


async def test_transport_excludes_foreign_task_and_registers_new_context_before_first_update():
    async with BackendInterface(config=A2AConfig(), contexts=[]) as backend:
        http = httpx.AsyncClient()
        card = pb.AgentCard(
            name="Agent",
            supported_interfaces=[
                pb.AgentInterface(
                    url="http://example/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
                )
            ],
        )
        connection = A2AConnection(
            "a",
            http,
            card,
            A2AConfig(),
            backend._update_task,
            backend._connection_event,
            tracks_context=backend.tracks_context,
            on_context_created=backend.track_context,
        )
        sdk, sender = AsyncMock(), AsyncMock()
        connection.client, connection.sender = sdk, sender
        sdk.get_task.return_value = ParseDict(snapshot(), pb.Task())

        async def send(request):
            yield pb.StreamResponse(task=ParseDict(snapshot(), pb.Task()))

        sender.send_message = send
        try:
            result = await connection.command("get_task", task_id="t1")
            assert result["task"]["contextId"] == "ctx"
            assert not connection.snapshots and not connection.workers
            assert backend.snapshot("a", "t1") is None
            await connection.command("send_message", message="new work")
            assert backend.contexts == frozenset({("a", "ctx")})
            assert backend.snapshot("a", "t1") is not None
            assert "t1" in connection.workers
        finally:
            await connection.close()


@pytest.mark.parametrize("with_timeline", [False, True])
async def test_shared_backend_independent_consumer_contexts_and_replay(with_timeline):
    backend = BackendInterface(config=A2AConfig())
    timeline = NotificationTimeline(backend) if with_timeline else None
    if timeline:
        await timeline.start()
    processors = []
    try:
        for scope in ([("a", "main")], []):
            aggregator = Aggregator()
            processor = BackendTaskProcessor(
                backend=backend,
                timeline=timeline,
                contexts=scope,
                user_aggregator=aggregator,
                context=aggregator.context,
            )
            await processor.start()
            processors.append(processor)
        main, intent = processors
        for agent, context_id, task_id in (
            ("a", "main", "t1"),
            ("a", "prep", "t2"),
            ("b", "main", "t1"),
        ):
            await backend._update_task(
                agent,
                {
                    **snapshot("completed", [notice(1, text=context_id)], task_id=task_id),
                    "contextId": context_id,
                },
            )
        await main.flush()
        await intent.flush()
        assert set(main.views) == {("a", "t1")}
        assert not intent.views
        await intent.track_context("a", "prep")
        assert set(intent.views) == {("a", "t2")}
        if timeline:
            assert intent.views[("a", "t2")].notifications[1]["text"] == "prep"
        assert set(main.views) == {("a", "t1")}
        assert backend.snapshot("b", "t1") is not None
        await intent.track_context("a", "main")
        assert set(intent.views) == {("a", "t1"), ("a", "t2")}
    finally:
        for processor in processors:
            await processor.cleanup()
        if timeline:
            await timeline.close()
        await backend.close()


@pytest.mark.parametrize("kind", ["task", "message"])
async def test_only_submitting_processor_enrolls_new_context(kind):
    backend = BackendInterface(config=A2AConfig(), contexts=[])
    timeline = NotificationTimeline(backend)
    await timeline.start()
    processors = []
    try:
        for _ in range(2):
            aggregator = Aggregator()
            processor = BackendTaskProcessor(
                backend=backend,
                timeline=timeline,
                contexts=[],
                user_aggregator=aggregator,
                context=aggregator.context,
            )
            await processor.start()
            processors.append(processor)
        owner, other = processors
        connection = AsyncMock()
        data = (
            snapshot("completed", [notice(1)])
            if kind == "task"
            else {"contextId": "ctx", "parts": [{"text": "done"}]}
        )
        connection.command.return_value = {"kind": kind, kind: data}
        backend._registry.connection = AsyncMock(return_value=connection)
        callback = AsyncMock()
        await owner.handle_tool(params("send_message", {"agent": "a", "message": "new"}, callback))
        await other.flush()
        assert owner.contexts == frozenset({("a", "ctx")})
        assert other.contexts == frozenset()
        assert backend.contexts == frozenset({("a", "ctx")})
        assert callback.call_args.args[0]["status"] != "outside_context"
        assert not other.views
        if kind == "task":
            assert owner.views[("a", "t1")].notifications[1]["text"] == notice(1)["text"]
            await other.handle_tool(params("get_task", {"agent": "a", "task_id": "t1"}, callback))
            assert callback.call_args.args[0]["status"] == "outside_context"
            assert other.contexts == frozenset()
            assert not other.views
    finally:
        for processor in processors:
            await processor.cleanup()
        await timeline.close()
        await backend.close()


async def test_interrupted_new_submission_still_enrolls_processor_context():
    processor, _ = await make_processor(contexts=[])
    started, finish = asyncio.Event(), asyncio.Event()
    connection = AsyncMock()

    async def command(*args, **kwargs):
        started.set()
        await finish.wait()
        return {"kind": "task", "task": snapshot("completed", [notice(1)])}

    connection.command.side_effect = command
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    try:
        waiter = asyncio.create_task(
            processor.handle_tool(
                params("send_message", {"agent": "a", "message": "new"}, AsyncMock())
            )
        )
        await started.wait()
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
        finish.set()
        await asyncio.gather(*processor._operations)
        assert processor.contexts == frozenset({("a", "ctx")})
        assert processor.views[("a", "t1")].notifications[1]["text"] == notice(1)["text"]
    finally:
        finish.set()
        await processor.cleanup()


@pytest.mark.parametrize("method", ["get_task", "cancel_task", "send_message"])
@pytest.mark.parametrize("matches", [False, True])
async def test_transport_validates_context_before_publication_and_mutation(method, matches):
    async with BackendInterface(config=A2AConfig(), contexts=[]) as backend:
        http = httpx.AsyncClient()
        card = pb.AgentCard(
            name="Agent",
            supported_interfaces=[
                pb.AgentInterface(
                    url="http://example/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
                )
            ],
        )
        connection = A2AConnection(
            "a",
            http,
            card,
            A2AConfig(),
            backend._update_task,
            backend._connection_event,
            tracks_context=backend.tracks_context,
        )
        sdk = AsyncMock()
        connection.client = sdk
        value = snapshot("completed")
        sdk.get_task.return_value = ParseDict(value, pb.Task())
        sdk.cancel_task.return_value = ParseDict(value, pb.Task())
        sent = []

        async def send(request, *, context=None):
            sent.append(request)
            yield pb.StreamResponse(task=ParseDict(value, pb.Task()))

        connection.sender.send_message = send
        try:
            if matches:
                result = await connection.command(method, task_id="t1", context_id="ctx")
                assert result["task"] == value
                assert not connection.snapshots  # Verification never enrolls a context.
            else:
                with pytest.raises(ValueError, match="context does not match"):
                    await connection.command(method, task_id="t1", context_id="wrong")
                sdk.cancel_task.assert_not_awaited()
                assert not sent
            assert not connection.workers
            assert backend.snapshot("a", "t1") is None
            assert backend.contexts == frozenset()
        finally:
            await connection.close()


async def test_transport_rejects_wrong_response_before_caching_or_publishing():
    async with BackendInterface(config=A2AConfig()) as backend:
        http = httpx.AsyncClient()
        card = pb.AgentCard(
            name="Agent",
            supported_interfaces=[
                pb.AgentInterface(
                    url="http://example/a2a", protocol_binding="JSONRPC", protocol_version="1.0"
                )
            ],
        )
        connection = A2AConnection(
            "a", http, card, A2AConfig(), backend._update_task, backend._connection_event
        )
        sdk = AsyncMock()
        connection.client = sdk
        value = snapshot("completed")
        sdk.get_task.return_value = ParseDict(value, pb.Task())
        sdk.cancel_task.return_value = ParseDict({**value, "contextId": "other"}, pb.Task())
        events = AsyncMock()
        subscription = backend.subscribe(events)
        try:
            with pytest.raises(ValueError, match="context does not match"):
                await connection.command("cancel_task", task_id="t1", context_id="ctx")
            assert not connection.snapshots and not connection.workers
            await subscription.flush()
            events.assert_not_awaited()
            sdk.get_task.return_value = ParseDict({**value, "id": "other"}, pb.Task())
            with pytest.raises(ValueError, match="another Task"):
                await connection.command("get_task", task_id="t1", context_id="ctx")
            assert backend.snapshot("a", "t1") is None
        finally:
            await connection.close()


@pytest.mark.parametrize("method", ["get_task", "cancel_task"])
async def test_model_task_tools_accept_context_constraint(method):
    processor, _ = await make_processor(contexts=[("a", "ctx")])
    connection = AsyncMock()
    connection.command.return_value = {"kind": "task", "task": snapshot("completed")}
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    callback = AsyncMock()
    try:
        await processor.handle_tool(
            params(method, {"agent": "a", "task_id": "t1", "context_id": "ctx"}, callback)
        )
        assert callback.call_args.args[0]["status"] == "result"
        connection.command.assert_awaited_once_with(method, task_id="t1", context_id="ctx")
    finally:
        await processor.cleanup()


async def test_raw_a2a_message_preserves_parts_metadata_and_identity():
    http = httpx.AsyncClient()
    connection = A2AConnection(
        "a",
        http,
        pb.AgentCard(
            name="Agent",
            supported_interfaces=[
                pb.AgentInterface(
                    url="http://example/a2a",
                    protocol_binding="JSONRPC",
                    protocol_version="1.0",
                )
            ],
        ),
        A2AConfig(),
        AsyncMock(),
        AsyncMock(),
    )
    sent = []

    async def send(request):
        sent.append(request.message)
        yield pb.StreamResponse(
            message=pb.Message(
                message_id="response",
                context_id="c",
                role=pb.ROLE_AGENT,
                parts=[pb.Part(text="done")],
            )
        )

    connection.sender = AsyncMock()
    connection.sender.send_message = send
    try:
        result = await connection.command(
            "send_message",
            message={
                "messageId": "original",
                "contextId": "c",
                "role": "ROLE_USER",
                "metadata": {"custom": "value"},
                "parts": [{"data": {"question": 1}, "mediaType": "application/json"}],
            },
        )
        assert result["kind"] == "message"
        assert sent[0].message_id == "original"
        assert sent[0].context_id == "c"
        assert sent[0].metadata["custom"] == "value"
        assert sent[0].parts[0].data.struct_value.fields["question"].number_value == 1
    finally:
        await connection.close()


async def test_definite_a2a_rejection_reports_reason_instead_of_unconfirmed():
    from a2a.utils.errors import InvalidParamsError

    processor, _ = await make_processor()
    connection = AsyncMock()
    connection.command.side_effect = InvalidParamsError("Unknown skill_hint: live-lecture")
    processor.backend._registry.connection = AsyncMock(return_value=connection)
    callback = AsyncMock()
    try:
        await processor.handle_tool(
            params(
                "send_message",
                {"agent": "a", "message": "讲光线追踪", "skill": "live-lecture"},
                callback,
            )
        )
        result = callback.call_args.args[0]
        assert result["status"] == "error"
        assert result["error_type"] == "InvalidParamsError"
        assert "Unknown skill_hint: live-lecture" in result["message"]
        assert "could not be confirmed" not in result["message"]
    finally:
        await processor.cleanup()


def test_default_character_prompt_avoids_filler_hesitations():
    from interax_voice.harness.character_task.character_task_harness import CHARACTER_TASK_PROMPT

    assert "避免把“额”" in CHARACTER_TASK_PROMPT
    assert "自然地用一次“额”" not in CHARACTER_TASK_PROMPT
