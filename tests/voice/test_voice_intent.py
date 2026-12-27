"""Independent task state, throttling, ownership and persistent reports."""

import asyncio
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("pipecat")

from openai.types.chat import ChatCompletionUserMessageParam
from pipecat.frames.frames import LLMMessagesAppendFrame
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import UserTurnMessageAddedMessage
from pipecat.processors.frame_processor import FrameProcessor

from interax_voice.backend.config import A2AConfig
from interax_voice.backend.interface import BackendInterface
from interax_voice.backend.protocol import SendMessageTimeoutError
from interax_voice.backend.timeline import TIMELINE
from voice_intent.config import AgentGuidance, IntentConfig
from voice_intent.engine import VoiceIntent
from voice_intent.model import Decision, Operation, OperationParams, Report
from voice_intent.processor import IntentContextProcessor


def task(id="t", context="c", state="working"):
    return {
        "id": id,
        "contextId": context,
        "status": {"state": state},
        "artifacts": [{"artifactId": "answer", "parts": [{"text": "ready"}]}],
    }


def engine(
    decide=None,
    interval=0.04,
    *,
    yield_context=True,
    max_input_chars=48000,
    context_busy: Callable[[str, str], bool] | None = None,
):
    main = BackendInterface(config=A2AConfig())
    backend = BackendInterface(config=A2AConfig(), contexts=[])
    backend.describe = AsyncMock(return_value=[{"agent": "a", "name": "Agent"}])
    connection = AsyncMock()
    connection.command.return_value = {"kind": "task", "task": task()}
    backend._registry.connection = AsyncMock(return_value=connection)
    intent = VoiceIntent(
        IntentConfig(
            min_interval_s=interval,
            yield_context_on_main_use=yield_context,
            max_input_chars=max_input_chars,
        ),
        backend=backend,
        main_backend=main,
        decide=decide or AsyncMock(return_value=Decision()),
        context_busy=context_busy,
    )
    return intent, connection


async def settle(condition):
    async with asyncio.timeout(2):
        while not condition():
            await asyncio.sleep(0.002)


async def close(intent):
    await intent.close()
    await intent.main_backend.close()


def operation(
    method: Literal["send_message", "get_task", "cancel_task", "archive_task"] = "send_message",
    agent="a",
    **params,
):
    return Operation(agent=agent, method=method, params=OperationParams(**params))


async def test_dirty_timer_runs_at_minimum_interval_without_another_event():
    times = []

    async def decide(snapshot):
        times.append(time.monotonic())
        return Decision()

    intent, _ = engine(decide, interval=0.09)
    try:
        await intent.start()
        intent.turn("user", "first")
        await settle(lambda: len(times) == 1)
        intent.turn("user", "second")
        await asyncio.sleep(0.03)
        assert len(times) == 1
        await settle(lambda: len(times) == 2)
        assert times[1] - times[0] >= 0.09
        await asyncio.sleep(0.12)
        assert len(times) == 2
    finally:
        await close(intent)


async def test_observe_output_adds_bounded_assistant_text_to_the_next_decision():
    decide = AsyncMock(return_value=Decision())
    intent, _ = engine(decide, max_input_chars=4000)
    try:
        await intent.start()
        intent.observe_output(" \n ")
        intent.observe_output("前句。   \n\t 后句。")
        intent.observe_output("x" * 1200)
        await settle(lambda: decide.await_count == 1)
        assert decide.await_args_list[-1].args[0]["dialogue"] == [
            {"role": "assistant", "content": "前句。 后句。"},
            {"role": "assistant", "content": "x" * 1000},
        ]
    finally:
        await close(intent)


async def test_session_context_updates_and_removals_trigger_decisions_only_when_changed():
    decide = AsyncMock(return_value=Decision())
    intent, _ = engine(decide)
    try:
        await intent.start()
        intent.set_session_context("reference", "x" * 4100)
        await settle(lambda: decide.await_count == 1)
        assert decide.await_args_list[-1].args[0]["session_context"] == {"reference": "x" * 4000}

        intent.set_session_context("reference", "x" * 4000 + "different clipped suffix")
        intent.set_session_context("missing", None)
        assert intent.snapshot()["session_context"] == {"reference": "x" * 4000}

        intent.set_session_context("reference", "Updated")
        await settle(lambda: decide.await_count == 2)
        assert decide.await_args_list[-1].args[0]["session_context"] == {"reference": "Updated"}
        intent.set_session_context("reference", " \n ")
        await settle(lambda: decide.await_count == 3)
        assert decide.await_args_list[-1].args[0]["session_context"] == {}
    finally:
        await close(intent)


async def test_session_context_budget_includes_escaped_text_and_prefers_recent_updates():
    intent, _ = engine(max_input_chars=4000)
    try:
        for index in range(20):
            intent.set_session_context(f"reference-{index}", '"' * 1200)
        references = intent.snapshot()["session_context"]
        assert len(json.dumps(references, ensure_ascii=False)) <= 1000
        assert list(references) == ["reference-19"]
        assert references["reference-19"].startswith('"')
        intent.set_session_context("reference-19", None)
        assert intent.snapshot()["session_context"] == {}
    finally:
        await close(intent)


async def test_inflight_events_coalesce_and_never_overlap():
    release = asyncio.Event()
    snapshots = []

    async def decide(snapshot):
        snapshots.append(snapshot)
        await release.wait()
        return Decision()

    intent, _ = engine(decide)
    try:
        await intent.start()
        intent.turn("user", "first")
        await settle(lambda: len(snapshots) == 1)
        for n in range(5):
            intent.turn("user", str(n))
        await asyncio.sleep(0.06)
        assert len(snapshots) == 1
        release.set()
        await settle(lambda: len(snapshots) == 2)
        assert snapshots[1]["dialogue"][-1]["content"] == "4"
    finally:
        release.set()
        await close(intent)


async def test_operation_list_manages_multiple_agents_contexts_tasks_privately():
    intent, connection = engine()
    intent.backend.describe = AsyncMock(
        return_value=[{"agent": "a", "name": "Agent A"}, {"agent": "b", "name": "Agent B"}]
    )
    connection.command.side_effect = [
        {"kind": "task", "task": task("t1", "c1")},
        {"kind": "task", "task": task("t2", "c1")},
        {"kind": "task", "task": task("t3", "c2")},
    ]
    calls = 0

    async def decide(snapshot):
        nonlocal calls
        calls += 1
        return Decision(
            operations=[
                operation(message="one"),
                operation(message="two", context_id="c1"),
                operation(agent="b", message="three"),
            ]
            if calls == 1
            else []
        )

    intent.decide = decide
    try:
        await intent.start()
        intent.turn("user", "prepare")
        await settle(lambda: len(intent.work) == 3)
        assert set(intent.work) == {("a", "c1", "t1"), ("a", "c1", "t2"), ("b", "c2", "t3")}
        assert intent.main_backend.snapshot("a", "t1") is None
        assert intent.work[("a", "c1", "t1")]["reference"]["artifacts"]["answer"] == ["ready"]
    finally:
        await close(intent)


@pytest.mark.parametrize(
    "message",
    [
        "Prepare a draft",
        {
            "parts": [{"text": "Prepare a draft"}],
            "metadata": {"preparation": False, "custom": "keep"},
        },
    ],
)
async def test_preparation_messages_carry_preparation_metadata(message):
    decision = Decision(operations=[operation(message=message)])
    original = decision.model_dump()
    decide = AsyncMock(side_effect=[decision, Decision()])
    intent, connection = engine(decide)
    try:
        await intent.start()
        intent.turn("user", "Prepare")
        await settle(lambda: connection.command.await_count == 1)
        assert decide.await_args_list[0].args[0]["conversation_language"] == "en"
        assert connection.command.await_args.kwargs["metadata"] == {
            "preparation": True,
            "conversation_language": "en",
        }
        assert connection.command.await_args.kwargs["message"] == message
        assert decision.model_dump() == original
    finally:
        await close(intent)


async def test_notifications_and_full_text_results_reach_task_state():
    intent, connection = engine()
    record = {"seq": 1, "level": "info", "text": "useful result"}
    data = task()
    data["artifacts"].append(
        {
            "artifactId": "timeline",
            "extensions": [TIMELINE],
            "parts": [
                {"mediaType": "application/x-ndjson", "text": json.dumps(record) + "\n"},
            ],
        }
    )
    connection.command.return_value = {"kind": "task", "task": data}
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        entry = intent.snapshot()["work"][0]
        assert entry["notifications"] == [record]
        assert entry["reference"]["artifacts"] == {"answer": ["ready"]}
    finally:
        await close(intent)


async def test_message_result_without_task_is_retained():
    intent, connection = engine()
    result = {"kind": "message", "message": {"messageId": "m", "parts": [{"text": "answer"}]}}
    connection.command.return_value = result
    try:
        await intent.start()
        await intent._operate(operation(message={"parts": [{"text": "question"}]}))
        assert intent.work[("a", "", "")]["last_operation"]["result"] == result
    finally:
        await close(intent)


async def test_reports_are_explicit_persistent_updates_and_not_repeated():
    intent, _ = engine()
    reporter = AsyncMock()
    intent.set_reporter(reporter)
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        report = Report(
            agent="a", context_id="c", task_id="t", text="ready", artifact_ids=["answer"]
        )
        snapshot = intent.snapshot()
        await intent._report(report, snapshot)
        await intent._report(report, intent.snapshot())
        reporter.assert_awaited_once()
        content = reporter.call_args.args[1]["content"]
        assert "Preparation update" in content and re.search(r"[\u4e00-\u9fff]", content) is None
        report.text = "ready with extra detail"
        await intent._report(report, intent.snapshot())
        assert reporter.await_count == 2
        assert intent.snapshot()["work"][0]["last_report"]["text"] == report.text
        assert (
            reporter.call_args_list[0].args[1]["content"]
            != reporter.call_args_list[1].args[1]["content"]
        )
    finally:
        await close(intent)


async def test_completed_preparation_reconsiders_a_report_rejected_after_revision_change():
    resumed = asyncio.Event()
    in_flight = asyncio.Event()
    reporter = AsyncMock()
    stale = Report(agent="a", context_id="c", task_id="t", text="Draft", artifact_ids=["answer"])
    fresh = stale.model_copy(update={"text": "Final result"})
    recheck_seen = []

    async def decide(snapshot):
        entry = snapshot["work"][0]
        if entry["state"] == "working":
            in_flight.set()
            await resumed.wait()
            return Decision(memo="Already reported the draft", reports=[stale])
        recheck_seen.append(snapshot)
        if entry.get("report_pending") and entry["last_report"] is None:
            return Decision(memo="Final result reported", reports=[fresh])
        return Decision()

    intent, _ = engine(decide, interval=30)
    intent.set_reporter(reporter)
    try:
        intent.backend.track_context("a", "c")
        await intent.start()
        await intent.backend._update_task("a", task())
        await asyncio.wait_for(in_flight.wait(), timeout=2)
        completed = task(state="completed")
        completed["artifacts"][0]["parts"][0]["text"] = "final"
        await intent.backend._update_task("a", completed)
        await settle(lambda: intent.snapshot()["work"][0]["state"] == "completed")
        resumed.set()
        await settle(lambda: reporter.await_count == 1)
        assert "Already reported" not in recheck_seen[0]["memo"]
        assert "Final result" in reporter.await_args_list[0].args[1]["content"]
        assert intent.snapshot()["work"][0]["last_report"]["text"] == "Final result"
    finally:
        resumed.set()
        await close(intent)


async def test_preparation_status_does_not_display_memo_from_an_older_task_revision():
    async def decide(snapshot):
        state = snapshot["work"][0]["state"]
        return Decision(memo="Still preparing" if state == "working" else "Ready")

    intent, _ = engine(decide, interval=30)
    emitter = AsyncMock()
    intent.set_emitter(emitter)
    try:
        intent.backend.track_context("a", "c")
        await intent.start()
        await intent.backend._update_task("a", task())
        await settle(
            lambda: any(
                call.args[0]["summary"] == "Still preparing" for call in emitter.await_args_list
            )
        )
        await intent.backend._update_task("a", task(state="completed"))
        await settle(
            lambda: any(
                call.args[0]["preparation"]["state"] == "completed"
                for call in emitter.await_args_list
            )
        )
        assert not any(
            call.args[0]["summary"] == "Still preparing"
            and call.args[0]["preparation"]["state"] == "completed"
            for call in emitter.await_args_list
        )
    finally:
        await close(intent)


@pytest.mark.parametrize("artifact_chars", [5, 5000])
async def test_completed_preparation_reports_without_waiting_for_the_interval(artifact_chars):
    report = Report(agent="a", context_id="c", task_id="t", text="Ready", artifact_ids=["answer"])

    async def decide(snapshot):
        if not snapshot["work"]:
            return Decision(operations=[operation(message="Prepare a document")])
        return Decision(reports=[report])

    intent, connection = engine(decide, interval=30, max_input_chars=4000)
    completed = task(state="completed")
    completed["artifacts"][0]["parts"][0]["text"] = "x" * artifact_chars
    connection.command.return_value = {"kind": "task", "task": completed}
    reporter = AsyncMock()
    intent.set_reporter(reporter)
    try:
        await intent.start()
        intent.turn("user", "Discuss this document")
        await settle(lambda: reporter.await_count == 1)
        assert intent.snapshot()["work"][0]["last_report"]["text"] == "Ready"
    finally:
        await close(intent)


@pytest.mark.parametrize("intervening_event", ["user", "main", "main_task"])
async def test_new_preparation_from_superseded_decision_is_not_submitted(intervening_event):
    deciding = asyncio.Event()
    resume = asyncio.Event()
    reconsidering = asyncio.Event()

    async def decide(snapshot):
        if deciding.is_set():
            reconsidering.set()
            return Decision()
        deciding.set()
        await resume.wait()
        return Decision(operations=[operation(message="Old request")])

    intent, connection = engine(decide)
    try:
        await intent.start()
        intent.turn("user", "First topic")
        await asyncio.wait_for(deciding.wait(), timeout=2)
        if intervening_event == "user":
            intent.turn("user", "New topic")
        elif intervening_event == "main":
            await intent.begin_main_operation("send_message", {"agent": "a", "message": "Do it"})
        else:
            await intent.main_backend._update_task("a", task("main-task", "main-context"))
            assert intent._main_subscription is not None
            await intent._main_subscription.flush()
        resume.set()
        await asyncio.wait_for(reconsidering.wait(), timeout=2)
        connection.command.assert_not_awaited()
    finally:
        resume.set()
        await close(intent)


@pytest.mark.parametrize("structured", [False, True])
async def test_unconfirmed_preparation_records_wire_id_and_skips_the_same_submission(structured):
    seen = []

    def request(text: str, message_id: str) -> Operation:
        return operation(
            message={
                "messageId": message_id,
                "role": "ROLE_USER",
                "parts": [{"text": text}],
            }
            if structured
            else text
        )

    async def decide(snapshot):
        seen.append(snapshot)
        if len(seen) == 1:
            return Decision(operations=[request("Prepare a document", "first")])
        if len(seen) == 2:
            return Decision(
                operations=[
                    request("Prepare another document", "other"),
                    request("Prepare a document", "changed"),
                ]
            )
        return Decision()

    intent, connection = engine(decide)
    connection.command.side_effect = [
        SendMessageTimeoutError("request-on-wire"),
        SendMessageTimeoutError("second-wire-id"),
    ]
    try:
        await intent.start()
        intent.turn("user", "Discuss a document")
        await settle(lambda: len(seen) >= 3)
        assert connection.command.await_count == 2
        assert seen[1]["work"][0]["last_operation"]["request_id"] == "request-on-wire"
    finally:
        await close(intent)


async def test_handoff_blocks_only_addressed_task_and_does_not_copy_artifacts():
    intent, connection = engine()
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        second = intent._entry("a", "c", "t2")
        await intent.begin_main_operation("get_task", {"agent": "a", "task_id": "t"})
        await intent._operate(operation("cancel_task", task_id="t"))
        assert connection.command.await_count == 1
        assert intent.work[("a", "c", "t")]["owner"] == "main"
        assert second["owner"] == "intent"
        assert intent.main_backend.snapshot("a", "t") is None
    finally:
        await close(intent)


async def test_context_only_followup_releases_current_preparations():
    intent, _ = engine()
    try:
        intent._entry("a", "c", "t")
        intent._entry("a", "other", "t2")
        await intent.begin_main_operation("send_message", {"agent": "a", "context_id": "c"})
        assert intent.work[("a", "c", "t")]["owner"] == "main"
        assert intent.work[("a", "other", "t2")]["owner"] == "intent"
    finally:
        await close(intent)


async def test_terminal_task_uses_context_for_followup():
    intent, connection = engine()
    connection.command.return_value = {"kind": "task", "task": task(state="completed")}
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        with pytest.raises(ValueError, match="terminal"):
            await intent._operate(operation(message="change", task_id="t", context_id="c"))
        await intent._operate(operation(message="change", context_id="c"))
        assert connection.command.call_args.kwargs["task_id"] == ""
    finally:
        await close(intent)


async def test_handoff_does_not_wait_for_inflight_intent_request():
    intent, connection = engine()
    intent._entry("a", "c", "t")
    started, release = asyncio.Event(), asyncio.Event()

    async def send(*args, **kwargs):
        started.set()
        await release.wait()
        return {"kind": "task", "task": task()}

    connection.command.side_effect = send
    try:
        await intent.start()
        pending = asyncio.create_task(intent._operate(operation(message="change", task_id="t")))
        await started.wait()
        call = AsyncMock()
        await asyncio.wait_for(
            intent.main_operation("get_task", {"agent": "a", "task_id": "t"}, call), 0.1
        )
        call.assert_awaited_once()
        release.set()
        await pending
        assert intent.work[("a", "c", "t")]["owner"] == "main"
    finally:
        release.set()
        await close(intent)


async def test_cascade_report_appends_without_running_model_and_user_text_is_observed():
    intent, _ = engine()
    user = FrameProcessor()
    user.queue_frame = AsyncMock()
    context = LLMContext()
    stage = IntentContextProcessor(intent, user_aggregator=user, context=context)
    try:
        await stage.on_user_message(
            user, UserTurnMessageAddedMessage(content="topic", timestamp="now")
        )
        assert intent.turns[-1]["content"] == "topic"
        msg: ChatCompletionUserMessageParam = {"role": "user", "content": "prepared"}
        await stage.report("r", msg)
        await stage.report("r", msg)
        user.queue_frame.assert_awaited_once()
        frame = user.queue_frame.call_args.args[0]
        assert isinstance(frame, LLMMessagesAppendFrame) and frame.run_llm is False
    finally:
        await close(intent)


async def test_live_report_enters_remote_and_local_history_without_speech():
    from interax_voice.live import OpenAILiveLLMService

    live = OpenAILiveLLMService(
        api_key="test",
        base_url="https://example.com",
        model="test",
        voice="test",
        backend_agent="a",
        system_instruction="test",
    )
    live._connection = AsyncMock()
    intent, _ = engine()
    context = LLMContext()
    stage = IntentContextProcessor(
        intent, user_aggregator=FrameProcessor(), context=context, live=live
    )
    try:
        msg: ChatCompletionUserMessageParam = {"role": "user", "content": "prepared"}
        await stage.report("r", msg)
        await stage.report("r", msg)
        assert context.messages == [msg]
        events = [call.args[0] for call in live._connection.send.call_args_list]
        assert {e["type"] for e in events} == {"session.thinking.append", "response.item.create"}
        assert sum(e["type"] == "response.item.create" for e in events) == 1
    finally:
        await close(intent)


async def test_report_from_superseded_snapshot_is_not_published():
    intent, _ = engine()
    reporter = AsyncMock()
    intent.set_reporter(reporter)
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        snapshot = intent.snapshot()
        changed = task(state="failed")
        await intent.backend._update_task("a", changed)
        await intent._timeline.flush()
        assert intent._subscription is not None
        await intent._subscription.flush()
        await intent._report(Report(agent="a", context_id="c", task_id="t", text="ready"), snapshot)
        reporter.assert_not_awaited()
    finally:
        await close(intent)


async def test_snapshot_budget_marks_omissions_without_corrupting_state():
    intent, _ = engine()
    intent.config.max_input_chars = 4000
    try:
        for i in range(20):
            entry = intent._entry("a", f"c{i}", f"t{i}")
            entry["reference"] = {"artifacts": {"huge": "内容" * 10000}}
        snapshot = intent.snapshot()
        assert len(json.dumps(snapshot, ensure_ascii=False)) <= 4000
        assert any(w.get("truncated") for w in snapshot["work"])
        assert len(intent.work[("a", "c0", "t0")]["reference"]["artifacts"]["huge"]) == 20000
    finally:
        await close(intent)


async def test_late_submission_result_does_not_reclaim_handed_task():
    intent, _ = engine()
    try:
        await intent.begin_main_operation("get_task", {"agent": "a", "task_id": "t"})
        assert intent._entry("a", "c", "t")["owner"] == "main"
        assert intent._entry("a", "c", "other")["owner"] == "intent"
    finally:
        await close(intent)


async def test_failed_submission_is_state_and_does_not_automatically_retry():
    count = 0

    async def decide(snapshot):
        nonlocal count
        count += 1
        return Decision(operations=[operation(message="prepare")] if count == 1 else [])

    intent, connection = engine(decide)
    connection.command.side_effect = TimeoutError()
    try:
        await intent.start()
        intent.turn("user", "topic")
        await settle(lambda: count == 2)
        await asyncio.sleep(0.08)
        connection.command.assert_awaited_once()
        entry = intent.snapshot()["work"][0]
        assert entry["uncertain"] is True
        assert entry["last_operation"]["error"] == "TimeoutError"
        assert count == 2
    finally:
        await close(intent)


async def test_unknown_task_can_be_queried_and_enrolled_by_intent():
    intent, connection = engine()
    try:
        await intent.start()
        await intent._operate(operation("get_task", task_id="t"))
        assert intent.work[("a", "c", "t")]["reference"]["artifacts"]["answer"] == ["ready"]
        assert intent.main_backend.snapshot("a", "t") is None
        assert intent.backend.contexts == frozenset({("a", "c")})
    finally:
        await close(intent)


async def test_owned_html_remains_private_and_has_the_common_model_reference():
    from interax_voice.backend.interface import TaskUpdated
    from interax_voice.backend.renderable_html import HTML_EXTENSION, model_reference
    from interax_voice.backend.timeline import TimelineUpdated

    intent, _ = engine()
    artifact = {
        "artifactId": "slides",
        "extensions": [HTML_EXTENSION],
        "parts": [
            {
                "mediaType": "application/json",
                "data": {
                    "htmlId": "deck",
                    "htmlVersion": 1,
                    "pages": [{"id": "one", "title": "Objects", "html": "<h1>Objects</h1>"}],
                },
            }
        ],
    }
    data = {**task(state="completed"), "artifacts": [artifact]}
    try:
        await intent._on_task(TimelineUpdated(TaskUpdated("a", data, 1), [], None))
        assert intent.work[("a", "c", "t")]["reference"]["artifacts"]["slides"] == model_reference(
            artifact
        )
        assert intent.main_backend.snapshot("a", "t") is None
    finally:
        await close(intent)


async def main_send(intent, result, *, context="c", operation_id="main-send"):
    connection = AsyncMock()
    connection.command.return_value = result
    intent.main_backend._registry.connection = AsyncMock(return_value=connection)

    async def call():
        await intent.main_backend.send_message(
            "a", "continue", context_id=context, operation_id=operation_id
        )

    await intent.main_operation(
        "send_message",
        {"agent": "a", "context_id": context},
        call,
        operation_id=operation_id,
    )


async def test_busy_main_context_is_yielded_and_released_without_an_intent_handoff():
    busy = {("a", "c")}
    decide = AsyncMock(return_value=Decision())
    intent, _ = engine(decide, yield_context=False, context_busy=lambda a, c: (a, c) in busy)
    try:
        await intent.start()
        await main_send(intent, {"kind": "task", "task": task(state="completed")}, context="")
        await settle(
            lambda: (
                decide.await_count > 0
                and decide.await_args_list[-1].args[0]["yielded_contexts"]
                == [{"agent": "a", "context_id": "c"}]
            )
        )

        busy.clear()
        intent.notify_context_state("a", "c")
        await settle(lambda: decide.await_args_list[-1].args[0]["yielded_contexts"] == [])

        busy.add(("a", "c"))
        intent.notify_context_state("a", "c")
        assert intent.snapshot()["yielded_contexts"] == [{"agent": "a", "context_id": "c"}]
        await settle(lambda: bool(decide.await_args_list[-1].args[0]["yielded_contexts"]))

        busy.clear()
        intent.notify_context_state("a", "c")
        await settle(lambda: decide.await_args_list[-1].args[0]["yielded_contexts"] == [])
        busy.add(("a", "c"))
        intent.notify_context_state("a", "c")
        intent.turn("user", "Continue")
        await settle(lambda: bool(decide.await_args_list[-1].args[0]["yielded_contexts"]))
        busy.clear()
        intent.notify_context_state("a", "c")
        await settle(lambda: decide.await_args_list[-1].args[0]["yielded_contexts"] == [])
    finally:
        await close(intent)


async def test_main_task_protects_context_before_playback_and_releases_after_both_end():
    busy = set()
    attempted = False

    async def decide(snapshot):
        nonlocal attempted
        if snapshot["yielded_contexts"] and not attempted:
            attempted = True
            return Decision(
                operations=[
                    operation(message="Prepare over an active task", context_id="c"),
                    operation(message="Prepare by task ID", task_id="t"),
                ]
            )
        return Decision()

    intent, connection = engine(decide, context_busy=lambda a, c: c in busy)
    try:
        await intent.start()
        await main_send(intent, {"kind": "task", "task": task()}, context="")
        assert intent.snapshot()["yielded_contexts"] == [{"agent": "a", "context_id": "c"}]
        await settle(lambda: len(intent.snapshot().get("operation_errors", [])) == 2)
        connection.command.assert_not_awaited()
        busy.add("c")
        intent.notify_context_state("a", "c")
        busy.clear()
        intent.notify_context_state("a", "c")
        assert intent.snapshot()["yielded_contexts"] == [{"agent": "a", "context_id": "c"}]
        await intent.main_backend._update_task("a", task(state="completed"))
        await settle(lambda: intent.snapshot()["yielded_contexts"] == [])
    finally:
        await close(intent)


async def test_snapshot_does_not_scan_historical_main_contexts():
    busy = Mock(return_value=False)
    intent, _ = engine(context_busy=busy)
    try:
        await intent.start()
        for index in range(800):
            await intent.main_backend._update_task(
                "a",
                task(id=f"t{index}", context=f"c{index}", state="completed"),
            )
        await main_send(intent, {"kind": "task", "task": task("last", "active")}, context="")
        before = busy.call_count
        assert intent.snapshot()["yielded_contexts"] == [{"agent": "a", "context_id": "active"}]
        assert busy.call_count - before <= 1
    finally:
        await close(intent)


async def test_busy_context_rejects_preparation_and_allows_a_new_context():
    decisions = []
    attempted = False

    async def decide(snapshot):
        nonlocal attempted
        decisions.append(snapshot)
        if snapshot["yielded_contexts"] and not attempted:
            attempted = True
            return Decision(
                operations=[
                    operation(message="Explicit context", context_id="c"),
                    operation(message={"contextId": "c", "parts": [{"text": "Embedded context"}]}),
                    operation(message="Context of an existing task", task_id="t"),
                    operation(message="Independent draft"),
                ]
            )
        return Decision()

    context_busy = Mock(side_effect=lambda agent, context: (agent, context) == ("a", "c"))
    intent, connection = engine(decide, context_busy=context_busy)
    connection.command.return_value = {"kind": "task", "task": task("new", "independent")}
    try:
        await intent.start()
        await main_send(intent, {"kind": "task", "task": task()}, context="")
        await settle(lambda: any(s.get("operation_errors") for s in decisions))
        connection.command.assert_awaited_once()
        assert connection.command.await_args.kwargs["message"] == "Independent draft"
        errors = next(s["operation_errors"] for s in decisions if s.get("operation_errors"))
        assert len(errors) == 3
        assert all("new context" in error["error"] for error in errors)
        assert all(call.args[1] for call in context_busy.call_args_list)
    finally:
        await close(intent)


async def test_preparation_requires_known_context_for_task_only_sends_with_busy_check():
    decisions = []

    async def decide(snapshot):
        decisions.append(snapshot)
        if len(decisions) == 1:
            return Decision(operations=[operation(message="Unverified target", task_id="unknown")])
        return Decision()

    intent, connection = engine(decide, context_busy=lambda a, c: (a, c) == ("a", "c"))
    try:
        await intent.start()
        intent.turn("user", "Prepare a supplement")
        await settle(lambda: len(decisions) == 2)
        (error,) = decisions[-1]["operation_errors"]
        assert "get_task" in error["error"]
        connection.command.assert_not_awaited()
    finally:
        await close(intent)


async def test_context_release_waits_for_all_known_tasks_and_keeps_old_task_handoff():
    intent, connection = engine()
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        await main_send(intent, {"kind": "task", "task": task("main")})
        assert intent.snapshot()["yielded_contexts"] == [{"agent": "a", "context_id": "c"}]
        with pytest.raises(ValueError, match="currently in use"):
            await intent._operate(operation(message="blocked", context_id="c"))
        assert connection.command.await_count == 1
        await intent.main_backend._update_task("a", task("main", state="completed"))
        assert intent._main_subscription is not None
        await intent._main_subscription.flush()
        assert intent.snapshot()["yielded_contexts"]  # Original preparation is still active.
        await intent.backend._update_task("a", task(state="completed"))
        await intent._timeline.flush()
        assert intent._subscription is not None
        await intent._subscription.flush()
        assert intent.snapshot()["yielded_contexts"] == []
        await intent._operate(operation("get_task", task_id="t"))
        await intent._operate(operation("get_task", task_id="main"))
        assert connection.command.await_count == 1
        connection.command.return_value = {"kind": "task", "task": task("new")}
        await intent._operate(operation(message="new preparation", context_id="c"))
        assert intent.work[("a", "c", "new")]["owner"] == "intent"
        assert connection.command.await_count == 2
        # Main-client results were used only for coordination, never model-facing references.
        assert ("a", "c", "main") not in intent.work
    finally:
        await close(intent)


@pytest.mark.parametrize("main_state", ["working", "completed"])
async def test_new_topic_can_start_while_old_tasks_remain_main_owned(main_state):
    intent, connection = engine()
    connection.command.return_value = {"kind": "task", "task": task(state="completed")}
    try:
        await intent.start()
        await intent._operate(operation(message="prepare technical interview"))
        await main_send(intent, {"kind": "task", "task": task("main", state=main_state)})
        assert intent.work[("a", "c", "t")]["owner"] == "main"
        assert bool(intent.snapshot()["yielded_contexts"]) is (main_state == "working")

        connection.command.return_value = {"kind": "task", "task": task("hr", "hr-context")}
        await intent._operate(operation(message="prepare HR interview"))

        assert connection.command.await_count == 2
        assert not connection.command.call_args.kwargs["context_id"]
        assert not connection.command.call_args.kwargs["task_id"]
        assert intent.work[("a", "hr-context", "hr")]["owner"] == "intent"
        assert intent.work[("a", "c", "t")]["owner"] == "main"
    finally:
        await close(intent)


async def test_context_is_held_until_main_submission_returns_even_if_task_already_ended():
    intent, _ = engine()
    started, release = asyncio.Event(), asyncio.Event()
    try:
        await intent.start()

        async def call():
            await intent.main_backend._update_task("a", task(state="completed"))
            started.set()
            await release.wait()

        pending = asyncio.create_task(
            intent.main_operation(
                "send_message",
                {"agent": "a", "context_id": "c"},
                call,
            )
        )
        await started.wait()
        assert intent._main_subscription is not None
        await intent._main_subscription.flush()
        assert intent.snapshot()["yielded_contexts"]
        release.set()
        await pending
        assert not intent.snapshot()["yielded_contexts"]
    finally:
        release.set()
        await close(intent)


@pytest.mark.parametrize("state", ["completed", "failed", "canceled", "rejected"])
async def test_main_terminal_state_releases_context_despite_stale_intent_snapshot(state):
    intent, _ = engine()
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        await main_send(intent, {"kind": "task", "task": task()})
        await intent.main_backend._update_task("a", task(state=state))
        assert intent._main_subscription is not None
        await intent._main_subscription.flush()
        assert not intent.snapshot()["yielded_contexts"]
        assert intent.work[("a", "c", "t")]["owner"] == "main"
    finally:
        await close(intent)


@pytest.mark.parametrize("state", ["working", "input-required", "auth-required", "submitted"])
async def test_nonterminal_main_task_keeps_context_yielded(state):
    intent, _ = engine()
    try:
        await intent.start()
        await main_send(intent, {"kind": "task", "task": task(state=state)})
        assert intent.snapshot()["yielded_contexts"]
    finally:
        await close(intent)


async def test_direct_message_releases_idle_context():
    intent, _ = engine()
    try:
        await intent.start()
        await main_send(intent, {"kind": "message", "message": {"contextId": "c", "parts": []}})
        assert not intent.snapshot()["yielded_contexts"]
    finally:
        await close(intent)


async def test_disabled_context_policy_preserves_other_tasks_and_task_handoff():
    intent, connection = engine(yield_context=False)
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        await main_send(intent, {"kind": "task", "task": task("main", state="completed")})
        assert not intent.snapshot()["yielded_contexts"]
        assert intent.work[("a", "c", "t")]["owner"] == "intent"
        await intent._operate(operation("get_task", task_id="t"))
        assert connection.command.await_count == 2
        await intent.begin_main_operation("get_task", {"agent": "a", "task_id": "t"})
        await intent._operate(operation("get_task", task_id="t"))
        assert connection.command.await_count == 2
        connection.command.return_value = {"kind": "task", "task": task("new")}
        await intent._operate(operation(message="parallel preparation", context_id="c"))
        assert intent.work[("a", "c", "new")]["owner"] == "intent"
    finally:
        await close(intent)


async def test_disabled_context_policy_allows_writing_an_independent_working_task():
    async def decide(snapshot):
        if not snapshot["work"]:
            return Decision(operations=[operation(message="prepare")])
        if snapshot["dialogue"][-1]["content"] == "refine":
            return Decision(operations=[operation(message="refine", task_id="t")])
        return Decision()

    intent, connection = engine(decide, yield_context=False)
    try:
        await intent.start()
        intent.turn("user", "prepare")
        await settle(lambda: len(intent.snapshot()["work"]) == 1)
        await main_send(intent, {"kind": "task", "task": task("main", state="working")})
        intent.turn("user", "refine")
        await settle(
            lambda: (
                connection.command.await_count == 2
                or bool(intent.snapshot().get("operation_errors"))
            )
        )
        assert intent.snapshot()["yielded_contexts"] == []
        assert intent.snapshot()["work"][0]["owner"] == "intent"
        assert connection.command.await_count == 2
        assert connection.command.await_args.kwargs["task_id"] == "t"
        assert not intent.snapshot().get("operation_errors")
    finally:
        await close(intent)


async def test_uncertain_main_submission_does_not_release_until_successful_context_followup():
    intent, _ = engine()
    main_connection = AsyncMock()
    main_connection.command.side_effect = TimeoutError()
    intent.main_backend._registry.connection = AsyncMock(return_value=main_connection)
    try:
        await intent.start()

        async def call():
            # The main tool handler also converts transport errors into tool results.
            try:
                await intent.main_backend.send_message(
                    "a", "continue", context_id="c", operation_id="timeout"
                )
            except TimeoutError:
                pass

        await intent.main_operation(
            "send_message", {"agent": "a", "context_id": "c"}, call, operation_id="timeout"
        )
        assert intent.snapshot()["yielded_contexts"]
        await main_send(intent, {"kind": "task", "task": task(state="completed")})
        assert not intent.snapshot()["yielded_contexts"]
    finally:
        await close(intent)


async def test_cancelled_main_waiter_keeps_context_until_remote_operation_resolves():
    intent, _ = engine()
    started, release = asyncio.Event(), asyncio.Event()
    main_connection = AsyncMock()

    async def command(*args, **kwargs):
        started.set()
        await release.wait()
        return {"kind": "task", "task": task(state="completed")}

    main_connection.command.side_effect = command
    intent.main_backend._registry.connection = AsyncMock(return_value=main_connection)
    try:
        await intent.start()

        async def call():
            await intent.main_backend.send_message(
                "a", "continue", context_id="c", operation_id="canceled-waiter"
            )

        pending = asyncio.create_task(
            intent.main_operation(
                "send_message",
                {"agent": "a", "context_id": "c"},
                call,
                operation_id="canceled-waiter",
            )
        )
        await started.wait()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert intent.snapshot()["yielded_contexts"]
        release.set()
        await settle(lambda: not intent.snapshot()["yielded_contexts"])
    finally:
        release.set()
        await close(intent)


@pytest.mark.parametrize("enabled", [True, False])
async def test_prompts_share_configured_policy_and_examples_validate(enabled):
    from voice_intent.prompt import handoff_prompt, intent_prompt

    config = IntentConfig(yield_context_on_main_use=enabled)
    assert ("Context 兼容模式" in handoff_prompt(config)) is enabled
    assert ("Context 兼容模式" in intent_prompt(config)) is enabled
    examples = re.findall(r'^\{"operations".*$', intent_prompt(config), re.MULTILINE)
    assert examples
    for example in examples:
        Decision.model_validate_json(example)


async def test_terminal_preparation_observation_can_release_stale_main_state():
    intent, _ = engine()
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        await main_send(intent, {"kind": "task", "task": task()})
        await intent.backend._update_task("a", task(state="completed"))
        await intent._timeline.flush()
        assert intent._subscription is not None
        await intent._subscription.flush()
        assert not intent.snapshot()["yielded_contexts"]
    finally:
        await close(intent)


async def test_late_preparation_result_holds_context_and_does_not_regain_task():
    intent, connection = engine()
    started, release = asyncio.Event(), asyncio.Event()

    async def command(*args, **kwargs):
        started.set()
        await release.wait()
        return {"kind": "task", "task": task("late")}

    connection.command.side_effect = command
    try:
        await intent.start()
        pending = asyncio.create_task(intent._operate(operation(message="prepare", context_id="c")))
        await started.wait()
        await main_send(intent, {"kind": "message", "message": {"contextId": "c", "parts": []}})
        assert intent.snapshot()["yielded_contexts"]
        release.set()
        await pending
        assert intent.snapshot()["yielded_contexts"]
        assert intent.work[("a", "c", "late")]["owner"] == "main"
        await intent.backend._update_task("a", task("late", state="completed"))
        await intent._timeline.flush()
        assert intent._subscription is not None
        await intent._subscription.flush()
        assert not intent.snapshot()["yielded_contexts"]
    finally:
        release.set()
        await close(intent)


async def test_two_main_submissions_hold_context_until_both_return_and_agent_scope_isolated():
    intent, connection = engine()
    intent.backend.describe = AsyncMock(
        return_value=[{"agent": "a", "name": "Agent A"}, {"agent": "b", "name": "Agent B"}]
    )
    first_started, second_started, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    try:
        await intent.start()

        async def first():
            first_started.set()
            await release.wait()

        async def second():
            second_started.set()

        pending = asyncio.create_task(
            intent.main_operation(
                "send_message",
                {"agent": "a", "context_id": "c"},
                first,
            )
        )
        await first_started.wait()
        await intent.main_operation("send_message", {"agent": "a", "context_id": "c"}, second)
        assert second_started.is_set()
        assert intent.snapshot()["yielded_contexts"]
        await intent._operate(operation(agent="b", message="independent", context_id="c"))
        assert connection.command.await_count == 1
        release.set()
        await pending
        assert not intent.snapshot()["yielded_contexts"]
    finally:
        release.set()
        await close(intent)


async def test_main_callback_failure_does_not_leave_a_permanent_pending_token():
    intent, _ = engine()
    try:
        await intent.start()
        with pytest.raises(RuntimeError):
            await intent.main_operation(
                "send_message",
                {"agent": "a", "context_id": "c"},
                AsyncMock(side_effect=RuntimeError("callback failed")),
            )
        assert not intent._pending_main
        assert intent.snapshot()["yielded_contexts"]
        await main_send(intent, {"kind": "task", "task": task(state="completed")})
        assert not intent.snapshot()["yielded_contexts"]
    finally:
        await close(intent)


async def test_requested_skill_survives_query_and_is_in_report():
    intent, _ = engine()
    reporter = AsyncMock()
    intent.set_reporter(reporter)
    try:
        await intent.start()
        await intent._operate(operation(message="prepare two pages", skill="live-slides"))
        await intent._operate(operation("get_task", task_id="t"))
        snapshot = intent.snapshot()
        assert snapshot["work"][0]["requested_skill"] == "live-slides"
        assert snapshot["work"][0]["last_operation"]["method"] == "get_task"
        report = Report(agent="a", context_id="c", task_id="t", text="Two pages available")
        await intent._report(report, snapshot)
        payload = json.loads(reporter.call_args.args[1]["content"].split("\n", 1)[1])
        assert payload["requested_skill"] == "live-slides"
        await intent._report(report, intent.snapshot())
        reporter.assert_awaited_once()
    finally:
        await close(intent)


def test_guidance_is_scoped_ordered_and_role_specific(tmp_path):
    from voice_intent.prompt import handoff_prompt, intent_prompt

    files = {}
    for name in ("prepare", "slides", "handoff"):
        files[name] = tmp_path / (name + ".md")
        files[name].write_text("GUIDE_" + name)
    config = IntentConfig(
        agent_guidance={
            "work": AgentGuidance(
                preparation=[files["prepare"], files["slides"]],
                handoff=[files["handoff"]],
            ),
        }
    )
    preparation, handoff = intent_prompt(config), handoff_prompt(config)
    assert "Agent work 的使用指南" in preparation
    assert preparation.index("GUIDE_prepare") < preparation.index("GUIDE_slides")
    assert "GUIDE_handoff" not in preparation
    assert "GUIDE_handoff" in handoff
    assert "GUIDE_prepare" not in handoff
    assert "使用指南" not in intent_prompt(IntentConfig())
    config.agent_guidance["work"].preparation = [tmp_path / "missing.md"]
    with pytest.raises(FileNotFoundError):
        intent_prompt(config)


def test_handoff_routes_ready_results_and_followup_work_to_different_tools():
    from voice_intent.prompt import handoff_prompt

    rows = [line for line in handoff_prompt(IntentConfig()).splitlines() if line.startswith("|")]
    ready = next((line for line in rows if "get_task" in line), "")
    assert all(word in ready for word in ("指南", "无需修改", "agent", "task_id", "context_id"))
    followup = next(line for line in rows if "已结束" in line)
    assert all(
        word in followup
        for word in (
            "修改",
            "send_message",
            "context_id",
            "省略",
            "task_id",
        )
    )


def test_guidance_config_rejects_unknown_agents_and_fields(tmp_path):
    from interax_voice.config import load_config

    path = tmp_path / "interax.toml"
    path.write_text("[intent.agent_guidance.typo]\npreparation = []\n")
    with pytest.raises(ValueError, match="unknown agents"):
        load_config(path, environ={})
    path.write_text("[intent.agent_guidance.interax]\npreperation = []\n")
    with pytest.raises(ValueError, match="Extra inputs"):
        load_config(path, environ={})
    path.write_text(
        '[a2a.agents.interax]\n[intent.agent_guidance.interax]\npreparation = ["guide.md"]\n'
    )
    config = load_config(path, environ={})
    assert config.intent.agent_guidance["interax"].preparation[0].name == "guide.md"


@pytest.mark.parametrize("state", ["completed", "failed", "canceled", "rejected"])
async def test_archive_is_local_and_exposes_only_summary_and_identity(state):
    intent, connection = engine()
    connection.command.return_value = {"kind": "task", "task": task(state=state)}
    reporter = AsyncMock()
    intent.set_reporter(reporter)
    try:
        await intent.start()
        await intent._operate(operation(message="prepare", skill="live-slides"))
        await intent._operate(operation("archive_task", task_id="t", summary="  Ready material  "))
        expected = {
            "agent": "a",
            "context_id": "c",
            "task_id": "t",
            "state": state,
            "archived": True,
            "summary": "Ready material",
        }
        assert intent.snapshot()["work"] == [expected]
        assert ("a", "c", "t") not in intent._views
        assert "reference" not in intent.work[("a", "c", "t")]
        connection.command.assert_awaited_once()
        reporter.assert_not_awaited()
        await intent._report(
            Report(agent="a", context_id="c", task_id="t", text="new report"), intent.snapshot()
        )
        reporter.assert_not_awaited()
        # Later transport updates do not undo the model's archive decision.
        updated = task(state=state)
        updated["artifacts"][0]["parts"] = [{"text": "updated result"}]
        await intent.backend._update_task("a", updated)
        await intent._timeline.flush()
        assert intent._subscription is not None
        await intent._subscription.flush()
        assert intent.snapshot()["work"] == [expected]
        await intent._operate(operation("archive_task", task_id="t", summary="Revised summary"))
        assert intent.snapshot()["work"][0]["summary"] == "Revised summary"
        assert any(event.kind == "archive" for event in intent.trace._events)
    finally:
        await close(intent)


@pytest.mark.parametrize("state", ["submitted", "working", "input_required", "auth_required", ""])
async def test_archive_rejects_unfinished_tasks(state):
    intent, connection = engine()
    try:
        entry = intent._entry("a", "c", "t")
        entry["state"] = state
        with pytest.raises(ValueError, match="terminal"):
            await intent._operate(operation("archive_task", task_id="t", summary="summary"))
        assert not entry.get("archived")
        connection.command.assert_not_awaited()
    finally:
        await close(intent)


async def test_archive_rejects_unknown_or_wrong_context_without_creating_work():
    intent, connection = engine()
    try:
        with pytest.raises(ValueError, match="known terminal"):
            await intent._operate(operation("archive_task", task_id="missing", summary="summary"))
        assert not intent.work
        intent._entry("a", "c", "t")["state"] = "completed"
        with pytest.raises(ValueError, match="context"):
            await intent._operate(
                operation("archive_task", task_id="t", context_id="other", summary="summary")
            )
        assert not intent.work[("a", "c", "t")].get("archived")
        connection.command.assert_not_awaited()
    finally:
        await close(intent)


@pytest.mark.parametrize(
    "params",
    [
        {"task_id": "t"},
        {"task_id": "t", "summary": "   "},
        {"summary": "summary"},
        {"task_id": "t", "summary": "x" * 1501},
        {"task_id": "t", "summary": "summary", "message": "send"},
        {"task_id": "t", "summary": "summary", "skill": "live-slides"},
    ],
)
def test_archive_schema_requires_bounded_summary_and_task(params):
    with pytest.raises(ValueError):
        operation("archive_task", **params)


def test_backend_operations_reject_archive_summary():
    with pytest.raises(ValueError, match="only supported"):
        operation(message="prepare", summary="summary")


async def test_get_task_restores_identical_archived_snapshot_without_duplicate_report():
    intent, connection = engine()
    connection.command.return_value = {"kind": "task", "task": task(state="completed")}
    reporter = AsyncMock()
    intent.set_reporter(reporter)
    report = Report(agent="a", context_id="c", task_id="t", text="ready")
    try:
        await intent.start()
        await intent._operate(operation(message="prepare", skill="live-slides"))
        await intent._report(report, intent.snapshot())
        await intent._operate(operation("archive_task", task_id="t", summary="summary"))
        await intent._operate(operation("get_task", task_id="t"))
        entry = intent.snapshot()["work"][0]
        assert not entry.get("archived")
        assert "summary" not in entry
        assert entry["reference"]["artifacts"]["answer"] == ["ready"]
        assert entry["requested_skill"] == "live-slides"
        assert entry["last_operation"]["method"] == "get_task"
        assert "summary" not in connection.command.call_args.kwargs
        await intent._report(report, intent.snapshot())
        reporter.assert_awaited_once()
    finally:
        await close(intent)


async def test_failed_get_keeps_archive_and_exposes_error_next_round():
    decisions = []

    async def decide(snapshot):
        decisions.append(snapshot)
        return Decision(
            operations=[operation("get_task", task_id="t")] if len(decisions) == 1 else []
        )

    intent, connection = engine(decide)
    intent._entry("a", "c", "t")["state"] = "completed"
    await intent._operate(operation("archive_task", task_id="t", summary="summary"))
    connection.command.side_effect = TimeoutError()
    try:
        await intent.start()
        await settle(lambda: len(decisions) >= 2)
        assert decisions[1]["work"] == decisions[0]["work"]
        assert "reload failed" in decisions[1]["operation_errors"][0]["error"]
        connection.command.assert_awaited_once()
    finally:
        await close(intent)


@pytest.mark.parametrize("archived", [False, True])
async def test_handoff_removes_details_and_cannot_be_restored_by_late_updates(archived):
    intent, connection = engine()
    connection.command.return_value = {"kind": "task", "task": task(state="completed")}
    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        if archived:
            await intent._operate(operation("archive_task", task_id="t", summary="summary"))
        await intent.begin_main_operation("get_task", {"agent": "a", "task_id": "t"})
        assert intent.snapshot()["work"] == []
        assert set(intent.work[("a", "c", "t")]) == {
            "agent",
            "context_id",
            "task_id",
            "owner",
            "state",
        }
        assert ("a", "c", "t") not in intent._views
        updated = task(state="completed")
        updated["status"]["timestamp"] = "2026-12-11T22:00:00Z"
        await intent.backend._update_task("a", updated)
        await intent._timeline.flush()
        assert intent._subscription is not None
        await intent._subscription.flush()
        await intent._operate(operation("get_task", task_id="t"))
        await intent._operate(operation("archive_task", task_id="t", summary="summary"))
        assert intent.snapshot()["work"] == []
        connection.command.assert_awaited_once()
    finally:
        await close(intent)


async def test_handoff_during_archive_reload_keeps_task_hidden():
    intent, connection = engine()
    connection.command.return_value = {"kind": "task", "task": task(state="completed")}
    started, release = asyncio.Event(), asyncio.Event()

    async def query(*args, **kwargs):
        started.set()
        await release.wait()
        return {"kind": "task", "task": task(state="completed")}

    try:
        await intent.start()
        await intent._operate(operation(message="prepare"))
        await intent._operate(operation("archive_task", task_id="t", summary="summary"))
        connection.command.side_effect = query
        pending = asyncio.create_task(intent._operate(operation("get_task", task_id="t")))
        await started.wait()
        await intent.begin_main_operation("get_task", {"agent": "a", "task_id": "t"})
        release.set()
        await pending
        assert intent.snapshot()["work"] == []
        assert "reference" not in intent.work[("a", "c", "t")]
        assert "last_operation" not in intent.work[("a", "c", "t")]
    finally:
        release.set()
        await close(intent)


async def test_main_new_delegation_is_observed_without_handing_off_preparation():
    from interax_voice.backend.interface import TaskUpdated

    intent, preparation = engine()
    main = AsyncMock()
    main.command.return_value = {"kind": "task", "task": task("main", "independent")}
    intent.main_backend._registry.connection = AsyncMock(return_value=main)
    try:
        await intent.start()
        await intent._operate(operation(message="prepare an explanation"))

        async def call():
            pending = intent.snapshot()["main_operations"][-1]
            assert pending["status"] == "pending"
            assert pending["request"]["text_preview"] == "make the requested presentation"
            await intent.main_backend.send_message(
                "a", "make the requested presentation", operation_id="new-main"
            )

        await intent.main_operation(
            "send_message",
            {"agent": "a", "message": "make the requested presentation", "skill": "slides"},
            call,
            operation_id="new-main",
        )
        observed = intent.snapshot()["main_operations"][-1]
        assert observed["status"] == "returned"
        assert observed["request"]["context_id"] == ""
        assert observed["request"]["skill"] == "slides"
        assert observed["result"] == {
            "kind": "task",
            "context_id": "independent",
            "task_id": "main",
            "state": "working",
            "text_preview": "",
        }
        assert intent.snapshot()["work"][0]["owner"] == "intent"
        assert intent.snapshot()["yielded_contexts"] == [
            {"agent": "a", "context_id": "independent"}
        ]
        assert preparation.command.await_count == 1  # Observing does not cancel or delegate.

        intent._changed.clear()
        await intent._on_main_event(TaskUpdated("a", task("main", "independent"), 2))
        assert not intent._changed.is_set()  # Artifact-only updates do not schedule decisions.
        completed = task("main", "independent", "completed")
        completed["status"]["message"] = {"parts": [{"text": "Delivered two pages"}]}
        await intent._on_main_event(TaskUpdated("a", completed, 3))
        assert intent._changed.is_set()
        result = intent.snapshot()["main_operations"][-1]["result"]
        assert result["state"] == "completed"
        assert result["text_preview"] == "Delivered two pages"
        assert "artifacts" not in result
        assert observed["result"]["state"] == "working"  # Snapshot is detached.
    finally:
        await close(intent)


@pytest.mark.parametrize(
    "method,state", [("get_task", "input_required"), ("cancel_task", "working")]
)
async def test_main_task_operations_expose_actual_returned_state(method, state):
    intent, _ = engine()
    connection = AsyncMock()
    connection.command.return_value = {"kind": "task", "task": task(state=state)}
    intent.main_backend._registry.connection = AsyncMock(return_value=connection)
    try:
        await intent.start()

        async def call():
            command = (
                intent.main_backend.get_task
                if method == "get_task"
                else intent.main_backend.cancel_task
            )
            await command("a", "t", operation_id="main-operation")

        await intent.main_operation(
            method, {"agent": "a", "task_id": "t"}, call, operation_id="main-operation"
        )
        observed = intent.snapshot()["main_operations"][-1]
        assert observed["method"] == method
        assert observed["status"] == "returned"
        assert observed["result"]["state"] == state
    finally:
        await close(intent)


async def test_main_standard_message_observation_keeps_text_and_ids_only():
    intent, _ = engine(yield_context=False)
    connection = AsyncMock()
    connection.command.return_value = {
        "kind": "message",
        "message": {
            "contextId": "c",
            "parts": [{"text": "Here is the answer"}, {"data": {"large": "opaque"}}],
        },
    }
    intent.main_backend._registry.connection = AsyncMock(return_value=connection)
    request = {
        "contextId": "c",
        "parts": [{"text": "question"}, {"raw": "file-bytes"}],
        "metadata": {"private": "not-for-intent"},
    }
    try:
        await intent.start()

        async def call():
            await intent.main_backend.send_message("a", request, operation_id="message")

        await intent.main_operation(
            "send_message", {"agent": "a", "message": request}, call, operation_id="message"
        )
        observed = intent.snapshot()["main_operations"][-1]
        assert observed["request"]["context_id"] == "c"
        assert observed["request"]["text_preview"] == "question"
        assert observed["result"] == {
            "kind": "message",
            "context_id": "c",
            "text_preview": "Here is the answer",
        }
        assert "file-bytes" not in json.dumps(observed)
        assert "not-for-intent" not in json.dumps(observed)
        assert "opaque" not in json.dumps(observed)
        assert not intent.snapshot()["yielded_contexts"]
    finally:
        await close(intent)


async def test_main_failed_or_unconfirmed_call_is_not_observed_as_accepted():
    intent, _ = engine()
    connection = AsyncMock()
    connection.command.side_effect = TimeoutError()
    intent.main_backend._registry.connection = AsyncMock(return_value=connection)
    try:
        await intent.start()

        async def call():
            with pytest.raises(TimeoutError):
                await intent.main_backend.send_message("a", "create work", operation_id="error")

        await intent.main_operation(
            "send_message", {"agent": "a", "message": "create work"}, call, operation_id="error"
        )
        observed = intent.snapshot()["main_operations"][-1]
        assert observed["status"] == "error"
        assert observed["error_type"] == "TimeoutError"
        assert "result" not in observed
        await intent.main_operation(
            "send_message", {"agent": "a"}, AsyncMock(), operation_id="invalid"
        )
        observed = intent.snapshot()["main_operations"][-1]
        assert observed["status"] == "unconfirmed"
        assert "result" not in observed
    finally:
        await close(intent)


async def test_main_observations_are_bounded_and_do_not_exceed_input_budget():
    intent, _ = engine(yield_context=False)
    intent.config.max_input_chars = 4000
    try:
        for index in range(20):
            await intent.begin_main_operation(
                "send_message", {"agent": "a", "message": "x" * 10000}, operation_id=str(index)
            )
        assert len(intent._main_operations) == 8
        snapshot = intent.snapshot()
        assert snapshot["main_operations"][-1]["operation_id"] == "19"
        assert snapshot["omitted_main_operations"] > 0
        assert len(json.dumps(snapshot, ensure_ascii=False)) <= 4000
        assert len(intent._main_operations[-1]["request"]["text_preview"]) == 1500
    finally:
        await close(intent)


async def test_unconfirmed_structured_message_dedupes_snake_case_message_id():
    intent, _ = engine()
    calls: list[dict] = []

    async def fail_send(agent: str, message, **kwargs):
        calls.append({"agent": agent, "message": message, **kwargs})
        raise SendMessageTimeoutError("orig-1")

    intent.backend.send_message = fail_send
    try:
        await intent._operate(
            Operation(
                method="send_message",
                agent="a",
                params=OperationParams(
                    message={"message_id": "m-1", "parts": [{"text": "prepare bayes"}]}
                ),
            )
        )
        await intent._operate(
            Operation(
                method="send_message",
                agent="a",
                params=OperationParams(
                    message={"message_id": "m-2", "parts": [{"text": "prepare bayes"}]}
                ),
            )
        )
        assert len(calls) == 1
    finally:
        await close(intent)


@pytest.mark.parametrize("yield_context", [True, False])
def test_english_intent_prompts(yield_context: bool) -> None:
    from voice_intent.prompt import compact_prompt, handoff_prompt, intent_prompt

    guides = Path(__file__).resolve().parents[2] / "src/voice_intent/guidance"
    config = IntentConfig(
        yield_context_on_main_use=yield_context,
        agent_guidance={
            "work": AgentGuidance(
                preparation=[guides / "work-preparation.md", guides / "live-slides.md"],
                handoff=[guides / "work-handoff.md"],
            )
        },
    )
    for prompt in (handoff_prompt, intent_prompt):
        english = prompt(config, language="en")
        assert "context_id" in english and re.search(r"[\u4e00-\u9fff]", english) is None
        assert prompt(config) == prompt(config, language="zh")
    assert re.search(r"[\u4e00-\u9fff]", compact_prompt(language="en")) is None
    assert compact_prompt() == compact_prompt(language="zh")


async def test_unknown_agent_display_name_is_rejected_deterministically_and_retried_immediately():
    snapshots = []

    async def decide(snapshot):
        snapshots.append(snapshot)
        if len(snapshots) == 1:
            return Decision(
                operations=[operation(agent="Interax Work", message="Prepare material")]
            )
        if len(snapshots) == 2:
            return Decision(operations=[operation(agent="interax", message="Prepare material")])
        return Decision()

    intent, connection = engine(decide, interval=30)
    intent.backend.describe = AsyncMock(return_value=[{"agent": "interax", "name": "Interax Work"}])
    try:
        await intent.start()
        intent.turn("user", "Prepare something")
        await settle(lambda: ("interax", "c", "t") in intent.work)
        assert len(snapshots) >= 2
        assert snapshots[1]["work"] == []
        (error,) = snapshots[1]["operation_errors"]
        assert error["agent"] == "Interax Work"
        assert "interax" in error["error"]
        assert "Valid agent keys: interax" in error["error"]
        assert ("Interax Work", "", "") not in intent.work
        assert not any(entry.get("uncertain") for entry in intent.work.values())
        connection.command.assert_awaited_once()
        assert intent.work[("interax", "c", "t")]["uncertain"] is False
    finally:
        await close(intent)


async def test_backend_local_validation_error_does_not_mark_work_uncertain():
    intent, _ = engine()
    intent.backend._registry.connection = AsyncMock(
        side_effect=ValueError("Unknown agent: Interax Work")
    )
    try:
        await intent.start()
        with pytest.raises(ValueError, match="Unknown agent: Interax Work"):
            await intent._operate(operation(agent="Interax Work", message="Prepare material"))
        assert intent.work == {}
    finally:
        await close(intent)


def _html_artifact(artifact_id: str, version: int, pages: list[dict[str, str]]) -> dict:
    from interax_voice.backend.renderable_html import HTML_EXTENSION

    return {
        "artifactId": artifact_id,
        "extensions": [HTML_EXTENSION],
        "parts": [
            {
                "mediaType": "application/json",
                "data": {
                    "htmlId": "deck",
                    "htmlVersion": version,
                    "pages": pages,
                },
            }
        ],
    }


async def test_working_task_first_usable_artifact_wakes_immediately_and_debounces_followup_chunks():
    snapshots = []

    async def decide(snapshot):
        snapshots.append(snapshot)
        if len(snapshots) == 1:
            return Decision(operations=[operation(message="Start streaming work")])
        return Decision()

    intent, connection = engine(decide, interval=30)
    initial = {
        "id": "t",
        "contextId": "c",
        "status": {"state": "working"},
        "artifacts": [_html_artifact("board", 1, [])],
    }
    connection.command.return_value = {"kind": "task", "task": initial}
    try:
        await intent.start()
        intent.turn("user", "Prepare pages")
        await settle(lambda: ("a", "c", "t") in intent.work)
        await asyncio.sleep(0.05)
        # Empty collection must not wake early before usable content exists.
        assert len(snapshots) == 1

        first_page = {
            **initial,
            "artifacts": [
                _html_artifact("board", 2, [{"id": "p1", "title": "Intro", "html": "<h1>1</h1>"}])
            ],
        }
        await intent.backend._update_task("a", first_page)
        await settle(lambda: len(snapshots) == 2)
        assert snapshots[1]["work"][0]["reference"]["artifacts"]["board"][0]["pages"] == [
            {"id": "p1", "title": "Intro"}
        ]

        second_page = {
            **initial,
            "artifacts": [
                _html_artifact(
                    "board",
                    3,
                    [
                        {"id": "p1", "title": "Intro", "html": "<h1>1</h1>"},
                        {"id": "p2", "title": "Details", "html": "<h1>2</h1>"},
                    ],
                )
            ],
        }
        await intent.backend._update_task("a", second_page)
        await settle(
            lambda: (
                len(intent.work[("a", "c", "t")]["reference"]["artifacts"]["board"][0]["pages"])
                == 2
            )
        )
        await asyncio.sleep(0.08)
        # Follow-up chunks on the already-woken artifact stay debounced by min_interval_s.
        assert len(snapshots) == 2
    finally:
        await close(intent)


@pytest.mark.parametrize("kind", ["html", "text_parts", "structured_progress"])
async def test_working_prefix_report_succeeds_across_monotonic_artifact_append(kind):
    in_flight = asyncio.Event()
    resumed = asyncio.Event()
    reporter = AsyncMock()
    prefix_report = Report(
        agent="a",
        context_id="c",
        task_id="t",
        text="First item ready",
        artifact_ids=["content"],
    )

    async def decide(snapshot):
        if snapshot["work"] and snapshot["work"][0]["last_report"] is None:
            in_flight.set()
            await resumed.wait()
            return Decision(memo="Reported first item", reports=[prefix_report])
        return Decision()

    intent, _ = engine(decide, interval=30)
    intent.set_reporter(reporter)
    try:
        intent.backend.track_context("a", "c")
        await intent.start()
        if kind == "html":
            first = {
                "id": "t",
                "contextId": "c",
                "status": {"state": "working"},
                "artifacts": [
                    _html_artifact(
                        "content",
                        1,
                        [{"id": "p1", "title": "Intro", "html": "<h1>Intro</h1>"}],
                    )
                ],
            }
            appended = {
                "id": "t",
                "contextId": "c",
                "status": {"state": "working"},
                "artifacts": [
                    _html_artifact(
                        "content",
                        2,
                        [
                            {"id": "p1", "title": "Intro", "html": "<h1>Intro</h1>"},
                            {"id": "p2", "title": "Next", "html": "<h1>Next</h1>"},
                        ],
                    )
                ],
            }
        elif kind == "text_parts":
            first = {
                "id": "t",
                "contextId": "c",
                "status": {"state": "working"},
                "artifacts": [{"artifactId": "content", "parts": [{"text": "part 1"}]}],
            }
            appended = {
                "id": "t",
                "contextId": "c",
                "status": {"state": "working"},
                "artifacts": [
                    {
                        "artifactId": "content",
                        "parts": [{"text": "part 1"}, {"text": "part 2"}],
                    }
                ],
            }
        else:
            first = {
                "id": "t",
                "contextId": "c",
                "status": {"state": "working"},
                "artifacts": [
                    {
                        "artifactId": "content",
                        "parts": [
                            {
                                "mediaType": "application/json",
                                "data": {"items": ["a"], "steps": 2, "complete": False},
                            }
                        ],
                    }
                ],
            }
            appended = {
                "id": "t",
                "contextId": "c",
                "status": {"state": "working"},
                "artifacts": [
                    {
                        "artifactId": "content",
                        "parts": [
                            {
                                "mediaType": "application/json",
                                "data": {"items": ["a", "b"], "steps": 4, "complete": True},
                            }
                        ],
                    }
                ],
            }

        await intent.backend._update_task("a", first)
        await asyncio.wait_for(in_flight.wait(), timeout=2)
        initial_revision = intent.work[("a", "c", "t")]["revision"]
        await intent.backend._update_task("a", appended)
        await settle(lambda: intent.work[("a", "c", "t")]["revision"] > initial_revision)
        resumed.set()
        await settle(lambda: reporter.await_count == 1)
        assert intent.work[("a", "c", "t")]["last_report"]["text"] == "First item ready"
        assert not intent.work[("a", "c", "t")].get("report_pending")
        assert intent.memo == "Reported first item"
    finally:
        resumed.set()
        await close(intent)


@pytest.mark.parametrize("change", ["mutated", "deleted", "removed_artifact", "canceled"])
async def test_working_report_is_rejected_when_referenced_content_changes_or_task_cancels(change):
    intent, _ = engine()
    reporter = AsyncMock()
    intent.set_reporter(reporter)
    try:
        intent.backend.track_context("a", "c")
        await intent.start()
        initial = {
            "id": "t",
            "contextId": "c",
            "status": {"state": "working"},
            "artifacts": [
                _html_artifact(
                    "content",
                    1,
                    [
                        {"id": "p1", "title": "Intro", "html": "<h1>Intro</h1>"},
                        {"id": "p2", "title": "Body", "html": "<h1>Body</h1>"},
                    ],
                )
            ],
        }
        await intent.backend._update_task("a", initial)
        await intent._timeline.flush()
        assert intent._subscription is not None
        await intent._subscription.flush()
        snapshot = intent.snapshot()

        if change == "mutated":
            updated = {
                **initial,
                "artifacts": [
                    _html_artifact(
                        "content",
                        2,
                        [
                            {"id": "p1", "title": "Intro Revised", "html": "<h1>New</h1>"},
                            {"id": "p2", "title": "Body", "html": "<h1>Body</h1>"},
                        ],
                    )
                ],
            }
        elif change == "deleted":
            updated = {
                **initial,
                "artifacts": [
                    _html_artifact(
                        "content",
                        2,
                        [{"id": "p1", "title": "Intro", "html": "<h1>Intro</h1>"}],
                    )
                ],
            }
        elif change == "removed_artifact":
            updated = {**initial, "artifacts": []}
        else:
            updated = {**initial, "status": {"state": "canceled"}}

        await intent.backend._update_task("a", updated)
        await intent._timeline.flush()
        await intent._subscription.flush()

        delivered = await intent._report(
            Report(
                agent="a",
                context_id="c",
                task_id="t",
                text="Pages ready",
                artifact_ids=["content"],
            ),
            snapshot,
        )
        assert delivered is False
        reporter.assert_not_awaited()
        assert intent.work[("a", "c", "t")].get("report_pending") is True
    finally:
        await close(intent)


def test_is_monotonic_append_handles_integer_floats_and_rejects_invalid_numbers():
    from voice_intent.engine import _is_monotonic_append

    def pair(old_ver: object, new_ver: object) -> bool:
        return _is_monotonic_append(
            {"htmlVersion": old_ver, "pages": ["a"]},
            {"htmlVersion": new_ver, "pages": ["a", "b"]},
        )

    assert pair(1.0, 2.0)
    assert pair(1, 2.0)
    assert pair(1.0, 2)
    assert not pair(2.0, 1.0)
    assert not pair(1.0, 1.5)
    assert not pair(2.0, 1.5)
    assert not pair(1.0, True)
    assert not pair(False, True)
    assert not pair(1.0, float("nan"))
    assert not pair(1.0, float("inf"))
    assert not pair(float("inf"), float("inf"))


async def test_working_prefix_report_succeeds_across_real_protobuf_html_artifact_roundtrip():
    from google.protobuf.json_format import MessageToDict, ParseDict

    from a2a_adapters.artifacts import html_artifact

    def roundtrip(version: int, pages: list[dict[str, str]]) -> dict:
        proto = html_artifact("session-proto", "content", pages)
        data = MessageToDict(proto.parts[0].data)
        data["htmlVersion"] = version
        ParseDict(data, proto.parts[0].data)
        result = MessageToDict(proto)
        assert isinstance(result["parts"][0]["data"]["htmlVersion"], float)
        return result

    intent, _ = engine()
    reporter = AsyncMock()
    intent.set_reporter(reporter)
    try:
        intent.backend.track_context("a", "c")
        await intent.start()
        first = {
            "id": "t",
            "contextId": "c",
            "status": {"state": "working"},
            "artifacts": [roundtrip(1, [{"id": "p1", "title": "Intro", "html": "<h1>1</h1>"}])],
        }
        appended = {
            "id": "t",
            "contextId": "c",
            "status": {"state": "working"},
            "artifacts": [
                roundtrip(
                    2,
                    [
                        {"id": "p1", "title": "Intro", "html": "<h1>1</h1>"},
                        {"id": "p2", "title": "Next", "html": "<h1>2</h1>"},
                    ],
                )
            ],
        }
        await intent.backend._update_task("a", first)
        await intent._timeline.flush()
        assert intent._subscription is not None
        await intent._subscription.flush()
        snapshot = intent.snapshot()

        await intent.backend._update_task("a", appended)
        await intent._timeline.flush()
        await intent._subscription.flush()

        delivered = await intent._report(
            Report(
                agent="a",
                context_id="c",
                task_id="t",
                text="First page ready",
                artifact_ids=["content"],
            ),
            snapshot,
        )
        assert delivered is True
        reporter.assert_awaited_once()
    finally:
        await close(intent)


async def test_report_with_display_name_records_error_and_retries_immediately():
    snapshots = []
    reporter = AsyncMock()

    async def decide(snapshot):
        snapshots.append(snapshot)
        if len(snapshots) == 1:
            return Decision(
                memo="Should not commit on bad report",
                reports=[
                    Report(
                        agent="Interax Work",
                        context_id="c",
                        task_id="t",
                        text="Ready",
                    )
                ],
            )
        if len(snapshots) == 2:
            return Decision(
                memo="Delivered after correction",
                reports=[
                    Report(
                        agent="interax",
                        context_id="c",
                        task_id="t",
                        text="Ready",
                    )
                ],
            )
        return Decision()

    intent, _ = engine(decide, interval=30)
    intent.set_reporter(reporter)
    intent.backend.describe = AsyncMock(return_value=[{"agent": "interax", "name": "Interax Work"}])
    try:
        intent.backend.track_context("interax", "c")
        await intent.start()
        await intent.backend._update_task(
            "interax",
            {
                "id": "t",
                "contextId": "c",
                "status": {"state": "completed"},
                "artifacts": [{"artifactId": "answer", "parts": [{"text": "done"}]}],
            },
        )
        await settle(lambda: reporter.await_count == 1)
        assert len(snapshots) == 2
        (error,) = snapshots[1]["operation_errors"]
        assert error["agent"] == "Interax Work"
        assert error["method"] == "report"
        assert "Valid agent keys: interax" in error["error"]
        assert intent.memo == "Delivered after correction"
    finally:
        await close(intent)


async def test_alternating_unknown_agent_errors_trigger_at_most_one_fast_correction_per_state():
    snapshots = []
    wrong_agents = ["Wrong A", "Wrong B", "Wrong A", "Wrong B"]

    async def decide(snapshot):
        idx = len(snapshots)
        snapshots.append(snapshot)
        agent_name = wrong_agents[idx % len(wrong_agents)]
        return Decision(operations=[operation(agent=agent_name, message="Prepare")])

    intent, connection = engine(decide, interval=30)
    intent.backend.describe = AsyncMock(return_value=[{"agent": "interax", "name": "Interax Work"}])
    try:
        await intent.start()
        intent.turn("user", "Prepare topic")
        await settle(lambda: len(snapshots) == 2)
        await asyncio.sleep(0.12)
        # At most one immediate correction for unchanged external state, even with alternating keys.
        assert len(snapshots) == 2
        assert snapshots[1]["operation_errors"][0]["agent"] == "Wrong A"
        connection.command.assert_not_awaited()
    finally:
        await close(intent)


async def test_invalid_artifact_does_not_consume_first_usable_wakeup():
    snapshots = []

    async def decide(snapshot):
        snapshots.append(snapshot)
        if len(snapshots) == 1:
            return Decision(operations=[operation(message="Start streaming work")])
        return Decision()

    intent, connection = engine(decide, interval=30)
    invalid_html = {
        "artifactId": "board",
        "extensions": ["urn:interax:a2a:renderable-html:v1"],
        "parts": [{"mediaType": "application/json", "data": {"htmlId": "", "htmlVersion": 0}}],
    }
    initial = {
        "id": "t",
        "contextId": "c",
        "status": {"state": "working"},
        "artifacts": [invalid_html],
    }
    connection.command.return_value = {"kind": "task", "task": initial}
    try:
        await intent.start()
        intent.turn("user", "Prepare pages")
        await settle(lambda: ("a", "c", "t") in intent.work)
        await asyncio.sleep(0.08)
        # Invalid artifact must not wake immediately or consume the first-usable slot.
        assert len(snapshots) == 1
        assert "board" not in intent._woken_artifacts.get(("a", "c", "t"), set())

        valid_page = {
            **initial,
            "artifacts": [
                _html_artifact("board", 1, [{"id": "p1", "title": "Intro", "html": "<h1>1</h1>"}])
            ],
        }
        await intent.backend._update_task("a", valid_page)
        await settle(lambda: len(snapshots) == 2)
        assert "board" in intent._woken_artifacts[("a", "c", "t")]
    finally:
        await close(intent)


async def test_invalid_string_sentinel_artifact_does_not_consume_first_usable_wakeup():
    from voice_intent.engine import _value_has_usable_content

    assert not _value_has_usable_content("invalid")
    assert not _value_has_usable_content("  INVALID  ")
    assert not _value_has_usable_content(["invalid"])
    assert not _value_has_usable_content(["  Invalid ", ""])
    assert _value_has_usable_content(["invalid", "usable"])

    snapshots = []

    async def decide(snapshot):
        snapshots.append(snapshot)
        if len(snapshots) == 1:
            return Decision(operations=[operation(message="Start streaming work")])
        return Decision()

    def custom_reference(artifact: dict) -> list | None:
        if "urn:example:custom:v1" not in artifact.get("extensions", []):
            return None
        parts = artifact.get("parts", [])
        data = parts[0].get("data", {}) if parts else {}
        return ["invalid"] if not data.get("ok") else [{"summary": data["summary"]}]

    intent, connection = engine(decide, interval=30)
    intent.artifact_reference = custom_reference
    invalid_custom = {
        "artifactId": "custom",
        "extensions": ["urn:example:custom:v1"],
        "parts": [{"mediaType": "application/json", "data": {"ok": False}}],
    }
    initial = {
        "id": "t",
        "contextId": "c",
        "status": {"state": "working"},
        "artifacts": [invalid_custom],
    }
    connection.command.return_value = {"kind": "task", "task": initial}
    try:
        await intent.start()
        intent.turn("user", "Prepare custom output")
        await settle(lambda: ("a", "c", "t") in intent.work)
        await asyncio.sleep(0.08)
        assert len(snapshots) == 1
        assert "custom" not in intent._woken_artifacts.get(("a", "c", "t"), set())

        valid_custom = {
            **initial,
            "artifacts": [
                {
                    "artifactId": "custom",
                    "extensions": ["urn:example:custom:v1"],
                    "parts": [
                        {"mediaType": "application/json", "data": {"ok": True, "summary": "ready"}}
                    ],
                }
            ],
        }
        await intent.backend._update_task("a", valid_custom)
        await settle(lambda: len(snapshots) == 2)
        assert "custom" in intent._woken_artifacts[("a", "c", "t")]
    finally:
        await close(intent)


@pytest.mark.asyncio
async def test_stale_skipped_submission_does_not_commit_memo_and_retriggers():
    """Skipping a new send_message on a concurrent user turn must not persist a submitted memo."""
    snapshots: list[dict] = []
    first_deciding = asyncio.Event()
    release_first = asyncio.Event()

    async def decide(snapshot):
        snapshots.append(snapshot)
        if len(snapshots) == 1:
            first_deciding.set()
            await release_first.wait()
            return Decision(
                operations=[operation(message="Prepare topic")],
                memo="Submitted topic preparation",
            )
        assert snapshot["memo"] != "Submitted topic preparation"
        if len(snapshots) == 2:
            return Decision(
                operations=[operation(message="Prepare refined topic")],
                memo="Submitted refined topic",
            )
        return Decision(memo=snapshot["memo"])

    intent, connection = engine(decide, interval=0.02)
    connection.command.return_value = {
        "kind": "task",
        "task": {"id": "t2", "contextId": "c2", "status": {"state": "working"}},
    }
    try:
        await intent.start()
        intent.turn("user", "Help me review topic A")
        await first_deciding.wait()
        # Concurrent user turn increments submission_revision while first decision is in flight.
        intent.turn("user", "Actually focus on subtopic A1")
        release_first.set()
        await settle(lambda: ("a", "c2", "t2") in intent.work)
        assert len(snapshots) >= 2
        assert snapshots[1]["memo"] == ""
        assert intent.memo == "Submitted refined topic"
        assert connection.command.call_count == 1
    finally:
        await close(intent)


async def test_partial_decision_deduplicates_after_unrelated_main_submission():
    retry = asyncio.Event()
    checked_retry = asyncio.Event()
    decisions = 0

    async def decide(snapshot):
        nonlocal decisions
        if any(t["content"] == "Repeat A" for t in snapshot["dialogue"]):
            if snapshot["memo"] == "repeat submitted":
                return Decision(memo="repeat submitted")
            return Decision(operations=[operation(message="A")], memo="repeat submitted")
        decisions += 1
        if decisions == 2:
            await retry.wait()
        if decisions >= 4:
            checked_retry.set()
            return Decision()
        return Decision(
            operations=[operation(message="A"), operation(agent="unknown", message="B")],
            memo="both submitted",
        )

    intent, conn = engine(decide, interval=0.04)
    conn.command.side_effect = [
        {"kind": "task", "task": task("ta", "ca")},
        {"kind": "task", "task": task("ta2", "ca2")},
    ]
    try:
        await intent.start()
        intent.turn("user", "Run A and B")
        await settle(lambda: bool(intent.snapshot().get("operation_errors")))
        await intent.begin_main_operation(
            "send_message", {"agent": "a", "context_id": "unrelated", "message": "Other work"}
        )
        retry.set()
        await asyncio.wait_for(checked_retry.wait(), timeout=2)
        assert conn.command.await_count == 1

        intent.turn("user", "Repeat A")
        await settle(lambda: intent.memo == "repeat submitted")
        assert conn.command.await_count == 2
    finally:
        await close(intent)


@pytest.mark.asyncio
async def test_handed_off_uncertain_and_partial_decision_deduplication():
    """Handed-off skips and uncertain failures must not commit memo; partial retries deduplicate."""

    # 1. Handed-off task skip does not commit "Submitted" memo.
    async def decide_handed(_snapshot):
        return Decision(
            operations=[operation(context_id="c-main", task_id="t-main", message="Continue")],
            memo="Submitted handed-off update",
        )

    intent_h, conn_h = engine(decide_handed, interval=0.02)
    intent_h._handed_tasks.add(("a", "t-main"))
    try:
        await intent_h.start()
        intent_h.turn("user", "Keep going")
        await asyncio.sleep(0.08)
        assert conn_h.command.call_count == 0
        assert intent_h.memo == ""
    finally:
        await close(intent_h)

    # 2. Backend connection failure marks uncertain and does not commit "Submitted" memo.
    async def decide_err(_snapshot):
        return Decision(
            operations=[operation(message="Prepare uncertain task")],
            memo="Submitted despite connection error",
        )

    intent_e, conn_e = engine(decide_err, interval=0.02)
    conn_e.command.side_effect = RuntimeError("backend unreachable")
    try:
        await intent_e.start()
        intent_e.turn("user", "Prepare something")
        await settle(lambda: any(w.get("uncertain") for w in intent_e.work.values()))
        assert intent_e.memo == ""
    finally:
        await close(intent_e)

    # 3. Partial decision (A succeeds, B fails validation) deduplicates A if retried next turn.
    calls = 0

    async def decide_partial(_snapshot):
        nonlocal calls
        calls += 1
        if calls == 1:
            return Decision(
                operations=[
                    operation(message="Valid job A"),
                    operation(agent="nonexistent", message="Invalid job B"),
                ],
                memo="Submitted both A and B",
            )
        return Decision(
            operations=[
                operation(message="Valid job A"),
                operation(message="Valid job B"),
            ],
            memo="Submitted A and repaired B",
        )

    intent_p, conn_p = engine(decide_partial, interval=0.02)
    seq = iter(
        [
            {
                "kind": "task",
                "task": {"id": "ta", "contextId": "ca", "status": {"state": "working"}},
            },
            {
                "kind": "task",
                "task": {"id": "tb", "contextId": "cb", "status": {"state": "working"}},
            },
        ]
    )
    conn_p.command.side_effect = lambda *_a, **_kw: next(seq)
    try:
        await intent_p.start()
        intent_p.turn("user", "Run two jobs")
        await settle(lambda: intent_p.memo == "Submitted A and repaired B")
        # Job A was deduplicated on retry: total backend send_message calls must be 2, not 3.
        assert conn_p.command.call_count == 2
        assert ("a", "ca", "ta") in intent_p.work
        assert ("a", "cb", "tb") in intent_p.work
    finally:
        await close(intent_p)

    # 4. New user turn clears partial dedup so an explicit repeat of A is sent to backend.
    async def decide_repeat(snapshot):
        has_repeat = any("again" in t.get("content", "") for t in snapshot.get("dialogue", []))
        if not has_repeat:
            return Decision(
                operations=[
                    operation(message="Repeat job A"),
                    operation(agent="nonexistent", message="Bad B"),
                ],
                memo="first attempt",
            )
        return Decision(
            operations=[operation(message="Repeat job A")],
            memo="second submitted",
        )

    intent_r, conn_r = engine(decide_repeat, interval=0.02)
    r_seq = iter(
        [
            {
                "kind": "task",
                "task": {"id": "tr1", "contextId": "cr1", "status": {"state": "working"}},
            },
            {
                "kind": "task",
                "task": {"id": "tr2", "contextId": "cr2", "status": {"state": "working"}},
            },
        ]
    )
    conn_r.command.side_effect = lambda *_a, **_kw: next(r_seq)
    try:
        await intent_r.start()
        intent_r.turn("user", "Run job A once")
        await settle(lambda: ("a", "cr1", "tr1") in intent_r.work)
        await asyncio.sleep(0.05)
        assert conn_r.command.call_count == 1
        intent_r.turn("user", "Please run job A again")
        await settle(lambda: intent_r.memo == "second submitted")
        assert conn_r.command.call_count == 2
    finally:
        await close(intent_r)

    # 5. Undelivered report in same turn keeps dedup so retrying report+A sends A only once.
    rep_calls = 0

    async def decide_report_retry(_snapshot: dict[str, object]) -> Decision:
        nonlocal rep_calls
        rep_calls += 1
        if rep_calls == 1:
            intent_u.turn("assistant", "好，我来处理一下。")
            return Decision(
                operations=[operation(message="Submit with missing report")],
                reports=[
                    Report(
                        agent="nonexistent",
                        context_id="cx",
                        task_id="tx",
                        text="bad agent report",
                    )
                ],
                memo="should not commit yet",
            )
        return Decision(
            operations=[operation(message="Submit with missing report")],
            memo="clean retry committed",
        )

    intent_u, conn_u = engine(decide_report_retry, interval=0.02)
    conn_u.command.return_value = {
        "kind": "task",
        "task": {"id": "tu1", "contextId": "cu1", "status": {"state": "working"}},
    }
    try:
        await intent_u.start()
        intent_u.turn("user", "Submit and report")
        await settle(lambda: intent_u.memo == "clean retry committed")
        assert conn_u.command.call_count == 1
    finally:
        await close(intent_u)
