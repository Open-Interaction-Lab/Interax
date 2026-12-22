"""Local work, reminder identity, persistence and model tool boundaries."""

from unittest.mock import AsyncMock

import pytest

# The job store is part of the voice frontend, which the plain development install leaves out.
pytest.importorskip("pipecat")

from datetime import UTC, datetime, timedelta

from pydantic import ValidationError

from interax_voice.jobs import JobStore


class Clock:
    def __init__(self):
        self.now = datetime(2026, 11, 9, tzinfo=UTC)

    def __call__(self):
        return self.now


async def test_reminder_reschedule_acknowledge_and_archive_preserve_model_state():
    clock = Clock()
    store = JobStore(clock=clock)
    job = await store.create(title="太阳系", goal="考虑做两页", remind_in_seconds=60)
    assert not store.local_work().notices
    clock.now += timedelta(seconds=60)
    first = store.local_work().notices[0]
    await store.update(job.id, notes="等用户决定")
    assert store.local_work().notices[0].identity == first.identity
    await store.update(job.id, remind_in_seconds=0)
    second = store.local_work().notices[0]
    assert second.identity != first.identity
    await store.acknowledge([first.identity])
    assert store.local_work().notices == [second]
    await store.acknowledge([second.identity])
    assert not store.local_work().notices
    assert store.get(job.id).status == "pending"
    await store.update(job.id, remind_in_seconds=10)
    await store.update(job.id, remind_in_seconds=None)
    clock.now += timedelta(seconds=20)
    assert not store.local_work().notices
    await store.update(job.id, status="archived")
    assert not store.local_work().reference
    assert len(store.summaries()) == 1
    with pytest.raises(ValueError, match="Reopen"):
        await store.update(job.id, remind_in_seconds=0)
    await store.update(job.id, status="active", remind_in_seconds=0)
    assert store.local_work().notices


@pytest.mark.parametrize(
    "fields",
    [
        {"id": "invented"},
        {"references": {"bad": {"agent": "a", "unknown": 1}}},
        {"status": "completed"},
        {"title": " "},
        {"remind_in_seconds": -1},
        {"remind_in_seconds": float("inf")},
        {"remind_in_seconds": True},
        {"goal": None},
    ],
)
async def test_only_valid_model_fields_can_change(fields):
    store = JobStore()
    job = await store.create(title="标题", goal="目标")
    with pytest.raises(ValidationError):
        await store.update(job.id, **fields)
    assert store.get(job.id) == job


async def test_save_failure_does_not_publish_mutation():
    save = AsyncMock()
    publish = AsyncMock()
    store = JobStore(save=save, on_change=publish)
    job = await store.create(title="标题", goal="目标")
    save.side_effect = OSError("disk full")
    with pytest.raises(OSError):
        await store.update(job.id, status="active", remind_in_seconds=0)
    assert store.get(job.id) == job
    publish.assert_awaited_once()


async def test_ui_observes_saved_changes_and_cannot_undo_them():
    save, publish = AsyncMock(), AsyncMock()
    clock = Clock()
    store = JobStore(save=save, on_change=publish, clock=clock)
    job = await store.create(title="讲解", goal="等待确认", remind_in_seconds=0)
    assert publish.call_args.args[0] == save.call_args.args[0][0]
    publish.call_args.args[0].title = "observer mutation"
    assert store.get(job.id).title == "讲解"
    clock.now += timedelta(seconds=1)
    await store.acknowledge([store.local_work().notices[0].identity])
    assert publish.call_args.args[0].remind_at is None
    publish.side_effect = OSError("disconnected")
    await store.update(job.id, status="archived")
    assert store.get(job.id).status == "archived"
    assert save.call_args.args[0][0].status == "archived"


def test_tool_reference_schema_is_self_contained():
    import json

    from interax_voice.jobs.tools import TOOLS

    for tool in TOOLS:
        assert '"$ref"' not in json.dumps(tool.properties)


async def test_multiple_backend_contexts_and_completion_preserve_local_goal():
    store = JobStore()
    job = await store.create(title="讲解", goal="结合幻灯片与研究资料")
    await store.update(
        job.id,
        references={
            agent: {"agent": agent, "context_id": agent + "-context", "task_id": agent + "-task"}
            for agent in ("slides", "research")
        },
    )
    current = store.get(job.id)
    assert len(current.references) == 2
    assert current.goal == job.goal and current.status == "pending"
    current.references.clear()
    assert len(store.get(job.id).references) == 2


async def test_conversation_restores_jobs_and_overdue_reminders(tmp_path):
    from interax_voice.conversations import (
        ConversationRecorder,
        ConversationStore,
        new_conversation,
    )

    clock = Clock()
    disk = ConversationStore(tmp_path)
    conversation = new_conversation()
    recorder = ConversationRecorder(disk, conversation)
    store = JobStore(clock=clock, save=recorder.save_jobs)
    job = await store.create(title="太阳系", goal="两页", remind_in_seconds=60)
    await store.update(
        job.id,
        references={
            "slides": {"agent": "a", "context_id": "c", "task_id": "t"},
        },
    )
    saved = disk.load(conversation.id)
    assert saved is not None
    clock.now += timedelta(seconds=120)
    restored_recorder = ConversationRecorder(disk, saved)
    restored = JobStore(saved.jobs, clock=clock, save=restored_recorder.save_jobs)
    assert restored.get(job.id).references["slides"]["context_id"] == "c"
    assert restored.get(job.id).status == "pending"
    await restored.acknowledge([restored.local_work().notices[0].identity])
    consumed = disk.load(conversation.id)
    assert consumed is not None
    assert not JobStore(consumed.jobs, clock=clock).local_work().notices


async def test_job_tools_return_ids_and_list_archived_records():
    from interax_voice.jobs.tools import JobTools
    from tests.voice.test_interaction import params

    store = JobStore()
    tools = JobTools(store)
    result = AsyncMock()
    await tools.handle(params("create_job", {"title": "太阳系", "goal": "两页"}, result))
    job_id = result.call_args.args[0]["job_id"]
    await tools.handle(params("update_job", {"job_id": job_id, "status": "archived"}, result))
    await tools.handle(params("get_job", {}, result))
    assert result.call_args.args[0]["jobs"][0]["status"] == "archived"
    await tools.handle(params("get_job", {"job_id": job_id}, result))
    assert result.call_args.args[0]["job"]["goal"] == "两页"
    await tools.handle(
        params(
            "update_job",
            {"job_id": job_id, "references": {"slides": {"agent": "a", "task_id": "t"}}},
            result,
        )
    )
    assert result.call_args.args[0]["job"]["references"]["slides"]["task_id"] == "t"
    await tools.close()
