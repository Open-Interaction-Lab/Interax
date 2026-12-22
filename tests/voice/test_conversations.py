import pytest

pytest.importorskip("pipecat")

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any, cast

from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameProcessor

from interax_voice.conversations import (
    Conversation,
    ConversationRecorder,
    ConversationStore,
    Turn,
    new_conversation,
    seed_messages,
)

ID_A = "a" * 32
ID_B = "b" * 32


def record(conversation_id: str, updated_at: str, turns: list[Turn] | None = None) -> Conversation:
    return Conversation(
        id=conversation_id,
        title="t",
        created_at="2026-10-30T00:00:00+00:00",
        updated_at=updated_at,
        turns=turns or [],
    )


def test_saved_record_reads_back(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path / "conversations")
    conversation = record(ID_A, "2026-10-30T01:00:00+00:00", [Turn(role="user", text="你好")])
    conversation.interax_session_id = "s1"
    store.save(conversation)

    assert store.load(ID_A) == conversation
    assert store.load(ID_B) is None
    assert [path.name for path in (tmp_path / "conversations").iterdir()] == [f"{ID_A}.json"]


@pytest.mark.parametrize("bad", ["../voice_mem", "A" * 32, "a" * 31, "", f"{ID_A}/x"])
def test_invalid_ids_are_rejected(tmp_path: Path, bad: str) -> None:
    store = ConversationStore(tmp_path)
    with pytest.raises(ValueError, match="Invalid conversation id"):
        store.load(bad)
    with pytest.raises(ValueError, match="Invalid conversation id"):
        store.delete(bad)


def test_list_is_newest_first_and_skips_unreadable_files(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.save(record(ID_A, "2026-10-30T01:00:00+00:00"))
    store.save(record(ID_B, "2026-10-30T02:00:00+00:00"))
    (tmp_path / f"{'c' * 32}.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "notes.json").write_text("{}", encoding="utf-8")

    assert [c.id for c in store.list_all()] == [ID_B, ID_A]
    assert ConversationStore(tmp_path / "missing").list_all() == []


def test_delete_moves_the_record_to_trash(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    store.save(record(ID_A, "2026-10-30T01:00:00+00:00"))

    assert store.delete(ID_A) is True
    assert store.delete(ID_A) is False
    assert store.load(ID_A) is None
    assert store.list_all() == []
    assert (tmp_path / "trash" / f"{ID_A}.json").exists()


def test_seed_starts_at_a_user_turn_within_the_limit() -> None:
    turns = [Turn(role="user" if i % 2 == 0 else "assistant", text=f"turn {i}") for i in range(100)]
    messages = seed_messages(turns, 40)

    assert len(messages) == 40
    assert messages[0] == {"role": "user", "content": "turn 60"}
    assert messages[-1] == {"role": "assistant", "content": "turn 99"}
    # A window that would open on the bot's line drops it.
    assert seed_messages(turns, 3) == [
        {"role": "user", "content": "turn 98"},
        {"role": "assistant", "content": "turn 99"},
    ]
    assert seed_messages(turns, 0) == []
    assert seed_messages([Turn(role="assistant", text="只有播报")], 40) == []


def test_seed_restores_a_delegation_as_a_tool_call_and_its_result() -> None:
    turns = [
        Turn(role="user", text="帮我做两页幻灯片"),
        Turn(
            role="delegation",
            text="做两页幻灯片",
            a2a_arguments={"agent": "a", "message": "做两页幻灯片"},
            a2a_result={"status": "accepted", "agent": "a", "context_id": "ctx", "task_id": "t1"},
        ),
        Turn(role="assistant", text="好的，已经开始做了。"),
    ]
    user, call, result, reply = cast(list[dict[str, Any]], seed_messages(turns, 40))

    assert user == {"role": "user", "content": "帮我做两页幻灯片"}
    assert call["role"] == "assistant" and call["content"] is None
    (tool_call,) = call["tool_calls"]
    assert tool_call["type"] == "function"
    assert tool_call["function"]["name"] == "send_message"
    assert json.loads(tool_call["function"]["arguments"]) == {
        "agent": "a",
        "message": "做两页幻灯片",
    }
    assert result["role"] == "tool" and result["tool_call_id"] == tool_call["id"]
    assert json.loads(result["content"]) == {
        "status": "accepted",
        "agent": "a",
        "context_id": "ctx",
        "task_id": "t1",
    }
    assert reply == {"role": "assistant", "content": "好的，已经开始做了。"}


class EventSource(FrameProcessor):
    """Stands in for an aggregator or the processor: registers and fires one event."""

    def __init__(self, event: str):
        super().__init__()
        self.event = event
        self._register_event_handler(event)

    async def fire(self, *args: Any) -> None:
        await self._call_event_handler(self.event, *args)


async def test_recorder_writes_turns_in_event_order(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    conversation = new_conversation()
    recorder = ConversationRecorder(store, conversation)
    user = EventSource("on_user_turn_stopped")
    assistant = EventSource("on_assistant_turn_stopped")
    processor = EventSource("on_a2a_message")
    recorder.attach(user, assistant, processor)

    await assistant.fire(AssistantTurnStoppedMessage(content="", interrupted=False, timestamp=""))
    await user.fire(None, UserTurnStoppedMessage(content="  ", timestamp=""))
    await asyncio.sleep(0.05)
    assert store.load(conversation.id) is None

    await user.fire(
        None,
        UserTurnStoppedMessage(
            content="帮我做一份很长很长很长很长很长的太阳系幻灯片", timestamp=""
        ),
    )
    await processor.fire(
        {"agent": "a", "message": "做太阳系幻灯片"},
        {"status": "accepted", "agent": "a", "context_id": "ctx", "task_id": "t1"},
    )
    await assistant.fire(
        AssistantTurnStoppedMessage(content="好的，开始做了。", interrupted=False, timestamp="")
    )
    for source in (user, processor, assistant):
        await source.cleanup()

    saved = store.load(conversation.id)
    assert saved is not None
    assert saved.turns == [
        Turn(role="user", text="帮我做一份很长很长很长很长很长的太阳系幻灯片"),
        Turn(
            role="delegation",
            text="做太阳系幻灯片",
            a2a_arguments={"agent": "a", "message": "做太阳系幻灯片"},
            a2a_result={"status": "accepted", "agent": "a", "context_id": "ctx", "task_id": "t1"},
        ),
        Turn(role="assistant", text="好的，开始做了。"),
    ]
    assert saved.title == "帮我做一份很长很长很长很长很长的太阳系幻灯片"[:24]
    assert saved.interax_session_id is None
    assert saved.updated_at >= saved.created_at


async def test_concurrent_saves_leave_the_newest_state(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    recorder = ConversationRecorder(store, new_conversation())

    await asyncio.gather(*(recorder.add(Turn(role="user", text=str(i))) for i in range(20)))

    saved = store.load(recorder.conversation.id)
    assert saved is not None
    assert [turn.text for turn in saved.turns] == [str(i) for i in range(20)]
    assert not list(tmp_path.glob("*.tmp"))


async def test_cancelled_save_cannot_overwrite_the_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    recorder = ConversationRecorder(store, new_conversation())
    first_replace = asyncio.Event()
    release = threading.Event()
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    replace = os.replace

    def pause_first_replace(source: Path, destination: Path) -> None:
        value = json.loads(Path(source).read_text())
        if len(value["turns"]) == 1:
            loop.call_soon_threadsafe(first_replace.set)
            assert release.wait(2)
            try:
                replace(source, destination)
            finally:
                loop.call_soon_threadsafe(finished.set)
        else:
            replace(source, destination)

    monkeypatch.setattr(os, "replace", pause_first_replace)
    first = asyncio.create_task(recorder.add(Turn(role="user", text="first")))
    await asyncio.wait_for(first_replace.wait(), timeout=2)
    first.cancel()
    second = asyncio.create_task(recorder.add(Turn(role="assistant", text="second")))
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(second), timeout=0.1)
    finally:
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)
    await asyncio.wait_for(finished.wait(), timeout=2)
    with pytest.raises(asyncio.CancelledError):
        await first
    await second

    saved = store.load(recorder.conversation.id)
    assert saved is not None
    assert [turn.text for turn in saved.turns] == ["first", "second"]
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_atomic_replace_cleans_up_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ConversationStore(tmp_path)
    previous = new_conversation()
    store.save(previous)

    def fail_replace(source: Path, destination: Path) -> None:
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="replace failed"):
        store.save(previous.model_copy(update={"title": "new title"}))

    assert store.load(previous.id) == previous
    assert list(tmp_path.iterdir()) == [store.path(previous.id)]


def test_historical_state_migrates_to_configured_application_namespace(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, application_state_aliases={"old": "custom"})
    data = new_conversation().model_dump()
    data.pop("application_state")
    store.path(data["id"]).write_text(json.dumps({**data, "old": {"page": 2, "step": 3}}))

    migrated = store.load(data["id"])
    assert migrated is not None
    assert migrated.application_state == {"custom": {"page": 2, "step": 3}}
    assert store.list_all() == [migrated]
    assert "old" not in migrated.model_dump()


def test_explicit_application_state_takes_precedence_over_legacy_state(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path, application_state_aliases={"old": "custom"})
    data = new_conversation().model_dump()
    data["application_state"] = {"custom": {"page": 4}}
    store.path(data["id"]).write_text(json.dumps({**data, "old": {"page": 2}}))

    saved = store.load(data["id"])
    assert saved is not None
    assert saved.application_state == {"custom": {"page": 4}}


async def test_application_progress_and_turns_save_together(tmp_path: Path) -> None:
    store = ConversationStore(tmp_path)
    recorder = ConversationRecorder(store, new_conversation())

    await asyncio.gather(
        recorder.save_application_state("live-lecture", {"page": 2}),
        recorder.add(Turn(role="user", text="continue")),
        recorder.save_application_state("other", {"ready": True}),
    )

    saved = store.load(recorder.conversation.id)
    assert saved is not None
    assert saved.application_state == {"live-lecture": {"page": 2}, "other": {"ready": True}}
    assert saved.turns == [Turn(role="user", text="continue")]
    assert not list(tmp_path.glob("*.tmp"))


async def test_shared_recorder_jobs_do_not_overwrite_across_concurrent_connections(
    tmp_path: Path,
) -> None:
    store = ConversationStore(tmp_path)
    recorder = ConversationRecorder(store, new_conversation())
    seen_a: list[str] = []
    seen_b: list[str] = []

    async def on_a(job) -> None:
        seen_a.append(job.title)

    async def on_b(job) -> None:
        seen_b.append(job.title)

    unsub_a = recorder.jobs.add_listener(on_a)
    unsub_b = recorder.jobs.add_listener(on_b)
    try:
        await asyncio.gather(
            recorder.jobs.create(title="Job A", goal="First goal"),
            recorder.jobs.create(title="Job B", goal="Second goal"),
        )
    finally:
        unsub_a()
        unsub_b()

    saved = store.load(recorder.conversation.id)
    assert saved is not None
    assert {job.title for job in saved.jobs} == {"Job A", "Job B"}
    assert set(seen_a) == {"Job A", "Job B"}
    assert set(seen_b) == {"Job A", "Job B"}
