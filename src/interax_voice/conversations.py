"""Saved conversations: one JSON record per conversation, written after every finished turn."""

import asyncio
import copy
import json
import os
import re
import threading
import uuid
from _thread import LockType
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from weakref import WeakValueDictionary

from loguru import logger
from pipecat.processors.aggregators.llm_context import LLMContextMessage
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    UserTurnStoppedMessage,
)
from pipecat.processors.frame_processor import FrameProcessor
from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError

from interax_voice.jobs import Job, JobStore

CONVERSATION_ID = re.compile(r"[0-9a-f]{32}")
# The title is the start of the first user utterance.
TITLE_CHARS = 24
_SAVE_LOCKS: WeakValueDictionary[Path, LockType] = WeakValueDictionary()
_SAVE_LOCKS_GUARD = threading.Lock()


class Turn(BaseModel):
    """One turn: what the user said, what the bot said aloud, or an accepted delegation.

    A delegation stores its goal in ``text`` and its A2A arguments and result separately.
    ``request_id`` preserves the identity in historical native-service records.
    """

    role: Literal["user", "assistant", "delegation"]
    text: str
    request_id: str | None = None
    a2a_arguments: dict[str, str] | None = None
    a2a_result: dict[str, Any] | None = None


class Conversation(BaseModel):
    id: str
    # The visitor who started it, where the deployment keeps visitors apart.
    owner: str | None = None
    title: str = ""
    created_at: str
    updated_at: str
    # Preserved when reading and saving historical native-service conversations.
    interax_session_id: str | None = None
    turns: list[Turn] = []
    jobs: list[Job] = []
    application_state: dict[str, JsonValue] = {}


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def new_conversation(conversation_id: str | None = None) -> Conversation:
    now = now_iso()
    return Conversation(id=conversation_id or uuid.uuid4().hex, created_at=now, updated_at=now)


def is_conversation_id(value: str) -> bool:
    return CONVERSATION_ID.fullmatch(value) is not None


class ConversationStore:
    """Conversation records under ``root`` as ``<id>.json``; deleted ones move to ``trash/``.

    Methods do blocking file I/O; async callers run them in a thread.
    """

    def __init__(self, root: Path, *, application_state_aliases: Mapping[str, str] | None = None):
        self.root = root
        self.application_state_aliases = dict(application_state_aliases or {})

    def path(self, conversation_id: str) -> Path:
        if not is_conversation_id(conversation_id):
            raise ValueError(f"Invalid conversation id: {conversation_id!r}")
        return self.root / f"{conversation_id}.json"

    def load(self, conversation_id: str) -> Conversation | None:
        path = self.path(conversation_id)
        if not path.exists():
            return None
        return self._read(path)

    def _read(self, path: Path) -> Conversation:
        contents = path.read_text(encoding="utf-8")
        if not self.application_state_aliases:
            return Conversation.model_validate_json(contents)
        data = TypeAdapter(dict[str, JsonValue]).validate_json(contents)
        if "application_state" not in data:
            data["application_state"] = {
                application: data[old_key]
                for old_key, application in self.application_state_aliases.items()
                if old_key in data
            }
        return Conversation.model_validate(data)

    def save(self, conversation: Conversation) -> None:
        """Write the record atomically: a crash leaves either the old or the new file."""
        path = self.path(conversation.id)
        with _SAVE_LOCKS_GUARD:
            lock = _SAVE_LOCKS.setdefault(path.parent.resolve() / path.name, threading.Lock())
        with lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
            try:
                temporary.write_text(conversation.model_dump_json(indent=1), encoding="utf-8")
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def list_all(self) -> list[Conversation]:
        """Every readable record, most recently updated first; unreadable files are skipped."""
        conversations = []
        for path in self.root.glob("*.json"):
            if not is_conversation_id(path.stem):
                continue
            try:
                conversations.append(self._read(path))
            except (OSError, ValidationError) as error:
                logger.warning(f"Skipping unreadable conversation {path.name}: {error!r}")
        return sorted(conversations, key=lambda c: c.updated_at, reverse=True)

    def delete(self, conversation_id: str) -> bool:
        """Move the record to ``trash/``; False when there is none."""
        path = self.path(conversation_id)
        if not path.exists():
            return False
        trash = self.root / "trash"
        trash.mkdir(exist_ok=True)
        os.replace(path, trash / path.name)
        return True


def seed_messages(turns: list[Turn], max_turns: int) -> list[LLMContextMessage]:
    """LLM messages for the last ``max_turns`` turns, starting at a user turn.

    A2A submissions restore their tool call/result. Native history is retained as reference data.
    """
    recent = turns[-max_turns:] if max_turns > 0 else []
    start = next((i for i, turn in enumerate(recent) if turn.role == "user"), len(recent))
    messages: list[dict[str, Any]] = []
    for index, turn in enumerate(recent[start:]):
        if turn.role != "delegation":
            messages.append({"role": turn.role, "content": turn.text})
            continue
        if turn.a2a_arguments is None or turn.a2a_result is None:
            messages.append(
                {
                    "role": "user",
                    "content": "Historical native delegation (reference only): " + turn.text,
                }
            )
            continue
        call_id = f"seed-{index}"
        function = {
            "name": "send_message",
            "arguments": json.dumps(turn.a2a_arguments, ensure_ascii=False),
        }
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": call_id, "type": "function", "function": function}],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(turn.a2a_result, ensure_ascii=False),
            }
        )
    return cast(list[LLMContextMessage], messages)


class ConversationRecorder:
    """Appends finished turns from the conversation's connections and saves after each.

    The file is first written at the first turn, so a connection that says nothing leaves
    no record. Saves are serialized, so the file always ends with the newest state.
    """

    def __init__(self, store: ConversationStore, conversation: Conversation):
        self.store = store
        self.conversation = conversation
        self.save_lock = asyncio.Lock()
        self.jobs = JobStore(conversation.jobs, save=self.save_jobs)

    def attach(
        self,
        user_aggregator: FrameProcessor,
        assistant_aggregator: FrameProcessor,
        processor: FrameProcessor,
    ) -> None:
        user_aggregator.add_event_handler("on_user_turn_stopped", self.on_user_turn_stopped)
        assistant_aggregator.add_event_handler(
            "on_assistant_turn_stopped", self.on_assistant_turn_stopped
        )
        processor.add_event_handler("on_a2a_message", self.on_a2a_message)

    async def add(self, turn: Turn) -> None:
        conversation = self.conversation
        # Mutate before the first await, so turns keep the order their events fired in.
        if not conversation.title and turn.role == "user":
            conversation.title = turn.text[:TITLE_CHARS]
        conversation.turns.append(turn)
        conversation.updated_at = now_iso()
        await self._save()

    async def save_jobs(self, jobs: list[Job]) -> None:
        """Persist a Jobs mutation through the same lock as conversation turns."""
        await self._save(jobs=jobs)

    async def save_application_state(self, application: str, state: JsonValue) -> None:
        """Persist application progress atomically with the conversation's turns and jobs."""
        await self._save(application_state=(application, state))

    async def _save(
        self,
        *,
        jobs: list[Job] | None = None,
        application_state: tuple[str, JsonValue] | None = None,
    ) -> None:
        async def commit() -> None:
            async with self.save_lock:
                snapshot = self.conversation.model_copy(deep=True)
                if jobs is not None:
                    snapshot.jobs = [job.model_copy(deep=True) for job in jobs]
                if application_state is not None:
                    application, state = application_state
                    snapshot.application_state[application] = copy.deepcopy(state)
                if jobs is not None or application_state is not None:
                    snapshot.updated_at = now_iso()
                await asyncio.to_thread(self.store.save, snapshot)
                if jobs is not None:
                    self.conversation.jobs = snapshot.jobs
                if application_state is not None:
                    self.conversation.application_state = snapshot.application_state
                self.conversation.updated_at = max(
                    self.conversation.updated_at, snapshot.updated_at
                )

        # A canceled waiter cannot release the recorder lock while its thread is still saving.
        saving = asyncio.create_task(commit())
        try:
            await asyncio.shield(saving)
        except asyncio.CancelledError:
            await asyncio.gather(asyncio.shield(saving), return_exceptions=True)
            raise

    async def on_user_turn_stopped(
        self, aggregator: FrameProcessor, strategy: Any, message: UserTurnStoppedMessage
    ) -> None:
        text = (message.content or "").strip()
        if text:
            await self.add(Turn(role="user", text=text))

    async def on_assistant_turn_stopped(
        self, aggregator: FrameProcessor, message: AssistantTurnStoppedMessage
    ) -> None:
        text = message.content.strip()
        if text:
            await self.add(Turn(role="assistant", text=text))

    async def on_a2a_message(
        self, processor: FrameProcessor, arguments: dict[str, str], result: dict[str, Any]
    ) -> None:
        await self.add(
            Turn(
                role="delegation",
                text=arguments["message"],
                a2a_arguments=arguments,
                a2a_result=result,
            )
        )
