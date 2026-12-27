"""Independent A2A state, coalesced decisions and explicit report delivery."""

import asyncio
import copy
import hashlib
import json
import math
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, cast

from loguru import logger
from openai.types.chat import ChatCompletionUserMessageParam

from a2a_adapters import METADATA_LANGUAGE
from interax_voice.backend.interface import (
    BackendEvent,
    BackendInterface,
    OperationResolved,
    TaskUpdated,
)
from interax_voice.backend.protocol import (
    TERMINAL,
    SendMessageTimeoutError,
    message_ids,
    state_name,
)
from interax_voice.backend.renderable_html import HTML_EXTENSION, model_reference
from interax_voice.backend.state import TaskView
from interax_voice.backend.timeline import NotificationTimeline, TimelineUpdated
from interax_voice.trace import SessionTrace
from voice_intent.config import IntentConfig
from voice_intent.model import Decision, Operation, Report
from voice_intent.prompt import PREPARATION_REPORT_PREFIX, PREPARATION_REPORT_PREFIX_EN

SESSION_CONTEXT_ENTRY_CHARS = 4000
MAX_UNCONFIRMED_SUBMISSIONS = 64

_MONOTONIC_INT_KEYS = frozenset(
    {"version", "revision", "seq", "sequence", "count", "steps", "total", "length", "size"}
)
_MONOTONIC_INT_SUFFIXES = (
    "Version",
    "_version",
    "Count",
    "_count",
    "Revision",
    "_revision",
)
_MONOTONIC_BOOL_KEYS = frozenset(
    {"complete", "completed", "done", "finished", "isComplete", "is_complete"}
)


def _value_has_usable_content(value: Any) -> bool:
    """Return True when an artifact reference carries non-empty usable content."""
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        stripped = value.strip()
        return bool(stripped) and stripped.lower() != "invalid"
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, list):
        return any(_value_has_usable_content(item) for item in value)
    if isinstance(value, dict):
        if not value:
            return False
        status_val = value.get("status")
        sole_val = next(iter(value.values())) if len(value) == 1 else None
        if (
            value.get("valid") is False
            or value.get("invalid") is True
            or (isinstance(status_val, str) and status_val.strip().lower() == "invalid")
            or (isinstance(sole_val, str) and sole_val.strip().lower() == "invalid")
        ):
            return False
        list_values = [item for item in value.values() if isinstance(item, list)]
        if list_values:
            return any(_value_has_usable_content(item) for item in list_values)
        return any(_value_has_usable_content(item) for item in value.values())
    return False


def _usable_artifact_ids(artifacts: Mapping[str, Any]) -> set[str]:
    return {
        artifact_id for artifact_id, value in artifacts.items() if _value_has_usable_content(value)
    }


def _is_monotonic_int_key(key: str) -> bool:
    return key in _MONOTONIC_INT_KEYS or key.endswith(_MONOTONIC_INT_SUFFIXES)


def _as_monotonic_int(value: Any) -> int | None:
    """Return an exact int for finite integer-valued int/float, excluding bool."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _is_monotonic_append(old: Any, new: Any) -> bool:
    """Return True when new preserves old as an unchanged prefix and only appends."""
    if type(old) is not type(new):
        return False
    if old == new:
        return True
    if isinstance(old, list):
        if len(new) < len(old):
            return False
        return all(_is_monotonic_append(prev, curr) for prev, curr in zip(old, new, strict=False))
    if isinstance(old, dict):
        for key, prev in old.items():
            if key not in new:
                return False
            curr = new[key]
            if _is_monotonic_int_key(key) and (
                isinstance(prev, (int, float)) or isinstance(curr, (int, float))
            ):
                prev_int = _as_monotonic_int(prev)
                curr_int = _as_monotonic_int(curr)
                if prev_int is not None and curr_int is not None and curr_int >= prev_int:
                    continue
                return False
            if type(prev) is not type(curr):
                return False
            if prev == curr:
                continue
            if isinstance(prev, bool):
                if key in _MONOTONIC_BOOL_KEYS and not prev and curr:
                    continue
                return False
            if isinstance(prev, (list, dict)):
                if _is_monotonic_append(prev, curr):
                    continue
                return False
            return False
        return True
    return False


def _is_local_validation_error(error: Exception) -> bool:
    """Return True when a backend error failed local argument validation before any request."""
    if not isinstance(error, (ValueError, TypeError)):
        return False
    message = str(error)
    return message.startswith(
        (
            "Unknown agent:",
            "Unknown A2A method:",
            "Context ID must",
            "Conflicting ",
            "Outgoing Message ",
            "Agent requires unsupported extensions",
        )
    ) or message.endswith("credential is not configured")


class VoiceIntent:
    """Own an A2A client and publish selected results into the main conversation.

    The decision callable receives a bounded state snapshot. Network calls and model
    requests never hold a lock needed by the main conversation.
    """

    def __init__(
        self,
        config: IntentConfig,
        *,
        backend: BackendInterface,
        conversation_language: Literal["en", "zh"] = "en",
        main_backend: BackendInterface,
        decide: Callable[[dict[str, Any]], Awaitable[Decision]],
        trace: SessionTrace | None = None,
        configure_agents: Callable[[list[dict[str, Any]]], None] | None = None,
        artifact_reference: Callable[[dict[str, Any]], list[Any] | None] | None = None,
        context_busy: Callable[[str, str], bool] | None = None,
    ):
        self._conversation_language = conversation_language
        self.config, self.backend, self.main_backend = config, backend, main_backend
        self.decide, self.configure_agents = decide, configure_agents
        self.artifact_reference = artifact_reference
        self._context_busy = context_busy
        self.trace = trace or SessionTrace()
        self.turns: deque[dict[str, str]] = deque(maxlen=config.history_turns)
        self._dialogue_revision = 0
        self._submission_revision = 0
        self._user_turn_revision = 0
        self._session_context: dict[str, str] = {}
        self.work: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._views: dict[tuple[str, str, str], TaskView] = {}
        self._woken_artifacts: dict[tuple[str, str, str], set[str]] = {}
        self._handed_tasks: set[tuple[str, str]] = set()
        self._application_busy: set[tuple[str, str]] = set()
        self._protocol_yielded: set[tuple[str, str]] = set()
        self._active_main_tasks: dict[tuple[str, str], set[str]] = {}
        self._pending_main: dict[str, tuple[str, str]] = {}
        self._pending_preparation: dict[tuple[str, str], int] = {}
        self._unconfirmed_submissions: dict[bytes, str] = {}
        self._partial_decision_submissions: set[bytes] = set()
        self._partial_decision_revision: int = -1
        self._uncertain_contexts: set[tuple[str, str]] = set()
        self._main_tasks: dict[tuple[str, str], tuple[str, str]] = {}
        # Recent commands explain what the main model is doing without copying its artifacts.
        self._main_operations: deque[dict[str, Any]] = deque(maxlen=8)
        self.memo = ""
        self._memo_work: tuple[str, str, str, str, str, int | None] | None = None
        self._operation_errors: list[dict[str, str]] = []
        self._fast_correction_state: Any = None
        self._changed = asyncio.Event()
        self._report_due = asyncio.Event()
        self._last_started = float("-inf")
        self._worker: asyncio.Task[None] | None = None
        self._closing = False
        self._timeline = NotificationTimeline(backend)
        self._subscription = None
        self._main_subscription = None
        self._reporter: Callable[[str, ChatCompletionUserMessageParam], Awaitable[None]] | None = (
            None
        )
        self._emit: Callable[[dict[str, Any]], Awaitable[None]] | None = None
        self._agents: list[dict[str, Any]] = []

    def set_reporter(
        self, reporter: Callable[[str, ChatCompletionUserMessageParam], Awaitable[None]]
    ) -> None:
        """Deliver a uniquely identified message without requesting a model response."""
        self._reporter = reporter

    def set_emitter(self, emit: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        """Expose preparation status to diagnostics without publishing task artifacts."""
        self._emit = emit

    @staticmethod
    def _work_version(
        entry: dict[str, Any] | None,
    ) -> tuple[str, str, str, str, str, int | None] | None:
        if entry is None:
            return None
        return (
            entry["agent"],
            entry["context_id"],
            entry["task_id"],
            entry["owner"],
            entry.get("state", ""),
            entry.get("revision"),
        )

    async def _publish(self) -> None:
        if self._emit is None or self._closing:
            return
        latest = next(reversed(self.work.values()), None)
        memo = self.memo if self._work_version(latest) == self._memo_work else ""
        try:
            await self._emit(
                {
                    "type": "voice_intent",
                    "intent": memo,
                    "summary": memo,
                    "preparation": (
                        {
                            **{k: latest[k] for k in ("agent", "context_id", "task_id", "owner")},
                            "state": latest.get("state", ""),
                            "request": "",
                        }
                        if latest
                        else None
                    ),
                    "submission_uncertain": any(w.get("uncertain") for w in self.work.values()),
                }
            )
        except Exception as error:
            logger.warning("Intent diagnostics delivery failed ({})", type(error).__name__)

    async def start(self) -> None:
        if self._worker is not None:
            return
        await self._timeline.start()
        self._subscription = self._timeline.subscribe(self._on_task)
        self._main_subscription = self.main_backend.subscribe(self._on_main_event)
        self._worker = asyncio.create_task(self._run())

    async def _on_main_event(self, event: BackendEvent) -> None:
        """Observe command outcomes and task status without importing main-client artifacts."""
        if isinstance(event, TaskUpdated):
            context_id, task_id = event.task["contextId"], event.task["id"]
            context = (event.agent, context_id)
            state = state_name(event.task)
            if (event.agent, task_id) not in self._main_tasks:
                self._submission_revision += 1
                self._changed.set()
            self._record_main_task(event.agent, context_id, task_id, state)
            for operation in self._main_operations:
                result = operation.get("result", {})
                if operation["agent"] == event.agent and result.get("task_id") == task_id:
                    updated = self._main_result({"kind": "task", "task": event.task})
                    if result != updated:
                        operation["result"] = updated
                        self._changed.set()
            self._handed_tasks.add((event.agent, task_id))
            self._release_context(*context)
        elif isinstance(event, OperationResolved):
            if event.method == "send_message":
                self._submission_revision += 1
                self._changed.set()
            for operation in self._main_operations:
                if (
                    operation["operation_id"] == event.operation_id
                    and operation["agent"] == event.agent
                ):
                    operation["status"] = "error" if event.error_type else "returned"
                    if event.error_type:
                        operation["error_type"] = event.error_type
                    elif event.result is not None:
                        operation["result"] = self._main_result(event.result)
                    self._changed.set()
                    break
            context = self._pending_main.pop(event.operation_id, None)
            if context is not None:
                if event.error_type:
                    self._uncertain_contexts.add(context)
                else:
                    self._uncertain_contexts.discard(context)
                self._release_context(*context)

    def _record_main_task(self, agent: str, context_id: str, task_id: str, state: str) -> None:
        key = (agent, task_id)
        previous = self._main_tasks.get(key)
        if previous is not None and previous[1] in TERMINAL:
            return
        self._main_tasks[key] = (context_id, state)
        context = (agent, context_id)
        if state not in TERMINAL:
            self._active_main_tasks.setdefault(context, set()).add(task_id)
        elif active := self._active_main_tasks.get(context):
            active.discard(task_id)
            if not active:
                del self._active_main_tasks[context]

    @staticmethod
    def _message_preview(message: str | dict[str, Any] | None) -> str:
        """Keep bounded text; file bytes, structured data and metadata stay with the caller."""
        if isinstance(message, str):
            return message[:1500]
        if isinstance(message, dict):
            texts: list[str] = []
            for part in cast(list[object], message.get("parts", [])):
                if isinstance(part, dict):
                    text = cast(dict[str, object], part).get("text")
                    if isinstance(text, str):
                        texts.append(text)
            return "\n".join(texts)[:1500]
        return ""

    def _main_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """Summarize a main-client response or current task status for preparation decisions."""
        kind = result["kind"]
        data = result[kind]
        summary = {"kind": kind, "context_id": data.get("contextId", "")}
        if kind == "task":
            summary.update(task_id=data["id"], state=state_name(data))
            message = data.get("status", {}).get("message")
        else:
            message = data
        summary["text_preview"] = self._message_preview(message)
        return summary

    def notify_context_state(self, agent: str, context_id: str) -> None:
        """Recheck write access after the application changes a context's occupancy."""
        if self._closing:
            return
        self._release_context(agent, context_id)

    def _context_yielded(self, context: tuple[str, str]) -> bool:
        return context in self._application_busy or context in self._protocol_yielded

    def _release_context(self, agent: str, context_id: str) -> None:
        """Reconcile application occupancy and protocol restrictions independently."""
        if not context_id:
            return
        context = (agent, context_id)
        was_yielded = self._context_yielded(context)
        if self._context_busy is not None and self._context_busy(*context):
            self._application_busy.add(context)
        else:
            self._application_busy.discard(context)
        if self.config.yield_context_on_main_use:
            if context in self._active_main_tasks or context in self._pending_main.values():
                self._protocol_yielded.add(context)
            elif (
                context in self._protocol_yielded
                and not self._pending_preparation.get(context, 0)
                and context not in self._uncertain_contexts
                and not any(
                    entry.get("state", "") not in TERMINAL
                    for entry in self.work.values()
                    if entry["agent"] == agent
                    and entry["context_id"] == context_id
                    and entry["task_id"]
                    and self._main_tasks.get((agent, entry["task_id"]), ("", ""))[1] not in TERMINAL
                )
            ):
                self._protocol_yielded.remove(context)
        if was_yielded != self._context_yielded(context):
            self._changed.set()

    def turn(self, role: str, content: str) -> None:
        if not self._closing and content.strip():
            self._dialogue_revision += 1
            if role == "user":
                self._submission_revision += 1
                self._user_turn_revision += 1
                self._partial_decision_submissions.clear()
                self._partial_decision_revision = -1
            self.turns.append(
                {"role": role, "content": content[: self.config.max_input_chars // 4]}
            )
            self._changed.set()

    def generated_response(self, text: str) -> None:
        """Observe generated assistant text without waiting for speech playback."""
        self.turn("assistant", text)

    def observe_output(self, text: str) -> None:
        """Observe application output delivered outside the model's text stream."""
        self.turn("assistant", " ".join(text.split()))

    def set_session_context(self, key: str, text: str | None) -> None:
        """Replace a read-only reference, evicting the oldest keys within the input budget."""
        if self._closing:
            return
        if text is None or not text.strip():
            if self._session_context.pop(key, None) is not None:
                self._changed.set()
            return

        budget = self.config.max_input_chars // 4
        available = budget - len(json.dumps({key: ""}, ensure_ascii=False))
        if available <= 0:
            return
        text = text[: min(SESSION_CONTEXT_ENTRY_CHARS, available)]
        if len(json.dumps(text, ensure_ascii=False)) - 2 > available:
            # JSON escaping can enlarge a value beyond its plain-text length.
            low, high = 0, len(text)
            while low < high:
                middle = (low + high + 1) // 2
                if len(json.dumps(text[:middle], ensure_ascii=False)) - 2 <= available:
                    low = middle
                else:
                    high = middle - 1
            text = text[:low]
        if not text.strip() or self._session_context.get(key) == text:
            return
        self._session_context.pop(key, None)
        self._session_context[key] = text
        while len(json.dumps(self._session_context, ensure_ascii=False)) > budget:
            del self._session_context[next(iter(self._session_context))]
        self._changed.set()

    def _entry(self, agent: str, context_id: str, task_id: str) -> dict[str, Any]:
        key = (agent, context_id, task_id)
        if task_id and (agent, context_id) in self._protocol_yielded:
            self._handed_tasks.add((agent, task_id))
        if key not in self.work:
            self.work[key] = {
                "agent": agent,
                "context_id": context_id,
                "task_id": task_id,
                "owner": "main" if (agent, task_id) in self._handed_tasks else "intent",
                "last_report": None,
            }
        return self.work[key]

    async def _on_task(self, event: TimelineUpdated) -> None:
        task, agent = event.update.task, event.update.agent
        key = (agent, task["contextId"], task["id"])
        entry = self._entry(*key)
        if entry["owner"] == "main":
            entry["state"] = state_name(task)
            if entry["state"] in TERMINAL and (agent, task["id"]) in self._main_tasks:
                self._record_main_task(*key, entry["state"])
            self._release_context(agent, task["contextId"])
            return
        if entry.get("archived"):
            return
        view = self._views.setdefault(key, TaskView())
        if view.task == task:
            return
        previous_state = entry.get("state")
        view.update(copy.deepcopy(task), event.records, event.timeline_id)
        for artifact in task.get("artifacts", []):
            if HTML_EXTENSION in artifact.get("extensions", []):
                view.reference["artifacts"][artifact["artifactId"]] = model_reference(artifact)
            if self.artifact_reference is not None:
                reference = self.artifact_reference(artifact)
                if reference is not None:
                    view.reference["artifacts"][artifact["artifactId"]] = reference
        entry.update(
            {
                "state": state_name(task),
                "reference": copy.deepcopy(view.reference),
                "notifications": copy.deepcopy(list(view.notifications.values())),
                "revision": event.update.revision,
            }
        )
        if entry["state"] == "completed" and previous_state != "completed":
            self._report_due.set()
        elif entry["state"] == "working" and entry["last_report"] is None:
            usable = _usable_artifact_ids(entry["reference"].get("artifacts", {}))
            woken = self._woken_artifacts.setdefault(key, set())
            if usable - woken:
                woken.update(usable)
                self._report_due.set()
        # Current state is sufficient for intent; speech obligations belong to the main client.
        view.pending.clear()
        self.work.pop(key)
        self.work[key] = entry
        self._changed.set()
        await self._publish()

    def snapshot(self) -> dict[str, Any]:
        """Prioritize recent work details and explicitly mark budget omissions."""
        budget = self.config.max_input_chars
        data: dict[str, Any] = {
            "conversation_language": self._conversation_language,
            "dialogue": list(self.turns),
            "dialogue_revision": self._dialogue_revision,
            "memo": self.memo,
            "session_context": dict(self._session_context),
            "work": [],
            "yielded_contexts": [
                {"agent": agent, "context_id": context}
                for agent, context in sorted(self._application_busy | self._protocol_yielded)
            ],
        }
        if self._operation_errors:
            data["operation_errors"] = copy.deepcopy(self._operation_errors)
        # Reserve most of the input for dialogue and Intent's own work. Older commands
        # leave the window first; the memo can retain goals that remain relevant.
        data["main_operations"] = copy.deepcopy(list(self._main_operations))
        for operation in data["main_operations"]:
            for field in ("request", "result"):
                if field in operation:
                    preview = operation[field]["text_preview"]
                    operation[field]["text_preview"] = preview[: budget // 16]
        while len(json.dumps(data["main_operations"], ensure_ascii=False)) > budget // 4:
            data["main_operations"].pop(0)
            data["omitted_main_operations"] = data.get("omitted_main_operations", 0) + 1
        entries = [
            (
                {
                    k: entry[k]
                    for k in ("agent", "context_id", "task_id", "state", "archived", "summary")
                }
                if entry.get("archived")
                else entry
            )
            for entry in self.work.values()
            if entry["owner"] == "intent"
        ]
        for entry in entries:
            data["work"].append(
                {
                    k: copy.deepcopy(entry[k])
                    for k in (
                        "agent",
                        "context_id",
                        "task_id",
                        "owner",
                        "state",
                        "revision",
                        "last_report",
                        "report_pending",
                        "requested_skill",
                        "archived",
                        "summary",
                    )
                    if k in entry
                }
            )
        while (
            len(data["dialogue"]) > 1
            and len(json.dumps(data["dialogue"], ensure_ascii=False)) > budget // 3
        ):
            data["dialogue"].pop(0)
        for index in reversed(range(len(entries))):
            compact = data["work"][index]
            detailed = copy.deepcopy(entries[index])
            data["work"][index] = detailed
            if len(json.dumps(data, ensure_ascii=False)) > budget:
                remaining = max(
                    0,
                    budget
                    - len(json.dumps(data, ensure_ascii=False))
                    + len(json.dumps(detailed, ensure_ascii=False))
                    - 300,
                )
                data["work"][index] = {
                    **compact,
                    "truncated": True,
                    "preview": json.dumps(detailed, ensure_ascii=False)[: remaining // 2],
                }
        while len(json.dumps(data, ensure_ascii=False)) > budget and data["work"]:
            data["work"].pop(0)
            data["omitted_work"] = data.get("omitted_work", 0) + 1
        return data

    def _external_state_version(self) -> tuple[Any, ...]:
        """Fingerprint external dialogue, task, and yield state for bounded fast-correction."""
        work_versions = tuple(
            sorted((key, self._work_version(entry)) for key, entry in self.work.items())
        )
        yielded = tuple(sorted(self._application_busy | self._protocol_yielded))
        return (self._dialogue_revision, self._submission_revision, work_versions, yielded)

    def _validate_agent_key(self, agent: str) -> None:
        known_agents = [
            item["agent"]
            for item in self._agents
            if isinstance(item.get("agent"), str) and item["agent"]
        ]
        if known_agents and agent not in known_agents:
            valid = ", ".join(sorted(known_agents))
            matched = next(
                (
                    item["agent"]
                    for item in self._agents
                    if item.get("name") == agent
                    and isinstance(item.get("agent"), str)
                    and item["agent"]
                ),
                None,
            )
            if matched is not None:
                raise ValueError(
                    f"Unknown agent '{agent}' (display name for agent key '{matched}'). "
                    f"Valid agent keys: {valid}"
                )
            raise ValueError(f"Unknown agent '{agent}'. Valid agent keys: {valid}")

    def _record_operation_error(
        self,
        *,
        agent: str,
        context_id: str,
        task_id: str,
        method: str,
        error: Exception,
        external_state: tuple[Any, ...],
    ) -> None:
        entry_error = {
            "agent": agent,
            "context_id": context_id,
            "task_id": task_id,
            "method": method,
            "error": str(error)[:500],
        }
        self._operation_errors.append(entry_error)
        self._changed.set()
        if (
            entry_error["error"].startswith("Unknown agent")
            and self._fast_correction_state != external_state
        ):
            self._fast_correction_state = external_state
            self._report_due.set()

    async def _run(self) -> None:
        async def describe_agents() -> None:
            self._agents = await self.backend.describe()
            if self.configure_agents is not None:
                self.configure_agents(self._agents)

        while not self._closing:
            await self._changed.wait()
            delay = self._last_started + self.config.min_interval_s - time.monotonic()
            if delay > 0 and not self._report_due.is_set():
                try:
                    await asyncio.wait_for(self._report_due.wait(), timeout=delay)
                except TimeoutError:
                    pass
            self._report_due.clear()
            self._changed.clear()
            started = time.time()
            try:
                deadline = time.monotonic() + self.config.timeout_s * 3
                if not self._agents:
                    await asyncio.wait_for(describe_agents(), timeout=deadline - time.monotonic())
                self._last_started = time.monotonic()
                started = time.time()
                snapshot = self.snapshot()
                external_state = self._external_state_version()
                memo_work = self._work_version(next(reversed(self.work.values()), None))
                submission_revision = self._submission_revision
                user_turn_revision = self._user_turn_revision
                # Compaction, a decision and one schema repair each have a request timeout.
                decision = await asyncio.wait_for(
                    self.decide(snapshot), timeout=deadline - time.monotonic()
                )
                self.trace.record(
                    "intent",
                    "decision",
                    started,
                    time.time(),
                    content={
                        "snapshot": snapshot,
                        "decision": decision.model_dump(),
                    },
                )
                self._operation_errors.clear()
                # Commit the memo only after all proposed reports were delivered.
                reports_delivered = True
                for report in decision.reports:
                    try:
                        if not await self._report(report, snapshot):
                            reports_delivered = False
                    except ValueError as error:
                        if not str(error).startswith("Unknown agent"):
                            raise
                        reports_delivered = False
                        self._record_operation_error(
                            agent=report.agent,
                            context_id=report.context_id,
                            task_id=report.task_id,
                            method="report",
                            error=error,
                            external_state=external_state,
                        )
                # Execute operations before committing memo so a stale-skipped, handed-off,
                # uncertain, or rejected operation never persists a misleading memo.
                operations_completed = True
                decision_submitted: set[bytes] = set()
                for operation in decision.operations:
                    if self._closing:
                        operations_completed = False
                        break
                    try:
                        if operation.method == "send_message":
                            task_id = operation.params.task_id
                            if isinstance(operation.params.message, dict):
                                _, task_id = message_ids(
                                    operation.params.message, operation.params.context_id, task_id
                                )
                            if not task_id and submission_revision != self._submission_revision:
                                operations_completed = False
                                self._changed.set()
                                continue
                        outcome, submitted_fp = await self._operate(operation)
                        if submitted_fp:
                            decision_submitted.add(submitted_fp)
                        if outcome != "executed":
                            operations_completed = False
                    except (ValueError, TypeError) as error:
                        operations_completed = False
                        self._record_operation_error(
                            agent=operation.agent,
                            context_id=operation.params.context_id,
                            task_id=operation.params.task_id,
                            method=operation.method,
                            error=error,
                            external_state=external_state,
                        )
                if reports_delivered and operations_completed:
                    self.memo = decision.memo
                    self._memo_work = memo_work
                    if self._user_turn_revision == user_turn_revision:
                        self._partial_decision_submissions.clear()
                        self._partial_decision_revision = -1
                elif decision_submitted and self._user_turn_revision == user_turn_revision:
                    self._partial_decision_submissions.update(decision_submitted)
                    self._partial_decision_revision = user_turn_revision
                await self._publish()
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.trace.record(
                    "intent",
                    "failed",
                    started,
                    time.time(),
                    content={
                        "error": type(error).__name__,
                    },
                )
                logger.warning("Intent decision failed ({})", type(error).__name__)

    @staticmethod
    def _is_monotonic_working_update(
        entry: dict[str, Any], observed: dict[str, Any], report: Report
    ) -> bool:
        """Allow a working-state prefix report when referenced artifacts only appended."""
        if entry.get("state") != "working" or observed.get("state") != "working":
            return False
        observed_ref = observed.get("reference")
        latest_ref = entry.get("reference")
        if not isinstance(observed_ref, dict) or not isinstance(latest_ref, dict):
            return False
        observed_artifacts = observed_ref.get("artifacts")
        latest_artifacts = latest_ref.get("artifacts")
        if not isinstance(observed_artifacts, dict) or not isinstance(latest_artifacts, dict):
            return False
        checked_ids = report.artifact_ids or list(observed_artifacts)
        if not checked_ids:
            return False
        for artifact_id in checked_ids:
            if artifact_id not in observed_artifacts or artifact_id not in latest_artifacts:
                return False
            if not _is_monotonic_append(
                observed_artifacts[artifact_id], latest_artifacts[artifact_id]
            ):
                return False
        return True

    async def _report(self, report: Report, snapshot: dict[str, Any]) -> bool:
        self._validate_agent_key(report.agent)
        key = (report.agent, report.context_id, report.task_id)
        entry = self.work.get(key)
        observed = next(
            (w for w in snapshot["work"] if (w["agent"], w["context_id"], w["task_id"]) == key),
            None,
        )
        if not entry or entry["owner"] != "intent" or entry.get("archived") or observed is None:
            return False
        # A report may not describe a superseded artifact or state as current.
        if entry.get("revision") != observed.get("revision"):
            if not self._is_monotonic_working_update(entry, observed, report):
                if "revision" in observed:
                    entry["report_pending"] = True
                    self._report_due.set()
                    self._changed.set()
                return False
        known = entry.get("reference", {}).get("artifacts", {})
        if any(artifact_id not in known for artifact_id in report.artifact_ids):
            raise ValueError("Report references an unknown artifact")
        payload = report.model_dump()
        if entry.get("requested_skill"):
            payload["requested_skill"] = entry["requested_skill"]
        if entry["last_report"] == payload:
            entry.pop("report_pending", None)
            return True
        if self._reporter is None:
            return False
        identity = uuid.uuid4().hex
        message: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": (
                PREPARATION_REPORT_PREFIX_EN
                if self._conversation_language == "en"
                else PREPARATION_REPORT_PREFIX
            )
            + json.dumps(
                {"report_id": identity, **payload},
                ensure_ascii=False,
            ),
        }
        await self._reporter(identity, message)
        entry["last_report"] = payload
        entry.pop("report_pending", None)
        self.trace.record("intent", "report", content={"id": identity, **payload})
        return True

    async def _operate(
        self, operation: Operation
    ) -> tuple[Literal["executed", "skipped", "uncertain"], bytes]:
        params = operation.params.model_dump(exclude_none=True, exclude={"summary"})
        if operation.method == "send_message":
            params["metadata"] = {
                "preparation": True,
                METADATA_LANGUAGE: self._conversation_language,
            }
        else:
            params.pop("skill", None)
        if isinstance(params.get("message"), dict):
            params["context_id"], params["task_id"] = message_ids(
                params["message"],
                params["context_id"],
                params["task_id"],
            )
        agent, context_id, task_id = operation.agent, params["context_id"], params["task_id"]
        if operation.method != "archive_task":
            self._validate_agent_key(agent)
        matches = (
            [entry for key, entry in self.work.items() if key[0] == agent and key[2] == task_id]
            if task_id
            else []
        )
        if operation.method == "send_message":
            target_context = context_id
            if task_id and not target_context:
                if matches:
                    target_context = matches[0]["context_id"]
                else:
                    main_task = self._main_tasks.get((agent, task_id))
                    if main_task is not None:
                        target_context = main_task[0]
                    else:
                        known = self.main_backend.snapshot(agent, task_id) or self.backend.snapshot(
                            agent, task_id
                        )
                        if known is not None:
                            target_context = known["contextId"]
            if task_id and not target_context and self._context_busy is not None:
                raise ValueError(
                    "Use get_task or provide a context_id before preparing for this Task."
                )
            if target_context and (
                (
                    self.config.yield_context_on_main_use
                    and (agent, target_context) in self._active_main_tasks
                )
                or (self._context_busy is not None and self._context_busy(agent, target_context))
            ):
                raise ValueError("Context is currently in use. Create a new context to prepare.")
        if (agent, task_id) in self._handed_tasks or self._context_yielded((agent, context_id)):
            return "skipped", b""
        if matches:
            entry = matches[0]
            if entry["owner"] == "main":
                return "skipped", b""
            if context_id and context_id != entry["context_id"]:
                raise ValueError("Operation context does not match owned Task")
            context_id = params["context_id"] = entry["context_id"]
            if operation.method == "send_message" and entry.get("state") in TERMINAL:
                raise ValueError("Cannot send a message to a terminal Task")
        if operation.method == "archive_task":
            key = (agent, context_id, task_id)
            entry = self.work.get(key)
            if entry is None or entry.get("state") not in TERMINAL:
                raise ValueError("Only a known terminal Intent Task can be archived")
            if entry.get("report_pending"):
                raise ValueError("Resolve the undelivered report before archiving this Task")
            summary = operation.params.summary.strip()
            if entry.get("archived") and entry["summary"] == summary:
                return "executed", b""
            # Retain report identity privately to avoid duplicate reports after a reload.
            retained = {
                k: entry[k]
                for k in (
                    "agent",
                    "context_id",
                    "task_id",
                    "owner",
                    "state",
                    "last_report",
                    "requested_skill",
                )
                if k in entry
            }
            entry.clear()
            entry.update(retained, archived=True, summary=summary)
            self._views.pop(key, None)
            self._woken_artifacts.pop(key, None)
            self._changed.set()
            self.trace.record(
                "intent",
                "archive",
                content={
                    "agent": agent,
                    "context_id": context_id,
                    "task_id": task_id,
                    "summary": summary,
                },
            )
            return "executed", b""
        if context_id:
            if self._context_yielded((agent, context_id)):
                return "skipped", b""
            self.backend.track_context(agent, context_id)
        method = {
            "send_message": self.backend.send_message,
            "get_task": self.backend.get_task,
            "cancel_task": self.backend.cancel_task,
        }[operation.method]
        context = (agent, context_id)
        fingerprint = b""
        if operation.method == "send_message":
            content = params.copy()
            if isinstance(message := operation.params.message, dict):
                fingerprint_message = message.copy()
                fingerprint_message.pop("messageId", None)
                fingerprint_message.pop("message_id", None)
                content["message"] = fingerprint_message
            request = json.dumps((agent, content), sort_keys=True, ensure_ascii=False)
            fingerprint = hashlib.sha256(request.encode()).digest()
            if fingerprint in self._unconfirmed_submissions:
                return "uncertain", b""
            if (
                fingerprint in self._partial_decision_submissions
                and self._partial_decision_revision == self._user_turn_revision
            ):
                return "executed", fingerprint
        self._pending_preparation[context] = self._pending_preparation.get(context, 0) + 1
        try:
            try:
                result = await method(agent, **params)
            except Exception as error:
                if _is_local_validation_error(error):
                    raise
                if isinstance(error, SendMessageTimeoutError):
                    self._unconfirmed_submissions[fingerprint] = error.message_id
                    if len(self._unconfirmed_submissions) > MAX_UNCONFIRMED_SUBMISSIONS:
                        self._unconfirmed_submissions.pop(next(iter(self._unconfirmed_submissions)))
                entry = self._entry(agent, context_id, task_id)
                if entry["owner"] == "main":
                    if operation.method == "send_message" and context in self._protocol_yielded:
                        self._uncertain_contexts.add(context)
                    return "uncertain", b""
                if entry.get("archived"):
                    raise ValueError(
                        "Archived Task reload failed; its summary is unchanged"
                    ) from error
                entry["last_operation"] = {
                    "method": operation.method,
                    "params": copy.deepcopy(params),
                    "error": type(error).__name__,
                }
                if fingerprint in self._unconfirmed_submissions:
                    entry["last_operation"]["request_id"] = self._unconfirmed_submissions[
                        fingerprint
                    ]
                entry["uncertain"] = operation.method == "send_message"
                if entry["uncertain"] and context in self._protocol_yielded:
                    self._uncertain_contexts.add(context)
                self._changed.set()
                return "uncertain", b""
            data = result[result["kind"]]
            if result["kind"] == "task" and not self.backend.tracks_context(
                agent, data["contextId"]
            ):
                self.backend.track_context(agent, data["contextId"])
                await self.backend.observe(agent, data["id"], context_id=data["contextId"])
            await self._timeline.flush()
            if self._subscription is not None:
                await self._subscription.flush()
            entry = self._entry(
                agent,
                data.get("contextId", context_id),
                data.get("id", "") if result["kind"] == "task" else "",
            )
            if entry["owner"] == "main":
                if result["kind"] == "task":
                    entry["state"] = state_name(data)
                return "skipped", b""
            if operation.method == "get_task" and entry.get("archived"):
                entry.pop("archived")
                entry.pop("summary")
                # Identical GetTask results need not emit a new backend event.
                for update in self._timeline.context_updates(agent, entry["context_id"]):
                    if update.update.task["id"] == entry["task_id"]:
                        await self._on_task(update)
                        break
            if entry["owner"] == "main":
                return "skipped", b""
            # Full message results remain available; task content uses the common model projection.
            if operation.method == "send_message" and operation.params.skill:
                entry["requested_skill"] = operation.params.skill
            entry["last_operation"] = {
                "method": operation.method,
                "params": copy.deepcopy(params),
                "result": (
                    {"kind": "task", "task_id": data["id"], "state": state_name(data)}
                    if result["kind"] == "task"
                    else result
                ),
            }
            entry["uncertain"] = False
            if result["kind"] == "message":
                entry["revision"] = entry.get("revision", 0) + 1
            key = (entry["agent"], entry["context_id"], entry["task_id"])
            self.work.pop(key)
            self.work[key] = entry
            self._changed.set()
            self.trace.record(
                "intent",
                "submit",
                content={
                    "operation": operation.model_dump(),
                    "result": result,
                },
            )
            return "executed", fingerprint
        finally:
            self._pending_preparation[context] -= 1
            if not self._pending_preparation[context]:
                del self._pending_preparation[context]
            self._release_context(*context)

    async def main_operation(
        self,
        method: str,
        arguments: Mapping[str, Any],
        call: Callable[[], Awaitable[None]],
        *,
        operation_id: str | None = None,
    ) -> None:
        """Observe the main command and yield addressed preparation before invoking its tool."""
        token = await self.begin_main_operation(method, arguments, operation_id=operation_id)
        observed = next((op for op in self._main_operations if op["operation_id"] == token), None)
        returned = False
        try:
            await call()
            returned = True
        except asyncio.CancelledError:
            # Cancellation can detach a still-running backend operation. Its resolved
            # event releases the pending token when the remote outcome becomes known.
            if token in self._pending_main:
                self._uncertain_contexts.add(self._pending_main[token])
            raise
        except Exception:
            context = self._pending_main.pop(token, None) if token is not None else None
            if context is not None:
                self._uncertain_contexts.add(context)
            raise
        finally:
            if self._main_subscription is not None:
                await self._main_subscription.flush()
            if observed is not None and observed["status"] == "pending":
                # A canceled waiter can outlive its call; a later backend event resolves it.
                observed["status"] = "unconfirmed" if returned else "uncertain"
                self._changed.set()
        if token in self._pending_main:
            # A normally returned tool with no backend event failed local validation.
            context = self._pending_main.pop(token)
            self._release_context(*context)

    async def begin_main_operation(
        self, method: str, arguments: Mapping[str, Any], *, operation_id: str | None = None
    ) -> str | None:
        agent, context_id, task_id = (
            arguments.get("agent"),
            arguments.get("context_id"),
            arguments.get("task_id"),
        )
        if isinstance(arguments.get("message"), dict):
            context_id, task_id = message_ids(arguments["message"], context_id or "", task_id or "")
        if not isinstance(agent, str) or not agent:
            return
        if method not in {"send_message", "get_task", "cancel_task"}:
            return
        token = operation_id or uuid.uuid4().hex
        if method == "send_message":
            self._submission_revision += 1
        self._main_operations.append(
            {
                "operation_id": token,
                "agent": agent,
                "method": method,
                "request": {
                    "context_id": context_id or "",
                    "task_id": task_id or "",
                    "skill": arguments.get("skill", ""),
                    "text_preview": self._message_preview(arguments.get("message")),
                },
                "status": "pending",
            }
        )
        self._changed.set()
        if task_id:
            self._handed_tasks.add((agent, task_id))
            known_task = self._main_tasks.get((agent, task_id))
            target_context = context_id or (known_task[0] if known_task is not None else "")
            if not target_context:
                known = self.main_backend.snapshot(agent, task_id) or self.backend.snapshot(
                    agent, task_id
                )
                target_context = known.get("contextId", "") if known is not None else ""
            if target_context and self.config.yield_context_on_main_use:
                self._protocol_yielded.add((agent, target_context))
                self._pending_main[token] = (agent, target_context)
        elif context_id and self.config.yield_context_on_main_use:
            self._protocol_yielded.add((agent, context_id))
            self._pending_main[token] = (agent, context_id)
        else:
            return token
        if context_id:
            self.main_backend.track_context(agent, context_id)
        for entry in self.work.values():
            if entry["agent"] != agent or (context_id and entry["context_id"] != context_id):
                continue
            if task_id and entry["task_id"] != task_id:
                continue
            entry["owner"] = "main"
            if entry["task_id"]:
                self._handed_tasks.add((agent, entry["task_id"]))
            key = (entry["agent"], entry["context_id"], entry["task_id"])
            self._views.pop(key, None)
            self._woken_artifacts.pop(key, None)
            retained = {
                k: entry[k]
                for k in ("agent", "context_id", "task_id", "owner", "state")
                if k in entry
            }
            entry.clear()
            entry.update(retained)
            # Keep only ownership and lifecycle metadata for context release.
            self.main_backend.track_context(agent, entry["context_id"])
        await self._publish()
        self._changed.set()
        return token

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
        if self._main_subscription is not None:
            await self._main_subscription.close()
        await self.backend.close()
        await self._timeline.flush()
        if self._subscription is not None:
            await self._subscription.close()
        await self._timeline.close()
