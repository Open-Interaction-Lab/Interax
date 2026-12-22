"""Optional notification-timeline decoding and observation, independent of model policy."""

import copy
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from interax_voice.backend.events import EventSource, Subscription
from interax_voice.backend.interface import BackendEvent, BackendInterface, TaskUpdated

PROFILE = "urn:interax:a2a:interaction-profile:v1"
TIMELINE = "urn:interax:a2a:notification-timeline:v1"


@dataclass
class TimelineRecords:
    """Validated append-only records for one Task, with consumer-owned processing cursors."""

    notifications: dict[int, dict[str, Any]] = field(default_factory=dict)
    timeline_id: str | None = None

    def update(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        """Validate the complete snapshot before changing any retained records."""
        timelines = [a for a in task.get("artifacts", []) if TIMELINE in a.get("extensions", [])]
        if len(timelines) > 1:
            raise ValueError("A Task can have only one notification timeline")
        decoded: dict[int, dict[str, Any]] = {}
        if timelines:
            timeline = timelines[0]
            if self.timeline_id and self.timeline_id != timeline["artifactId"]:
                raise ValueError("Notification timeline identity changed")
            for part in timeline.get("parts", []):
                text = part.get("text", "")
                if part.get("mediaType") != "application/x-ndjson" or not text.endswith("\n"):
                    raise ValueError("Timeline Parts must contain complete JSONL records")
                for line in text.splitlines():
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError("Notification must be an object")
                    seq = record.get("seq")
                    if type(seq) is not int or seq != len(decoded) + 1:
                        raise ValueError("Notification sequence is not contiguous")
                    if not isinstance(record.get("text"), str) or not record["text"].strip():
                        raise ValueError("Notification text is missing")
                    refs = record.get("artifacts", [])
                    if not isinstance(refs, list) or any(
                        not isinstance(ref, dict) or not isinstance(ref.get("artifactId"), str)
                        for ref in refs
                    ):
                        raise ValueError("Invalid notification artifact references")
                    if seq in self.notifications and self.notifications[seq] != record:
                        raise ValueError("Published notification changed")
                    decoded[seq] = record
            if len(decoded) < len(self.notifications):
                raise ValueError("Notification timeline regressed")
        elif self.timeline_id:
            raise ValueError("Notification timeline disappeared")
        known = {a["artifactId"] for a in task.get("artifacts", [])}
        if any(
            ref["artifactId"] not in known
            for n in decoded.values()
            for ref in n.get("artifacts", [])
        ):
            raise ValueError("Notification references an unavailable artifact")
        added = [n for seq, n in decoded.items() if seq not in self.notifications]
        self.notifications = copy.deepcopy(decoded)
        if timelines:
            self.timeline_id = timelines[0]["artifactId"]
        return added


@dataclass(frozen=True)
class TimelineUpdated:
    """Task snapshot and its validated records from the same backend revision."""

    update: TaskUpdated
    records: list[dict[str, Any]]
    timeline_id: str | None
    error: str | None = None


class NotificationTimeline:
    """A BackendInterface consumer exposing retained records and timeline update events."""

    def __init__(self, backend: BackendInterface):
        self.backend = backend
        self._states: dict[tuple[str, str], TimelineRecords] = {}
        self._latest: dict[tuple[str, str], TimelineUpdated] = {}
        self._events: EventSource[TimelineUpdated] = EventSource()
        self._subscription: Subscription[BackendEvent] | None = None

    async def start(self) -> None:
        if self._subscription is None:
            self._subscription = self.backend.subscribe(self._on_event)

    async def _on_event(self, event: BackendEvent) -> None:
        if not isinstance(event, TaskUpdated):
            return
        key = (event.agent, event.task["id"])
        state = self._states.setdefault(key, TimelineRecords())
        error = None
        try:
            state.update(event.task)
        except (ValueError, KeyError, TypeError) as exc:
            error = type(exc).__name__
            logger.warning("Invalid notification timeline ({})", error)
        update = TimelineUpdated(
            event, list(state.notifications.values()), state.timeline_id, error
        )
        self._latest[key] = copy.deepcopy(update)
        self._events.publish(update)

    def read(self, agent: str, task_id: str, *, after_seq: int = 0) -> list[dict[str, Any]]:
        """Read retained records after a consumer-owned cursor, without acknowledging them."""
        state = self._states.get((agent, task_id))
        if state is None:
            return []
        return copy.deepcopy([n for seq, n in state.notifications.items() if seq > after_seq])

    def context_updates(self, agent: str, context_id: str) -> list[TimelineUpdated]:
        """Read retained Tasks and validated records together for consumer enrollment."""
        return copy.deepcopy(
            [
                event
                for event in self._latest.values()
                if event.update.agent == agent and event.update.task["contextId"] == context_id
            ]
        )

    def subscribe(
        self, callback: Callable[[TimelineUpdated], Awaitable[None]]
    ) -> Subscription[TimelineUpdated]:
        """Attach with current validated records, followed by live updates without a gap."""
        subscription = self._events.subscribe(callback)
        for event in self._latest.values():
            subscription.put(event)
        return subscription

    async def flush(self) -> None:
        """Finish decoding updates already received from the backend."""
        if self._subscription is not None:
            await self._subscription.flush()

    async def close(self) -> None:
        if self._subscription is not None:
            await self._subscription.close()
        await self._events.close()
