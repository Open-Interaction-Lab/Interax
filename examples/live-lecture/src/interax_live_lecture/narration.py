"""Narration artifact routing: what a backend wants spoken, step by step, with its pages.

A backend that enables ``urn:interax:a2a:narration:v1`` writes the lecture itself. This consumer
validates the artifact and hands the ordered steps on; who speaks them, and when, is decided by
the frontend that subscribes.
"""

import copy
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from interax_voice.backend.events import EventSource, Subscription
from interax_voice.backend.interface import ArtifactUpdated, BackendEvent, BackendInterface
from interax_voice.backend.renderable_html import HTML_EXTENSION, collection_data

NARRATION_EXTENSION = "urn:interax:a2a:narration:v1"


def narration_data(artifact: dict[str, Any]) -> dict[str, Any]:
    """Validate the fields a speaker relies on, keeping the payload as published."""
    parts = artifact.get("parts", [])
    if len(parts) != 1 or parts[0].get("mediaType") != "application/json":
        raise ValueError("Expected one application/json Data Part")
    data = parts[0].get("data")
    if not isinstance(data, dict):
        raise ValueError("Expected an inline Data Part")
    steps = data.get("steps")
    if not isinstance(steps, list):
        raise ValueError("Expected a step array")
    deleted = data.get("deletedPageIds", [])
    if not isinstance(deleted, list) or any(not isinstance(page, str) for page in deleted):
        raise ValueError("Expected an array of deleted page IDs")
    version = data.get("htmlVersion", 0)
    if (
        type(version) not in (int, float)
        or not 0 <= version <= 2**53 - 1
        or int(version) != version
    ):
        raise ValueError("Expected a valid narration version")
    seen: set[str] = set()
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("Each step is an object")
        identity, text = step.get("id"), step.get("text")
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError("Each step needs its own ID")
        seen.add(identity)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Each step needs the text to speak")
        if not isinstance(step.get("pageId"), str):
            raise ValueError("Each step names its page")
        index = step.get("step")
        if not isinstance(index, (int, float)) or index < 0 or int(index) != index:
            raise ValueError("Each step names its position on the page")
        turn = step.get("turn", 0)
        if isinstance(turn, bool) or not isinstance(turn, (int, float)) or turn < 0:
            raise ValueError("A step's turn is the position of its request")
        if int(turn) != turn:
            raise ValueError("A step's turn is the position of its request")
        choice = step.get("choice")
        if choice is not None and (
            not isinstance(choice, list) or not all(isinstance(option, dict) for option in choice)
        ):
            raise ValueError("Choices are a list of options")
    return data


def model_reference(artifact: dict[str, Any]) -> list[Any]:
    """Tell the model that narration exists and how far it reaches, never the script itself:
    the model hears each step once it has been spoken."""
    try:
        data = narration_data(artifact)
    except ValueError:
        return [{"narration": "invalid"}]
    pages = list(
        dict.fromkeys(str(step.get("pageTitle", step["pageId"])) for step in data["steps"])
    )
    return [
        {
            "narration": "spoken by the system, step by step, with the pages",
            "pages": pages,
            "steps": len(data["steps"]),
            "complete": bool(data.get("complete")),
        }
    ]


@dataclass(frozen=True)
class NarrationUpdated:
    agent: str
    task_id: str
    artifact_id: str
    revision: int
    data: dict[str, Any] | None = None
    error: str | None = None
    html_pages: tuple[str, ...] | None = None
    context_id: str | None = None
    prepared_through: int = -1


class Narration:
    """Parse narration artifacts independently of speech scheduling and UI transport."""

    def __init__(self, backend: BackendInterface):
        self.backend = backend
        self._events: EventSource[NarrationUpdated] = EventSource()
        self._latest: dict[tuple[str, str, str], NarrationUpdated] = {}
        self._html: dict[tuple[str, str], tuple[int, tuple[str, ...]]] = {}
        self._subscription: Subscription[BackendEvent] | None = None

    async def start(self) -> None:
        if self._subscription is None:
            self._subscription = self.backend.subscribe(self._on_event)

    def html_order(self, agent: str, html_id: str) -> tuple[str, ...] | None:
        """Read the page order of the highest validated version of this board."""
        current = self._html.get((agent, html_id))
        return current[1] if current is not None else None

    async def _on_event(self, event: BackendEvent) -> None:
        if not isinstance(event, ArtifactUpdated):
            return
        key = (event.agent, event.task_id, event.artifact_id)
        artifact = event.artifact
        extensions = artifact.get("extensions", []) if artifact is not None else ()
        if artifact is not None and HTML_EXTENSION in extensions:
            try:
                html = collection_data(artifact)
            except ValueError:
                return
            board = (event.agent, html["htmlId"])
            version = int(html["htmlVersion"])
            current = self._html.get(board)
            # The browser keeps its first snapshot at an equal version.
            if current is None or version > current[0]:
                self._html[board] = (version, tuple(page["id"] for page in html["pages"]))
            for cached in tuple(self._latest.values()):
                if (cached.agent, cached.task_id) != key[:2]:
                    continue
                revised = self._with_html(cached, html)
                if revised != cached:
                    self._publish(replace(revised, revision=event.revision))
            return
        if artifact is None or NARRATION_EXTENSION not in extensions:
            self._latest.pop(key, None)
            return
        try:
            data = narration_data(artifact)
            task = self.backend.snapshot(event.agent, event.task_id)
            context_id = task.get("contextId") if task is not None else None
            prepared_through = -1
            for message in task.get("history", []) if task is not None else ():
                if message.get("role") != "ROLE_USER":
                    continue
                metadata = message.get("metadata", {})
                if metadata.get("preparation") is not True:
                    if prepared_through >= 0 and metadata.get("narration_incremental") is not True:
                        prepared_through += 1
                    break
                prepared_through += 1
            update = NarrationUpdated(
                *key,
                event.revision,
                data=data,
                context_id=context_id,
                prepared_through=prepared_through,
            )
            previous = self._latest.get(key)
            if (
                previous is not None
                and previous.data is not None
                and previous.html_pages is not None
                and previous.data.get("htmlId") == data.get("htmlId")
            ):
                update = replace(
                    update,
                    data={**data, "htmlVersion": previous.data["htmlVersion"]},
                    html_pages=previous.html_pages,
                )
            for candidate in task.get("artifacts", []) if task is not None else ():
                if HTML_EXTENSION not in candidate.get("extensions", []):
                    continue
                try:
                    html = collection_data(candidate)
                except ValueError:
                    continue
                if html["htmlId"] == data.get("htmlId"):
                    update = self._with_html(update, html)
                    break
        except (ValueError, TypeError, KeyError) as error:
            update = NarrationUpdated(*key, event.revision, error=str(error))
        self._publish(update)

    @staticmethod
    def _with_html(update: NarrationUpdated, html: dict[str, Any]) -> NarrationUpdated:
        if update.data is None or html["htmlId"] != update.data.get("htmlId"):
            return update
        if update.html_pages is not None and html["htmlVersion"] <= update.data["htmlVersion"]:
            return update
        return replace(
            update,
            data={**update.data, "htmlVersion": html["htmlVersion"]},
            html_pages=tuple(page["id"] for page in html["pages"]),
        )

    def _publish(self, update: NarrationUpdated) -> None:
        self._latest[(update.agent, update.task_id, update.artifact_id)] = copy.deepcopy(update)
        self._events.publish(update)

    def subscribe(
        self, callback: Callable[[NarrationUpdated], Awaitable[None]]
    ) -> Subscription[NarrationUpdated]:
        subscription = self._events.subscribe(callback)
        for event in self._latest.values():
            subscription.put(event)
        return subscription

    def reference(self, artifact: dict[str, Any]) -> list[Any] | None:
        """A compact stand-in for the script in the model's reference data."""
        if NARRATION_EXTENSION in artifact.get("extensions", []):
            return model_reference(artifact)
        return None

    async def flush(self) -> None:
        if self._subscription is not None:
            await self._subscription.flush()

    async def close(self) -> None:
        if self._subscription is not None:
            await self._subscription.close()
        await self._events.close()
