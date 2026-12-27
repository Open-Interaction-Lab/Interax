"""Narration artifact routing: what a backend wants spoken, step by step, with its pages.

A backend that enables ``urn:interax:a2a:narration:v1`` writes the lecture itself. This consumer
validates the artifact and hands the ordered steps on; who speaks them, and when, is decided by
the frontend that subscribes.
"""

import copy
import hashlib
import json
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from hashlib import sha256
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
    digests = data.get("pageDigests", {})
    if not isinstance(digests, dict) or not all(isinstance(v, str) for v in digests.values()):
        raise ValueError("Expected per-page HTML digests")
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
        if (
            isinstance(index, bool)
            or not isinstance(index, (int, float))
            or not math.isfinite(index)
            or index < 0
            or int(index) != index
        ):
            raise ValueError("Each step names its position on the page")
        turn = step.get("turn", 0)
        if (
            isinstance(turn, bool)
            or not isinstance(turn, (int, float))
            or not math.isfinite(turn)
            or turn < 0
            or int(turn) != turn
        ):
            raise ValueError("A step's turn is the position of its request")
        choice = step.get("choice")
        if choice is not None and (
            not isinstance(choice, list) or not all(isinstance(option, dict) for option in choice)
        ):
            raise ValueError("Choices are a list of options")
    return data


def _page_steps_digest(page_steps: list[dict[str, Any]]) -> str:
    """Stable short fingerprint over ordered step IDs, indices, and spoken text."""
    payload = [(str(step["id"]), int(step["step"]), str(step["text"])) for step in page_steps]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()[:12]


def model_reference(artifact: dict[str, Any]) -> list[Any]:
    """Tell the model that narration exists and how far it reaches, never the script itself:
    the model hears each step once it has been spoken."""
    try:
        data = narration_data(artifact)
    except ValueError:
        return []
    steps = data["steps"]
    steps_by_page: dict[str, list[dict[str, Any]]] = {}
    step_titles: dict[str, str] = {}
    for step in steps:
        page_id = step["pageId"]
        steps_by_page.setdefault(page_id, []).append(step)
        if page_id not in step_titles:
            step_titles[page_id] = str(step.get("pageTitle", page_id))

    deleted_pages = {
        page_id for page_id in data.get("deletedPageIds", []) if isinstance(page_id, str)
    }
    raw_heard = data.get("heardPageIds", [])
    heard_pages = (
        {page_id for page_id in raw_heard if isinstance(page_id, str)}
        if isinstance(raw_heard, list)
        else set()
    )

    ready_pages: list[dict[str, Any]] = []
    raw_pages = data.get("pages")
    if isinstance(raw_pages, list) and raw_pages:
        ordered_pages = [
            page
            for page in raw_pages
            if isinstance(page, dict)
            and isinstance(page.get("pageId"), str)
            and page["pageId"] not in deleted_pages
            and page["pageId"] not in heard_pages
        ]
        for page in ordered_pages:
            page_id = page["pageId"]
            page_steps = steps_by_page.get(page_id)
            if not page_steps:
                break
            raw_title = page.get("title")
            title = raw_title if isinstance(raw_title, str) and raw_title else step_titles[page_id]
            ready_pages.append(
                {
                    "pageId": page_id,
                    "title": title,
                    "steps": len(page_steps),
                    "digest": _page_steps_digest(page_steps),
                }
            )
    else:
        for page_id, page_steps in steps_by_page.items():
            if page_id in deleted_pages or page_id in heard_pages:
                continue
            ready_pages.append(
                {
                    "pageId": page_id,
                    "title": step_titles[page_id],
                    "steps": len(page_steps),
                    "digest": _page_steps_digest(page_steps),
                }
            )

    pages = [entry["title"] for entry in ready_pages]
    return [
        {
            "narration": (
                "spoken by the system, step by step, with the pages; "
                "ready_pages can start immediately via get_task while later pages continue "
                "streaming"
            ),
            "pages": pages,
            "ready_pages": ready_pages,
            "ready_prefix_count": len(ready_pages),
            "steps": len(steps),
            "can_start_now": bool(ready_pages),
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
    html_digests: dict[str, str] | None = None

    def playable_steps(self) -> list[dict[str, Any]]:
        """Only play the prefix whose pages have reached this Task's HTML collection."""
        if self.data is None:
            return []
        steps = list(self.data["steps"])
        if self.html_digests is None:
            return steps
        expected = self.data.get("pageDigests")
        for index, step in enumerate(steps):
            page = step["pageId"]
            digest = self.html_digests.get(page)
            if digest is None or (expected is not None and expected.get(page) != digest):
                return steps[:index]
        return steps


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
            # A task snapshot may deliver its new HTML before its revised script.
            # Combining that HTML with the cached script can falsely settle a board edit.
            task = self.backend.snapshot(event.agent, event.task_id)
            current_scripts = (
                {
                    part["artifactId"]: part
                    for part in task.get("artifacts", [])
                    if NARRATION_EXTENSION in part.get("extensions", [])
                }
                if task
                else {}
            )
            for cached in tuple(self._latest.values()):
                if (cached.agent, cached.task_id) != key[:2]:
                    continue
                script = current_scripts.get(cached.artifact_id)
                if script is None or cached.data is None:
                    continue
                try:
                    current_script = narration_data(script)
                except ValueError:
                    continue
                if any(
                    current_script.get(field) != cached.data.get(field)
                    for field in ("steps", "complete", "deletedPageIds", "pageDigests")
                ):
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
                html_digests={},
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
                    html_digests=previous.html_digests,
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
            html_digests={
                page["id"]: sha256(page["html"].encode()).hexdigest() for page in html["pages"]
            },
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
