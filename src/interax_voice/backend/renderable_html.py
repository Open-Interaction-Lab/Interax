"""Renderable HTML artifact routing; display state belongs to the browser."""

import copy
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from interax_voice.backend.events import EventSource, Subscription
from interax_voice.backend.interface import ArtifactUpdated, BackendEvent, BackendInterface

HTML_EXTENSION = "urn:interax:a2a:renderable-html:v1"


def collection_data(artifact: dict[str, Any]) -> dict[str, Any]:
    """Validate the inline rendering fields, retaining the full versioned payload."""
    parts = artifact.get("parts", [])
    if len(parts) != 1 or parts[0].get("mediaType") != "application/json":
        raise ValueError("Expected one application/json Data Part")
    data = parts[0].get("data")
    if not isinstance(data, dict):
        raise ValueError("Expected an inline Data Part")

    def nonempty(value: Any) -> bool:
        return isinstance(value, str) and bool(value.strip())

    def positive(value: Any) -> bool:
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    version = data.get("htmlVersion")
    if (
        not nonempty(data.get("htmlId"))
        or not isinstance(version, (int, float))
        or not positive(version)
        or int(version) != version
        or version > 2**53 - 1
    ):
        raise ValueError("Invalid HTML identity or version")
    pages = data.get("pages")
    if not isinstance(pages, list):
        raise ValueError("Expected a page array")
    ids: set[str] = set()
    for page in pages:
        if not isinstance(page, dict) or not all(
            nonempty(page.get(k)) for k in ("id", "title", "html")
        ):
            raise ValueError("Each page needs an ID, title and inline HTML")
        if page["id"] in ids:
            raise ValueError("Duplicate page ID")
        ids.add(page["id"])
        if "baseUri" in page:
            uri = page["baseUri"]
            if (
                not nonempty(uri)
                or urlsplit(uri).scheme not in ("http", "https")
                or not urlsplit(uri).netloc
            ):
                raise ValueError("This renderer requires an absolute HTTP(S) resource base")
        if "viewport" in page:
            viewport = page["viewport"]
            if not isinstance(viewport, dict) or not all(
                positive(viewport.get(k)) for k in ("width", "height")
            ):
                raise ValueError("Viewport dimensions must be positive numbers")
        if "actions" in page and not isinstance(page["actions"], list):
            raise ValueError("Expected an actions array")
    return data


def model_reference(artifact: dict[str, Any]) -> list[Any]:
    """Expose availability and page names, never HTML or action declarations."""
    try:
        data = collection_data(artifact)
    except ValueError:
        return [{"renderableHtml": "invalid"}]
    return [
        {
            "htmlId": data["htmlId"],
            "htmlVersion": int(data["htmlVersion"]),
            "pages": [{"id": p["id"], "title": p["title"]} for p in data["pages"]],
        }
    ]


@dataclass(frozen=True)
class HtmlUpdated:
    agent: str
    task_id: str
    artifact_id: str
    revision: int
    data: dict[str, Any] | None = None
    error: str | None = None


class RenderableHtml:
    """Parse HTML collections independently of UI transport and speech scheduling."""

    def __init__(self, backend: BackendInterface):
        self.backend = backend
        self._events: EventSource[HtmlUpdated] = EventSource()
        self._latest: dict[tuple[str, str, str], HtmlUpdated] = {}
        self._subscription: Subscription[BackendEvent] | None = None

    async def start(self) -> None:
        if self._subscription is None:
            self._subscription = self.backend.subscribe(self._on_event)

    async def _on_event(self, event: BackendEvent) -> None:
        if not isinstance(event, ArtifactUpdated):
            return
        key = (event.agent, event.task_id, event.artifact_id)
        artifact = event.artifact
        if artifact is None or HTML_EXTENSION not in artifact.get("extensions", []):
            # Removal from a Task cannot invalidate a newer cross-Task display object.
            self._latest.pop(key, None)
            return
        try:
            update = HtmlUpdated(
                event.agent,
                event.task_id,
                event.artifact_id,
                event.revision,
                data=collection_data(artifact),
            )
        except (ValueError, TypeError, KeyError) as error:
            update = HtmlUpdated(
                event.agent, event.task_id, event.artifact_id, event.revision, error=str(error)
            )
        self._latest[key] = copy.deepcopy(update)
        self._events.publish(update)

    def subscribe(
        self, callback: Callable[[HtmlUpdated], Awaitable[None]]
    ) -> Subscription[HtmlUpdated]:
        subscription = self._events.subscribe(callback)
        for event in self._latest.values():
            subscription.put(event)
        return subscription

    def read(self, agent: str, task_id: str, artifact_id: str) -> HtmlUpdated | None:
        return copy.deepcopy(self._latest.get((agent, task_id, artifact_id)))

    def reference(self, artifact: dict[str, Any]) -> list[Any] | None:
        """Offer an optional compact page reference; callers choose whether to use it."""
        if HTML_EXTENSION in artifact.get("extensions", []):
            return model_reference(artifact)
        return None

    async def flush(self) -> None:
        if self._subscription is not None:
            await self._subscription.flush()

    async def close(self) -> None:
        if self._subscription is not None:
            await self._subscription.close()
        await self._events.close()
