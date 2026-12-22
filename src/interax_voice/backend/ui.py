"""Map shared backend and HTML events to RTVI browser messages.

The messages share the connection with the bot's audio, so they stay small: a Task update leaves
out the content that has its own message, and a page's HTML is sent once and named afterwards.
"""

import hashlib
from collections.abc import Awaitable, Callable
from typing import Any

from interax_voice.backend.events import Subscription
from interax_voice.backend.interface import (
    AgentsUpdated,
    BackendEvent,
    BackendInterface,
    ConnectionUpdated,
    OperationResolved,
    TaskUpdated,
)
from interax_voice.backend.protocol import state_name
from interax_voice.backend.renderable_html import HTML_EXTENSION, HtmlUpdated, RenderableHtml

# Artifacts the browser gets through a message of their own, or does not show at all.
_SEPARATE = frozenset({HTML_EXTENSION})


def task_summary(task: dict[str, Any], separate: frozenset[str] = _SEPARATE) -> dict[str, Any]:
    """The Task as the page needs it: state, text results and notifications.

    Page collections and application artifacts can be large and change many times a
    minute; they keep their identity here and travel separately.
    """
    artifacts = [
        {**artifact, "parts": []} if separate & set(artifact.get("extensions", [])) else artifact
        for artifact in task.get("artifacts", [])
    ]
    return {**task, "artifacts": artifacts}


class RtviBackendBridge:
    """An independent consumer; the supplied emitter owns actual RTVI frame delivery."""

    def __init__(
        self,
        backend: BackendInterface,
        *,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        html: RenderableHtml | None = None,
        separate_extensions: tuple[str, ...] = (),
    ):
        self.backend, self.html, self.emit = backend, html, emit
        self.separate = _SEPARATE | frozenset(separate_extensions)
        # Keys of the page HTML this connection has already been sent.
        self._sent_pages: set[str] = set()
        self._backend_subscription: Subscription[BackendEvent] | None = None
        self._html_subscription: Subscription[HtmlUpdated] | None = None

    async def start(self) -> None:
        if self._backend_subscription is None:
            self._backend_subscription = self.backend.subscribe(self._on_backend)
            if self.html is not None:
                self._html_subscription = self.html.subscribe(self._on_html)

    async def _on_backend(self, event: BackendEvent) -> None:
        if isinstance(event, TaskUpdated):
            await self.emit(
                {
                    "type": "a2a_task",
                    "agent": event.agent,
                    "task": task_summary(event.task, self.separate),
                }
            )
        elif isinstance(event, AgentsUpdated):
            await self.emit({"type": "a2a_agents", "agents": event.agents})
        elif isinstance(event, ConnectionUpdated):
            await self.emit(
                {
                    "type": "a2a_connection",
                    "agent": event.agent,
                    "taskId": event.task_id,
                    "status": event.status,
                }
            )
        elif isinstance(event, OperationResolved) and event.method == "send_message":
            if event.result is None:
                return
            if event.result["kind"] == "message":
                result = {
                    "status": "result",
                    "agent": event.agent,
                    "message": event.result["message"],
                }
            else:
                task = event.result["task"]
                result = {
                    "status": "accepted",
                    "agent": event.agent,
                    "context_id": task["contextId"],
                    "task_id": task["id"],
                    "task_state": state_name(task),
                }
            await self.emit(
                {"type": "a2a_submission", "toolCallId": event.operation_id, "result": result}
            )

    async def _on_html(self, event: HtmlUpdated) -> None:
        message: dict[str, Any] = {
            "agent": event.agent,
            "taskId": event.task_id,
            "artifactId": event.artifact_id,
        }
        if event.error is not None:
            message.update(type="renderable_html_error", message=event.error)
        else:
            message.update(type="renderable_html", data=self._pages_once(event.data or {}))
        await self.emit(message)

    def _pages_once(self, data: dict[str, Any]) -> dict[str, Any]:
        """The collection with each page's HTML included only the first time it is sent.

        Every page carries ``htmlKey``, a digest of its HTML. The page keeps what it received
        under that key, so a page that did not change is named instead of sent again: one
        changed page no longer resends the whole collection.
        """
        pages = []
        for page in data.get("pages", []):
            key = hashlib.sha256(page["html"].encode()).hexdigest()[:20]
            entry = {**page, "htmlKey": key}
            if key in self._sent_pages:
                del entry["html"]
            self._sent_pages.add(key)
            pages.append(entry)
        return {**data, "pages": pages}

    async def flush(self) -> None:
        if self._backend_subscription is not None:
            await self._backend_subscription.flush()
        if self._html_subscription is not None:
            await self._html_subscription.flush()

    async def close(self) -> None:
        if self._backend_subscription is not None:
            await self._backend_subscription.close()
        if self._html_subscription is not None:
            await self._html_subscription.close()
