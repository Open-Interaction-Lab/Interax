"""Map shared backend and HTML events to RTVI browser messages.

The messages share the connection with the bot's audio, so they stay small: a Task update leaves
out the content that has its own message, and a page's HTML is sent once and named afterwards.
"""

import hashlib
from collections import OrderedDict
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
from interax_voice.backend.protocol import task_result
from interax_voice.backend.renderable_html import HTML_EXTENSION, HtmlUpdated, RenderableHtml

# Artifacts the browser gets through a message of their own, or does not show at all.
_SEPARATE = frozenset({HTML_EXTENSION})
# Match PageCache in web/src/renderable-html.ts. Only inline HTML changes the FIFO.
_PAGE_CAPACITY = 400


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
        self._sent_pages: OrderedDict[str, None] = OrderedDict()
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
                if event.error_result is None:
                    return
                result = event.error_result
            elif event.result["kind"] == "message":
                result = {
                    "status": "result",
                    "agent": event.agent,
                    "message": event.result["message"],
                }
            else:
                result = task_result(event.agent, event.result["task"], submission=True)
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
            await self.emit(message)
            return

        assert event.data is not None
        # Subscription retries the whole event on failure. Commit only delivered keys.
        sent = self._sent_pages.copy()
        pages = []
        for page in event.data["pages"]:
            key = hashlib.sha256(page["html"].encode()).hexdigest()[:20]
            entry = {**page, "htmlKey": key}
            if key in sent:
                del entry["html"]
            else:
                sent[key] = None
                if len(sent) > _PAGE_CAPACITY:
                    sent.popitem(last=False)
            pages.append(entry)
        message.update(type="renderable_html", data={**event.data, "pages": pages})
        await self.emit(message)
        self._sent_pages = sent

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
