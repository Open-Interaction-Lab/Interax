"""Shared A2A operations, snapshots and events for independent consumers."""

import asyncio
import copy
import uuid
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from interax_voice.backend.client import AgentRegistry
from interax_voice.backend.config import A2AConfig
from interax_voice.backend.events import EventSource, Subscription
from interax_voice.backend.protocol import (
    message_ids,
    operation_error,
    state_name,
    submission_snapshot,
    validate_task_reference,
)


@dataclass(frozen=True)
class TaskUpdated:
    agent: str
    task: dict[str, Any]
    revision: int


@dataclass(frozen=True)
class ArtifactUpdated:
    agent: str
    task_id: str
    artifact_id: str
    artifact: dict[str, Any] | None
    revision: int


@dataclass(frozen=True)
class OperationResolved:
    operation_id: str
    agent: str
    method: str
    result: dict[str, Any] | None
    error_type: str | None = None
    error_result: dict[str, Any] | None = None


@dataclass(frozen=True)
class AgentsUpdated:
    agents: list[dict[str, Any]]


@dataclass(frozen=True)
class ConnectionUpdated:
    agent: str
    task_id: str
    status: str


BackendEvent = TaskUpdated | ArtifactUpdated | OperationResolved | AgentsUpdated | ConnectionUpdated


class BackendInterface:
    """Session-scoped A2A access shared by independent consumers.

    Operations are async methods that store results and publish events.
    Callers construct extensions with this interface to use its operations,
    snapshots and subscriptions.
    """

    def __init__(
        self,
        *,
        config: A2AConfig,
        extensions: Iterable[str] = (),
        contexts: Iterable[tuple[str, str]] | None = None,
    ):
        """Limit tracking to ``(agent, context_id)`` pairs when contexts is supplied.

        None preserves unrestricted tracking; an empty iterable starts with no contexts.
        New-context send_message results join this scope automatically. Queries do not.
        This limits local tracking and events, not remote operation permissions.
        """
        self._contexts: set[tuple[str, str]] | None = None if contexts is None else set()
        if contexts is not None:
            for agent, context_id in contexts:
                self.track_context(agent, context_id)
        self._events: EventSource[BackendEvent] = EventSource()
        self._tasks: dict[tuple[str, str], TaskUpdated] = {}
        self._agents: list[dict[str, Any]] = []
        self._connections: dict[tuple[str, str], ConnectionUpdated] = {}
        self._revision = 0
        self._closing = False
        self._operations: set[asyncio.Task] = set()
        self._registry = AgentRegistry(
            config,
            self._update_task,
            self._connection_event,
            extensions=set(extensions),
            tracks_context=self.tracks_context,
            on_context_created=self.track_context if self._contexts is not None else None,
        )

    @property
    def contexts(self) -> frozenset[tuple[str, str]] | None:
        """Current tracking scope, or None for unrestricted tracking."""
        return frozenset(self._contexts) if self._contexts is not None else None

    def tracks_context(self, agent: str, context_id: str) -> bool:
        """Whether the shared backend retains this agent's context."""
        return self._contexts is None or (agent, context_id) in self._contexts

    def track_context(self, agent: str, context_id: str) -> None:
        """Include a context; call observe/get_task to load its known Tasks afterwards.

        This does not discover Tasks or change an unrestricted interface into a scoped one.
        """
        if not isinstance(agent, str) or not isinstance(context_id, str):
            raise TypeError("Agent and context ID must be strings")
        if not agent.strip() or not context_id.strip():
            raise ValueError("Agent and context ID must be nonempty")
        if self._contexts is not None:
            self._contexts.add((agent, context_id))

    def subscribe(
        self, callback: Callable[[BackendEvent], Awaitable[None]], *, replay: bool = True
    ) -> Subscription[BackendEvent]:
        """Replay tracked state and attach to live events without a gap.

        The interface's context scope applies to both paths. Agent discovery is unfiltered.
        """
        subscription = self._events.subscribe(callback)
        if replay:
            if self._agents:
                subscription.put(AgentsUpdated(self._agents))
            for update in self._tasks.values():
                subscription.put(update)
                for artifact in update.task.get("artifacts", []):
                    subscription.put(
                        ArtifactUpdated(
                            update.agent,
                            update.task["id"],
                            artifact["artifactId"],
                            artifact,
                            update.revision,
                        )
                    )
            for event in self._connections.values():
                subscription.put(event)
        return subscription

    def offers(self, agent: str, extension: str) -> bool:
        """Whether a connected agent's card lists an extension; False before it is connected."""
        connection = self._registry.connections.get(agent)
        if connection is None:
            return False
        return any(entry.uri == extension for entry in connection.card.capabilities.extensions)

    def snapshot(self, agent: str, task_id: str, *, context_id: str = "") -> dict[str, Any] | None:
        """Read a detached snapshot, optionally verifying context; never access the network.

        Missing Tasks return None; a retained Task in another context raises ValueError.
        """
        update = self._tasks.get((agent, task_id))
        validate_task_reference(update.task if update else None, context_id=context_id)
        return copy.deepcopy(update.task) if update else None

    def task_state(self, agent: str, task_id: str) -> str | None:
        """Read a retained Task's normalized state name without copying the Task."""
        update = self._tasks.get((agent, task_id))
        return state_name(update.task) if update is not None else None

    def context_updates(self, agent: str, context_id: str) -> list[TaskUpdated]:
        """Read detached retained Tasks for a context; no remote discovery is performed."""
        return copy.deepcopy(
            [
                update
                for update in self._tasks.values()
                if update.agent == agent and update.task["contextId"] == context_id
            ]
        )

    async def _update_task(self, agent: str, task: dict[str, Any]) -> None:
        if not self.tracks_context(agent, task["contextId"]):
            return
        key = (agent, task["id"])
        previous = self._tasks.get(key)
        if previous and previous.task["contextId"] != task["contextId"]:
            raise ValueError("A2A Task context changed")
        if previous and previous.task == task:
            return
        self._revision += 1
        update = TaskUpdated(agent, copy.deepcopy(task), self._revision)
        self._tasks[key] = update
        self._events.publish(update)
        before = (
            {a["artifactId"]: a for a in previous.task.get("artifacts", [])} if previous else {}
        )
        after = {a["artifactId"]: a for a in task.get("artifacts", [])}
        for artifact_id in dict.fromkeys([*after, *before]):
            if before.get(artifact_id) != after.get(artifact_id):
                self._events.publish(
                    ArtifactUpdated(
                        agent, task["id"], artifact_id, after.get(artifact_id), update.revision
                    )
                )

    async def _connection_event(self, data: dict[str, Any]) -> None:
        event = ConnectionUpdated(data["agent"], data["taskId"], data["status"])
        key = (event.agent, event.task_id)
        if self._contexts is not None and key not in self._tasks:
            return
        if self._connections.get(key) != event:
            self._connections[key] = event
            self._events.publish(event)

    async def describe(self) -> list[dict[str, Any]]:
        if self._closing:
            raise RuntimeError("Backend interface is closed")
        agents = await self._registry.describe()
        if agents != self._agents:
            self._agents = copy.deepcopy(agents)
            self._events.publish(AgentsUpdated(agents))
        return copy.deepcopy(agents)

    async def send_message(
        self,
        agent: str,
        message: str | dict[str, Any],
        *,
        context_id: str = "",
        task_id: str = "",
        skill: str = "",
        metadata: Mapping[str, Any] | None = None,
        operation_id: str | None = None,
        message_id: str = "",
    ) -> dict[str, Any]:
        """Submit text or an A2A Message dictionary; return its Task or Message result.

        Additional metadata is merged by key while preserving the message's skill.
        An explicit skill selects the Agent Card skill to use. Embedded context/task
        IDs must agree with explicit arguments. The transport generates missing message IDs.
        If a timeout, disconnect or server error leaves acceptance unconfirmed,
        SendMessageTimeoutError carries the original wire message_id.
        Omitting both IDs creates new work; its returned context is automatically tracked.
        Explicit IDs never expand the tracking scope. A supplied context must match
        the returned result; a task/context pair is verified before sending.
        """
        if isinstance(message, dict):
            context_id, task_id = message_ids(message, context_id, task_id)
        return await self._command(
            "send_message",
            agent,
            operation_id,
            message=message,
            context_id=context_id,
            task_id=task_id,
            skill=skill,
            metadata=metadata,
            **({"message_id": message_id} if message_id else {}),
        )

    async def get_task(
        self, agent: str, task_id: str, *, context_id: str = "", operation_id: str | None = None
    ) -> dict[str, Any]:
        """Read a Task, optionally checking its expected context before publishing it.

        context_id is a local assertion, not an A2A GetTask request field. This does
        not enroll the context; tracking still follows the shared backend scope.
        """
        return await self._command(
            "get_task", agent, operation_id, task_id=task_id, context_id=context_id
        )

    async def cancel_task(
        self, agent: str, task_id: str, *, context_id: str = "", operation_id: str | None = None
    ) -> dict[str, Any]:
        """Cancel a Task, checking an optional expected context before cancellation."""
        return await self._command(
            "cancel_task", agent, operation_id, task_id=task_id, context_id=context_id
        )

    async def _command(
        self, method: str, agent: str, operation_id: str | None, **arguments: Any
    ) -> dict[str, Any]:
        if self._closing:
            raise RuntimeError("Backend interface is closed")
        known = self._tasks.get((agent, arguments.get("task_id", "")))
        validate_task_reference(
            known.task if known else None, context_id=arguments.get("context_id", "")
        )
        operation = asyncio.create_task(
            self._execute(method, agent, operation_id or uuid.uuid4().hex, arguments)
        )
        self._operations.add(operation)
        operation.add_done_callback(self._finished)
        return await asyncio.shield(operation)

    def _finished(self, operation: asyncio.Task) -> None:
        self._operations.discard(operation)
        if not operation.cancelled():
            operation.exception()  # Retrieve errors even if the original waiter left.

    async def _execute(
        self, method: str, agent: str, operation_id: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            connection = await self._registry.connection(agent)
            result = await connection.command(method, **arguments)
            data = result[result["kind"]]
            validate_task_reference(
                data,
                task_id=arguments.get("task_id", "") if result["kind"] == "task" else "",
                context_id=arguments.get("context_id", ""),
            )
            if (
                self._contexts is not None
                and method == "send_message"
                and not (arguments.get("context_id") or arguments.get("task_id"))
                and data.get("contextId")
            ):
                self.track_context(agent, data["contextId"])
            if result["kind"] == "task":
                if method == "send_message":
                    previous = self._tasks.get((agent, data["id"]))
                    data = submission_snapshot(data, previous.task if previous else None)
                    result = {"kind": "task", "task": data}
                await self._update_task(agent, data)
        except Exception as error:
            context_id = arguments.get("context_id")
            if (
                self._contexts is None
                or (context_id and self.tracks_context(agent, context_id))
                or (agent, arguments.get("task_id", "")) in self._tasks
                or (method == "send_message" and not (context_id or arguments.get("task_id")))
            ):
                self._events.publish(
                    OperationResolved(
                        operation_id,
                        agent,
                        method,
                        None,
                        type(error).__name__,
                        operation_error(agent, arguments, error),
                    )
                )
            raise
        if self.tracks_context(agent, data.get("contextId", "")):
            self._events.publish(OperationResolved(operation_id, agent, method, result))
        return copy.deepcopy(result)

    async def observe(self, agent: str, task_id: str, *, context_id: str = "") -> dict[str, Any]:
        """Refresh and observe a Task if its context is in scope; never expand the scope.

        context_id verifies Task affiliation. send/get/cancel also observe returned
        Tasks whose contexts are tracked.
        """
        return await self.get_task(agent, task_id, context_id=context_id)

    async def unobserve(self, agent: str, task_id: str, *, context_id: str = "") -> None:
        """Stop local observation without cancelling remote work or erasing snapshots.

        An expected context must match a retained transport snapshot. If the Task is
        unknown, raise ValueError instead of fetching it or stopping an unverified Task.
        """
        if self._closing:
            raise RuntimeError("Backend interface is closed")
        known = self._tasks.get((agent, task_id))
        validate_task_reference(known.task if known else None, context_id=context_id)
        connection = await self._registry.connection(agent)
        async with connection.lock:
            task = connection.snapshots.get(task_id)
            validate_task_reference(task, context_id=context_id)
            if context_id and task is None:
                raise ValueError("Cannot verify context of an unobserved Task")
            connection.unobserved.add(task_id)
            worker = connection.workers.pop(task_id, None)
            if worker is not None:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        await asyncio.gather(*self._operations, return_exceptions=True)
        await self._registry.close()
        await self._events.close()

    async def __aenter__(self) -> "BackendInterface":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()
