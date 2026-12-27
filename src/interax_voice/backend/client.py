"""Official SDK transport and ordered per-task snapshots for the frontend."""

import asyncio
import copy
import os
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import aclosing
from typing import Any, cast

import httpx
from a2a.client import Client, ClientConfig, ClientFactory
from a2a.client.card_resolver import A2ACardResolver
from a2a.client.errors import A2AClientError, A2AClientTimeoutError
from a2a.types import a2a_pb2 as pb
from a2a.utils.errors import InternalError, InvalidAgentResponseError, UnsupportedOperationError
from google.protobuf.json_format import MessageToDict, ParseDict
from loguru import logger

from a2a_adapters import MESSAGE_IDEMPOTENCY_EXTENSION
from interax_voice.backend.config import A2AConfig
from interax_voice.backend.protocol import (
    TERMINAL,
    SendMessageTimeoutError,
    message_ids,
    state_name,
    submission_snapshot,
    validate_task_reference,
)

Update = Callable[[str, dict[str, Any]], Awaitable[None]]
Event = Callable[[dict[str, Any]], Awaitable[None]]
RECEIPT_RECOVERY_TIMEOUT_S = 3.0


class A2AConnection:
    """One credential scope. Serialize commands and suspend streams around fresh reads."""

    def __init__(
        self,
        name: str,
        http: httpx.AsyncClient,
        card: pb.AgentCard,
        config: A2AConfig,
        update: Update,
        event: Event,
        *,
        stream_http: httpx.AsyncClient | None = None,
        tracks_context: Callable[[str, str], bool] | None = None,
        on_context_created: Callable[[str, str], None] | None = None,
    ):
        self.name, self.http, self.card = name, http, card
        self.stream_http = stream_http
        self.config, self.update, self.event = config, update, event
        self.tracks_context = tracks_context
        self.on_context_created = on_context_created
        self.client: Client = ClientFactory(
            ClientConfig(httpx_client=http, streaming=True, polling=True)
        ).create(card)
        # Dedicated streaming client when a separate stream_http (read=None) is supplied.
        self.subscriber: Client | None = (
            ClientFactory(
                ClientConfig(httpx_client=stream_http, streaming=True, polling=True)
            ).create(card)
            if stream_http is not None
            else None
        )
        # Sending is unary and returns immediately; unary reads keep bounded timeouts.
        self.sender: Client = ClientFactory(
            ClientConfig(httpx_client=http, streaming=False, polling=True)
        ).create(card)
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.workers: dict[str, asyncio.Task] = {}
        self.lock = asyncio.Lock()
        self.closed = False
        self.unobserved: set[str] = set()

    async def _store(self, task: dict[str, Any]) -> bool:
        """Publish and retain a tracked Task; return False for an out-of-scope context."""
        if not task.get("id") or not task.get("contextId"):
            raise ValueError("A2A Task lacks its identity")
        if self.tracks_context is not None and not self.tracks_context(
            self.name, task["contextId"]
        ):
            return False
        await self.update(self.name, copy.deepcopy(task))
        self.snapshots[task["id"]] = task
        return True

    async def _stop_workers(self) -> None:
        workers = list(self.workers.values())
        self.workers.clear()
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    def _start_workers(self) -> None:
        if self.closed:
            return
        for task_id, task in self.snapshots.items():
            if (
                state_name(task) not in TERMINAL
                and task_id not in self.workers
                and task_id not in self.unobserved
            ):
                self.workers[task_id] = asyncio.create_task(self._watch(task_id))

    async def command(
        self,
        method: str,
        *,
        message: str | dict[str, Any] = "",
        context_id: str = "",
        task_id: str = "",
        skill: str = "",
        metadata: Mapping[str, Any] | None = None,
        message_id: str = "",
    ) -> dict[str, Any]:
        """Serialize send/get/cancel and verify references before storing responses.

        get/cancel use context_id only as a local assertion; their wire requests use
        task_id. Unknown task/context pairs are read before mutating remote work.
        """
        if isinstance(message, dict):
            context_id, task_id = message_ids(message, context_id, task_id)
        async with self.lock:
            if self.closed:
                raise RuntimeError("Agent connection is closed")
            known = self.snapshots.get(task_id)
            validate_task_reference(known, context_id=context_id)
            await self._stop_workers()
            try:
                # Cancel/send can mutate remote work. Verify unknown references first,
                # without storing or publishing the preflight response.
                if (
                    task_id
                    and context_id
                    and known is None
                    and method in {"cancel_task", "send_message"}
                ):
                    baseline = await self.client.get_task(pb.GetTaskRequest(id=task_id))
                    validate_task_reference(
                        MessageToDict(baseline), task_id=task_id, context_id=context_id
                    )
                if method == "send_message":
                    if isinstance(message, dict):
                        outgoing = ParseDict(message, pb.Message())
                        if outgoing.role not in (pb.ROLE_USER, pb.ROLE_UNSPECIFIED):
                            raise ValueError("Outgoing Message must have user role")
                        outgoing.role = pb.ROLE_USER
                        if message_id and outgoing.message_id and outgoing.message_id != message_id:
                            raise ValueError("Conflicting messageId")
                        outgoing.message_id = outgoing.message_id or message_id or uuid.uuid4().hex
                        outgoing.context_id = context_id
                        outgoing.task_id = task_id
                        if not outgoing.parts:
                            raise ValueError("Outgoing Message requires parts")
                    else:
                        outgoing = pb.Message(
                            message_id=message_id or uuid.uuid4().hex,
                            role=pb.ROLE_USER,
                            context_id=context_id,
                            task_id=task_id,
                            parts=[pb.Part(text=message, media_type="text/plain")],
                        )
                    if metadata:
                        extra_metadata = dict(metadata)
                        if "skill" in outgoing.metadata:
                            extra_metadata.pop("skill", None)
                        outgoing.metadata.update(extra_metadata)
                    if skill:
                        # Agent Card skill id; services without skill routing ignore it.
                        outgoing.metadata.update({"skill": skill})
                    request = pb.SendMessageRequest(message=outgoing)

                    async def send() -> pb.StreamResponse:
                        async with aclosing(
                            cast(
                                AsyncGenerator[pb.StreamResponse, None],
                                self.sender.send_message(request),
                            )
                        ) as stream:
                            return await anext(stream)

                    try:
                        response = await send()
                    except A2AClientTimeoutError as error:
                        if not any(
                            extension.uri == MESSAGE_IDEMPOTENCY_EXTENSION
                            for extension in self.card.capabilities.extensions
                        ):
                            raise SendMessageTimeoutError(outgoing.message_id) from error
                        # A retry with an identical Message resolves the receipt even when
                        # the first call was still being accepted. Both share one submission.
                        try:
                            async with asyncio.timeout(RECEIPT_RECOVERY_TIMEOUT_S):
                                response = await send()
                        except (
                            TimeoutError,
                            A2AClientError,
                            InternalError,
                            InvalidAgentResponseError,
                        ) as recovery_error:
                            raise SendMessageTimeoutError(outgoing.message_id) from recovery_error
                    except (InternalError, A2AClientError) as error:
                        # The SDK wraps a lost connection in A2AClientError. HTTP rejections
                        # still propagate as failures. Neither case authorizes a second send.
                        if isinstance(error, A2AClientError) and not isinstance(
                            error.__cause__, httpx.TransportError
                        ):
                            raise
                        raise SendMessageTimeoutError(outgoing.message_id) from error
                    if response.HasField("message"):
                        message_data = MessageToDict(response.message)
                        validate_task_reference(message_data, context_id=context_id)
                        if (
                            not (context_id or task_id)
                            and self.on_context_created is not None
                            and message_data.get("contextId")
                        ):
                            self.on_context_created(self.name, message_data["contextId"])
                        return {"kind": "message", "message": message_data}
                    task = response.task
                    if not (context_id or task_id) and self.on_context_created is not None:
                        # Register before publishing the first snapshot or starting its stream.
                        self.on_context_created(self.name, task.context_id)
                elif method == "get_task":
                    task = await self.client.get_task(pb.GetTaskRequest(id=task_id))
                elif method == "cancel_task":
                    task = await self.client.cancel_task(pb.CancelTaskRequest(id=task_id))
                else:
                    raise ValueError(f"Unknown A2A method: {method}")
                snapshot = MessageToDict(task)
                validate_task_reference(snapshot, task_id=task_id, context_id=context_id)
                if method == "send_message":
                    snapshot = submission_snapshot(snapshot, self.snapshots.get(snapshot["id"]))
                self.unobserved.discard(snapshot["id"])
                await self._store(snapshot)
                return {"kind": "task", "task": snapshot}
            finally:
                self._start_workers()

    async def _watch(self, task_id: str) -> None:
        streaming = self.card.capabilities.streaming
        delay = self.config.poll_interval_s
        try:
            while not self.closed:
                try:
                    # Separate GetTask and SubscribeToTask have no shared sequence. Only
                    # a stream's own initial snapshot is a safe baseline for its deltas.
                    if streaming:
                        baseline = None
                        subscriber = self.subscriber or self.client
                        async with aclosing(
                            cast(
                                AsyncGenerator[pb.StreamResponse, None],
                                subscriber.subscribe(pb.SubscribeToTaskRequest(id=task_id)),
                            )
                        ) as stream:
                            async for event in stream:
                                if event.HasField("task"):
                                    if event.task.id != task_id:
                                        raise ValueError("Subscription returned another Task")
                                    baseline = MessageToDict(event.task)
                                elif baseline is None:
                                    streaming = False
                                    break
                                else:
                                    baseline = merge_event(baseline, event)
                                if not await self._store(baseline):
                                    return
                                if state_name(baseline) in TERMINAL:
                                    return
                    # EOF is not completion; obtain the authoritative state even when
                    # the stream closes at input_required/auth_required.
                    task = await self.client.get_task(pb.GetTaskRequest(id=task_id))
                    if task.id != task_id:
                        raise ValueError("GetTask returned another Task")
                    if not await self._store(MessageToDict(task)):
                        return
                    await self.event(
                        {
                            "type": "a2a_connection",
                            "agent": self.name,
                            "taskId": task_id,
                            "status": "connected",
                        }
                    )
                    if state_name(self.snapshots[task_id]) in TERMINAL:
                        return
                    delay = self.config.poll_interval_s
                except Exception as error:
                    try:
                        task = await self.client.get_task(pb.GetTaskRequest(id=task_id))
                        if task.id != task_id:
                            raise ValueError("GetTask returned another Task")
                        if not await self._store(MessageToDict(task)):
                            return
                        if state_name(self.snapshots[task_id]) in TERMINAL:
                            return
                    except Exception:
                        pass
                    if not isinstance(error, UnsupportedOperationError):
                        logger.warning(
                            "A2A {} task {} sync failed: {}",
                            self.name,
                            task_id,
                            type(error).__name__,
                        )
                    await self.event(
                        {
                            "type": "a2a_connection",
                            "agent": self.name,
                            "taskId": task_id,
                            "status": "reconnecting",
                        }
                    )
                    # A broken stream cannot be resumed from its last delta. The next
                    # iteration obtains a new baseline; it never marks the Task failed.
                    delay = min(max(delay * 2, 1.0), 30.0)
                await asyncio.sleep(delay)
        finally:
            self.workers.pop(task_id, None)

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        await self._stop_workers()
        await self.sender.close()
        if self.subscriber is not None:
            await self.subscriber.close()
        await self.client.close()
        if self.stream_http is not None:
            await self.stream_http.aclose()
        await self.http.aclose()


def merge_event(baseline: dict[str, Any], event: pb.StreamResponse) -> dict[str, Any]:
    """Apply ordered events from one stream; unknown append bases require resynchronization."""
    result = copy.deepcopy(baseline)
    data = MessageToDict(event)
    update = data.get("statusUpdate") or data.get("artifactUpdate")
    if not update or update.get("taskId") != baseline["id"]:
        raise ValueError("Unexpected subscription event")
    if update.get("contextId") and update["contextId"] != baseline["contextId"]:
        raise ValueError("Subscription context changed")
    if "statusUpdate" in data:
        result["status"] = update["status"]
    else:
        artifact = update["artifact"]
        artifacts = result.setdefault("artifacts", [])
        existing = next((a for a in artifacts if a["artifactId"] == artifact["artifactId"]), None)
        if update.get("append"):
            if existing is None:
                raise ValueError("Artifact append without a baseline")
            existing.setdefault("parts", []).extend(artifact.get("parts", []))
        elif existing is None:
            artifacts.append(artifact)
        else:
            artifacts[artifacts.index(existing)] = artifact
    return result


class AgentRegistry:
    """Connections scoped to one frontend session; configured names are model-facing IDs."""

    def __init__(
        self,
        config: A2AConfig,
        update: Update,
        event: Event,
        *,
        extensions: set[str] | None = None,
        tracks_context: Callable[[str, str], bool] | None = None,
        on_context_created: Callable[[str, str], None] | None = None,
    ):
        self.config, self.update, self.event = config, update, event
        self.extensions = {MESSAGE_IDEMPOTENCY_EXTENSION, *(extensions or ())}
        self.tracks_context = tracks_context
        self.on_context_created = on_context_created
        self.connections: dict[str, A2AConnection] = {}
        self.closed = False
        self.lock = asyncio.Lock()

    async def connection(self, name: str) -> A2AConnection:
        async with self.lock:
            if self.closed:
                raise RuntimeError("Agent registry is closed")
            if name in self.connections:
                return self.connections[name]
            if name not in self.config.agents:
                raise ValueError(f"Unknown agent: {name}")
            settings = self.config.agents[name]
            headers = {"A2A-Version": "1.0"}
            if settings.token_env:
                token = os.environ.get(settings.token_env)
                if not token:
                    raise ValueError(f"Agent {name} credential is not configured")
                headers["Authorization"] = f"Bearer {token}"
            http = httpx.AsyncClient(headers=headers, timeout=self.config.timeout_s)
            stream_http: httpx.AsyncClient | None = None
            try:
                card = await A2ACardResolver(http, settings.url).get_agent_card()
                extensions = {e.uri for e in card.capabilities.extensions}
                unsupported = {
                    e.uri for e in card.capabilities.extensions if e.required
                } - self.extensions
                if unsupported:
                    raise ValueError("Agent requires unsupported extensions")
                http.headers["A2A-Extensions"] = ",".join(sorted(extensions & self.extensions))
                # Long-lived SSE subscriptions keep connect/write/pool timeouts but disable read
                # timeouts so silent stretches or proxy ping buffering do not sever healthy streams.
                stream_http = httpx.AsyncClient(
                    headers=dict(http.headers),
                    timeout=httpx.Timeout(self.config.timeout_s, read=None),
                )
                connection = A2AConnection(
                    name,
                    http,
                    card,
                    self.config,
                    self.update,
                    self.event,
                    stream_http=stream_http,
                    tracks_context=self.tracks_context,
                    on_context_created=self.on_context_created,
                )
            except BaseException:
                if stream_http is not None:
                    await stream_http.aclose()
                await http.aclose()
                raise
            self.connections[name] = connection
            return connection

    async def describe(self) -> list[dict[str, Any]]:
        agents = []
        for name in self.config.agents:
            try:
                connection = await self.connection(name)
                card = connection.card
                agents.append(
                    {
                        "agent": name,
                        "name": card.name,
                        "description": card.description,
                        "skills": [
                            {
                                "id": s.id,
                                "name": s.name,
                                "description": s.description,
                                "examples": list(s.examples),
                                "input_modes": list(s.input_modes or card.default_input_modes),
                                "output_modes": list(s.output_modes or card.default_output_modes),
                            }
                            for s in card.skills
                        ],
                    }
                )
            except Exception:
                agents.append({"agent": name, "status": "unavailable"})
        return agents

    async def close(self) -> None:
        async with self.lock:
            if self.closed:
                return
            self.closed = True
            await asyncio.gather(*(c.close() for c in self.connections.values()))
