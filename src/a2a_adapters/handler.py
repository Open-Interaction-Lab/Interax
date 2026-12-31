"""SDK RequestHandler binding the standard operations to Interax task ownership."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import aclosing

from a2a.server.context import ServerCallContext
from a2a.server.events import Event
from a2a.server.request_handlers import RequestHandler
from a2a.types import (
    AgentCard,
    CancelTaskRequest,
    DeleteTaskPushNotificationConfigRequest,
    GetExtendedAgentCardRequest,
    GetTaskPushNotificationConfigRequest,
    GetTaskRequest,
    ListTaskPushNotificationConfigsRequest,
    ListTaskPushNotificationConfigsResponse,
    ListTasksRequest,
    ListTasksResponse,
    Message,
    SendMessageRequest,
    SubscribeToTaskRequest,
    Task,
    TaskPushNotificationConfig,
)
from a2a.utils.errors import (
    ContentTypeNotSupportedError,
    ExtendedAgentCardNotConfiguredError,
    PushNotificationNotSupportedError,
)
from a2a.utils.proto_utils import validate_proto_required_fields
from a2a.utils.task import apply_history_length, validate_history_length, validate_page_size

from .artifacts import HTML_EXTENSION
from .inputs import parse_input
from .notifications import EXTENSION, MEDIA_TYPE
from .runtime import AdapterRuntime


class InteraxRequestHandler(RequestHandler):
    """The SDK owns wire formats; this handler owns execution routing."""

    def __init__(self, runtime: AdapterRuntime) -> None:
        self.runtime = runtime

    async def on_get_task(self, params: GetTaskRequest, context: ServerCallContext) -> Task:
        validate_proto_required_fields(params)
        validate_history_length(params)
        return apply_history_length(await self.runtime.get(params.id), params)

    async def on_list_tasks(
        self, params: ListTasksRequest, context: ServerCallContext
    ) -> ListTasksResponse:
        validate_proto_required_fields(params)
        validate_history_length(params)
        if params.HasField("page_size"):
            validate_page_size(params.page_size)

        page = await self.runtime.store.tasks.list(params, self.runtime.store.context)
        for task in page.tasks:
            if not params.include_artifacts:
                task.ClearField("artifacts")
            limited = apply_history_length(task, params)
            if limited is not task:
                task.CopyFrom(limited)
        return page

    async def on_cancel_task(self, params: CancelTaskRequest, context: ServerCallContext) -> Task:
        validate_proto_required_fields(params)
        return await self.runtime.durable(self.runtime.cancel(params.id))

    def _validate_output_extensions(
        self, params: SendMessageRequest, context: ServerCallContext
    ) -> None:
        """Required media types follow enabled extensions, independently of the profile."""
        if parse_input(params.message).skill_hint == "quick-answer":
            return
        modes = set(params.configuration.accepted_output_modes)
        for extension, media_type in (
            (EXTENSION, MEDIA_TYPE),
            (HTML_EXTENSION, "application/json"),
            *(
                (publisher.uri, publisher.media_type)
                for publisher in self.runtime.artifact_publishers
            ),
        ):
            if extension in context.requested_extensions and modes and media_type not in modes:
                raise ContentTypeNotSupportedError(f"{extension} requires {media_type}")

    async def on_message_send(
        self, params: SendMessageRequest, context: ServerCallContext
    ) -> Task | Message:
        self._validate_output_extensions(params, context)
        task = await self.runtime.durable(
            self.runtime.send(params, frozenset(context.requested_extensions))
        )
        if isinstance(task, Message):
            return task
        if not params.configuration.return_immediately:
            async with aclosing(self.runtime.watch(task.id)) as events:
                async for _ in events:
                    pass
            task = await self.runtime.get(task.id)
        return apply_history_length(task, params.configuration)

    async def on_message_send_stream(
        self, params: SendMessageRequest, context: ServerCallContext
    ) -> AsyncGenerator[Event, None]:
        self._validate_output_extensions(params, context)
        task = await self.runtime.durable(
            self.runtime.send(params, frozenset(context.requested_extensions))
        )
        if isinstance(task, Message):
            yield task
            return
        async with aclosing(self.runtime.watch(task.id)) as events:
            async for event in events:
                yield (
                    apply_history_length(event, params.configuration)
                    if isinstance(event, Task)
                    else event
                )

    async def on_subscribe_to_task(
        self, params: SubscribeToTaskRequest, context: ServerCallContext
    ) -> AsyncGenerator[Event, None]:
        validate_proto_required_fields(params)
        async with aclosing(self.runtime.watch(params.id, require_active=True)) as events:
            async for event in events:
                yield event

    async def on_create_task_push_notification_config(
        self, params: TaskPushNotificationConfig, context: ServerCallContext
    ) -> TaskPushNotificationConfig:
        raise PushNotificationNotSupportedError()

    async def on_get_task_push_notification_config(
        self, params: GetTaskPushNotificationConfigRequest, context: ServerCallContext
    ) -> TaskPushNotificationConfig:
        raise PushNotificationNotSupportedError()

    async def on_list_task_push_notification_configs(
        self, params: ListTaskPushNotificationConfigsRequest, context: ServerCallContext
    ) -> ListTaskPushNotificationConfigsResponse:
        raise PushNotificationNotSupportedError()

    async def on_delete_task_push_notification_config(
        self, params: DeleteTaskPushNotificationConfigRequest, context: ServerCallContext
    ) -> None:
        raise PushNotificationNotSupportedError()

    async def on_get_extended_agent_card(
        self, params: GetExtendedAgentCardRequest, context: ServerCallContext
    ) -> AgentCard:
        raise ExtendedAgentCardNotConfiguredError()
