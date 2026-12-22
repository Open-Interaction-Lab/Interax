"""Provider-specific settings over the migrated Chat Completions transport."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import replace
from typing import Any, Literal
from urllib.parse import urlsplit

from openai import BadRequestError
from openai.types.responses.response_prompt_param import ResponsePromptParam

from .agent_output import AgentOutputSchemaBase
from .handoffs import Handoff
from .interax_model_settings import with_default_reasoning
from .items import ModelResponse, TResponseInputItem, TResponseStreamEvent
from .model_settings import ModelSettings
from .models.interface import ModelTracing
from .models.openai_chatcompletions import OpenAIChatCompletionsModel
from .models.openai_client_utils import is_official_openai_client
from .tool import Tool

ThinkingMode = Literal["auto", "native", "deepseek", "qwen", "openai", "omit"]


def resolve_thinking_mode(
    mode: ThinkingMode,
    *,
    model: str,
    base_url: str,
    official_openai: bool = False,
) -> ThinkingMode:
    """Resolve ``auto`` into the provider-native thinking protocol.

    Model names are meaningful across OpenAI-compatible gateways. DeepSeek exposes a
    ``thinking`` object, DashScope/Qwen exposes ``enable_thinking``, and OpenAI accepts
    ``reasoning_effort``. Unknown providers receive no proprietary field; the shared
    ``effort=none`` setting remains the framework's low-latency default.
    """
    if mode != "auto":
        return mode
    normalized_model = model.lower()
    host = base_url.lower()
    if "deepseek" in normalized_model or "deepseek.com" in host:
        return "deepseek"
    if "qwen" in normalized_model or "dashscope" in normalized_model or "dashscope" in host:
        return "qwen"
    if official_openai:
        return "openai"
    return "omit"


def deepseek_chat_settings(
    settings: ModelSettings, *, mode: ThinkingMode = "auto"
) -> ModelSettings:
    """Translate Interax's latency default into provider-native thinking controls.

    ``omit`` sends no provider-specific field, which works with OpenAI-compatible gateways
    that reject unknown parameters. ``native`` always sends DeepSeek's ``thinking`` switch.
    ``auto`` sends the switch for direct DeepSeek endpoints and omits it elsewhere; a gateway
    that advertises DeepSeek through another model name can opt into ``native`` explicitly.
    """
    settings = with_default_reasoning(settings)
    extra = dict(settings.extra_body or {})
    effort = settings.reasoning.effort if settings.reasoning else "none"
    if mode != "omit" and "thinking" not in extra:
        extra["thinking"] = {"type": "disabled" if effort == "none" else "enabled"}
    return replace(
        settings,
        extra_body=extra or None,
        reasoning=None if effort == "none" else settings.reasoning,
    )


def native_chat_settings(settings: ModelSettings, *, mode: ThinkingMode) -> ModelSettings:
    """Apply one resolved provider protocol without leaking unsupported wire fields."""
    settings = with_default_reasoning(settings)
    if mode == "omit":
        return replace(settings, reasoning=None)
    if mode == "qwen":
        effort = settings.reasoning.effort if settings.reasoning else "none"
        extra = dict(settings.extra_body or {})
        extra.setdefault("enable_thinking", effort != "none")
        return replace(settings, extra_body=extra, reasoning=None)
    if mode == "openai":
        effort = settings.reasoning.effort if settings.reasoning else "none"
        extra = dict(settings.extra_body or {})
        extra.pop("thinking", None)
        extra.pop("enable_thinking", None)
        extra["reasoning_effort"] = effort
        return replace(settings, extra_body=extra or None, reasoning=None)
    return deepseek_chat_settings(settings, mode=mode)


def _unsupported_thinking(error: BadRequestError) -> bool:
    message = str(error).lower()
    return any(field in message for field in ("thinking", "enable_thinking")) and (
        "unsupported" in message or "does not support" in message
    )


def _without_thinking_fields(settings: ModelSettings) -> ModelSettings:
    extra = {
        key: value
        for key, value in (settings.extra_body or {}).items()
        if key not in {"thinking", "enable_thinking", "reasoning_effort"}
    }
    return replace(settings, extra_body=extra or None, reasoning=None)


class InteraxChatCompletionsModel(OpenAIChatCompletionsModel):
    def __init__(self, *args: Any, thinking_mode: ThinkingMode = "auto", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.thinking_mode = thinking_mode

    def _settings(self, settings: ModelSettings) -> ModelSettings:
        return native_chat_settings(settings, mode=self._protocol_mode())

    def _protocol_mode(self) -> ThinkingMode:
        client = self._get_client()
        return resolve_thinking_mode(
            self.thinking_mode,
            model=str(self.model),
            base_url=str(client.base_url),
            official_openai=is_official_openai_client(client),
        )

    def _convert_response_format(self, output_schema: AgentOutputSchemaBase | None) -> Any:
        if (
            output_schema is not None
            and not output_schema.is_plain_text()
            and self._protocol_mode() == "deepseek"
        ):
            return {"type": "json_object"}
        return super()._convert_response_format(output_schema)

    def _prepare_chat_messages(
        self,
        messages: list[Any],
        output_schema: AgentOutputSchemaBase | None,
        response_format: Any,
    ) -> list[Any]:
        if (
            output_schema is None
            or output_schema.is_plain_text()
            or not isinstance(response_format, dict)
            or response_format.get("type") != "json_object"
        ):
            return messages

        instruction = (
            "Return one valid JSON object without Markdown fencing. It must match this "
            "JSON Schema exactly: "
            + json.dumps(output_schema.json_schema(), ensure_ascii=False, separators=(",", ":"))
        )
        prepared = [dict(message) for message in messages]
        for message in prepared:
            if message.get("role") != "system":
                continue
            content = message.get("content")
            if isinstance(content, str):
                message["content"] = f"{content}\n\n{instruction}" if content else instruction
            elif isinstance(content, list):
                message["content"] = [*content, {"type": "text", "text": instruction}]
            else:
                message["content"] = instruction
            return prepared
        prepared.insert(0, {"role": "system", "content": instruction})
        return prepared

    def _prepare_chat_tools(self, tools: list[Any]) -> list[Any]:
        if self._protocol_mode() != "deepseek":
            return tools
        path = urlsplit(str(self._get_client().base_url)).path.rstrip("/")
        if path == "/beta" or path.startswith("/beta/"):
            return tools

        prepared: list[Any] = []
        for tool in tools:
            if not isinstance(tool, dict):
                prepared.append(tool)
                continue
            function = tool.get("function")
            if not isinstance(function, dict) or "strict" not in function:
                prepared.append(tool)
                continue
            prepared.append(
                {
                    **tool,
                    "function": {key: value for key, value in function.items() if key != "strict"},
                }
            )
        return prepared

    async def get_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> ModelResponse:
        settings = self._settings(model_settings)
        try:
            return await super().get_response(
                system_instructions,
                input,
                settings,
                tools,
                output_schema,
                handoffs,
                tracing,
                previous_response_id,
                conversation_id,
                prompt,
            )
        except BadRequestError as error:
            if not _unsupported_thinking(error):
                raise
            fallback = _without_thinking_fields(settings)
            return await super().get_response(
                system_instructions,
                input,
                fallback,
                tools,
                output_schema,
                handoffs,
                tracing,
                previous_response_id,
                conversation_id,
                prompt,
            )

    async def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: ResponsePromptParam | None = None,
    ) -> AsyncIterator[TResponseStreamEvent]:
        settings = self._settings(model_settings)
        stream = super().stream_response(
            system_instructions,
            input,
            settings,
            tools,
            output_schema,
            handoffs,
            tracing,
            previous_response_id,
            conversation_id,
            prompt,
        )
        try:
            async for event in stream:
                yield event
        except BadRequestError as error:
            if not _unsupported_thinking(error):
                raise
            await stream.aclose()
            fallback = _without_thinking_fields(settings)
            retry = super().stream_response(
                system_instructions,
                input,
                fallback,
                tools,
                output_schema,
                handoffs,
                tracing,
                previous_response_id,
                conversation_id,
                prompt,
            )
            try:
                async for event in retry:
                    yield event
            finally:
                await retry.aclose()
        finally:
            await stream.aclose()


class DeepSeekChatCompletionsModel(InteraxChatCompletionsModel):
    """Backward-compatible name for the DeepSeek protocol adapter."""
