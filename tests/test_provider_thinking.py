from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Literal, cast

import httpx2
import pytest
from openai import APIConnectionError, AsyncOpenAI, AsyncStream
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import (
    Choice as ChunkChoice,
)
from openai.types.chat.chat_completion_chunk import (
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseIncompleteEvent,
    ResponseOutputMessage,
    ResponseOutputText,
)
from openai.types.shared import Reasoning
from pydantic import BaseModel

from interax_work import AgentOutputSchema, function_tool
from interax_work.config import InteraxConfig, ProviderConfig, build_provider
from interax_work.exceptions import ModelBehaviorError
from interax_work.interax_model_settings import default_model_settings
from interax_work.interax_models import (
    DeepSeekChatCompletionsModel,
    InteraxChatCompletionsModel,
    deepseek_chat_settings,
    native_chat_settings,
    resolve_thinking_mode,
)
from interax_work.model_settings import ModelSettings
from interax_work.models._openai_retry import (
    _build_normalized_error,  # pyright: ignore[reportPrivateUsage]
)
from interax_work.models.chatcmpl_stream_handler import ChatCmplStreamHandler
from interax_work.models.interface import ModelTracing
from interax_work.models.openai_chatcompletions import OpenAIChatCompletionsModel
from interax_work.retry import (
    ModelRetryNormalizedError,
    RetryPolicyContext,
    retry_policies,
    retry_policy_retries_safe_transport_errors,
)


class _StructuredAnswer(BaseModel):
    answer: str


@function_tool
def _lookup_fact(query: str) -> str:
    """Look up one fact."""
    return query


@pytest.mark.parametrize("effort,thinking", [("none", "disabled"), ("low", "enabled")])
def test_thinking_mapping_preserves_settings(effort: Any, thinking: str) -> None:
    settings = ModelSettings(reasoning=Reasoning(effort=effort), extra_body={"custom": 7})
    normalized = deepseek_chat_settings(settings)
    assert normalized.extra_body == {"custom": 7, "thinking": {"type": thinking}}
    assert settings.extra_body == {"custom": 7}
    assert (normalized.reasoning is None) == (effort == "none")
    explicit = ModelSettings(extra_body={"thinking": {"type": "enabled"}})
    assert deepseek_chat_settings(explicit).extra_body == explicit.extra_body


@pytest.mark.parametrize("streamed", [False, True])
async def test_thinking_disabled_reaches_chat_wire(streamed: bool) -> None:
    bodies: list[dict[str, Any]] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        completion = {
            "id": "chat-1",
            "object": "chat.completion",
            "created": 1,
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "42"},
                    "finish_reason": "stop",
                }
            ],
        }
        if streamed:
            chunks: list[dict[str, Any]] = [
                {
                    **completion,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "42"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    **completion,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
            data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            return httpx2.Response(
                200, headers={"content-type": "text/event-stream"}, text=data + "data: [DONE]\n\n"
            )
        return httpx2.Response(200, json=completion)

    transport = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://api.deepseek.com", http_client=transport
        )
        model = DeepSeekChatCompletionsModel(model="deepseek-chat", openai_client=client)
        arguments: dict[str, Any] = {
            "system_instructions": None,
            "input": "6*7",
            "model_settings": ModelSettings(),
            "tools": [],
            "output_schema": None,
            "handoffs": [],
            "tracing": ModelTracing.DISABLED,
        }
        if streamed:
            async for _ in model.stream_response(**arguments):
                pass
        else:
            response = await model.get_response(**arguments)
            assert "42" in str(response.output)
    assert bodies[0]["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in bodies[0]
    assert bodies[0].get("stream", False) == streamed


@pytest.mark.parametrize(
    "api,model,adapted",
    [
        ("chat_completions", "deepseek-v4-flash", True),
        ("chat_completions", "gateway-model", True),
        ("responses", "deepseek-v4-flash", False),
    ],
)
async def test_provider_adapts_every_chat_completions_model(
    api: Any, model: str, adapted: bool
) -> None:
    config = InteraxConfig(
        default_provider="gateway",
        providers={
            "gateway": ProviderConfig(
                api=api, model=model, base_url="https://gateway.example/v1", api_key_env="test-key"
            )
        },
    )
    provider, name = build_provider(config)
    try:
        assert isinstance(provider.get_model(name), InteraxChatCompletionsModel) == adapted
    finally:
        await provider.aclose()


@pytest.mark.parametrize(
    "model,base_url,official,expected",
    [
        ("deepseek-v4-flash", "https://gateway.example", False, "deepseek"),
        ("dashscope/qwen3.8-omni-flash", "https://gateway.example", False, "qwen"),
        ("chat-model", "https://dashscope.aliyuncs.com", False, "qwen"),
        ("gpt-5.1", "https://api.openai.com", True, "openai"),
        ("gateway-model", "https://gateway.example", False, "omit"),
    ],
)
def test_auto_thinking_selects_provider_protocol(
    model: str, base_url: str, official: bool, expected: str
) -> None:
    assert (
        resolve_thinking_mode("auto", model=model, base_url=base_url, official_openai=official)
        == expected
    )


def test_qwen_disables_thinking_with_native_parameter() -> None:
    settings = native_chat_settings(
        ModelSettings(reasoning=Reasoning(effort="none"), extra_body={"custom": 7}), mode="qwen"
    )
    assert settings.extra_body == {"custom": 7, "enable_thinking": False}
    assert settings.reasoning is None


def test_qwen_enables_thinking_for_explicit_effort() -> None:
    settings = native_chat_settings(ModelSettings(reasoning=Reasoning(effort="high")), mode="qwen")
    assert settings.extra_body == {"enable_thinking": True}


def test_openai_none_uses_reasoning_effort_without_proprietary_fields() -> None:
    settings = native_chat_settings(
        ModelSettings(
            reasoning=Reasoning(effort="none"),
            extra_body={"thinking": {"type": "enabled"}, "custom": 7},
        ),
        mode="openai",
    )
    assert settings.extra_body == {"reasoning_effort": "none", "custom": 7}
    assert settings.reasoning is None


@pytest.mark.parametrize("effort", ["low", "high"])
def test_openai_explicit_effort_is_preserved(effort: Literal["low", "high"]) -> None:
    settings = native_chat_settings(
        ModelSettings(
            reasoning=Reasoning(effort=effort),
            extra_body={"thinking": {"type": "enabled"}, "custom": 7},
        ),
        mode="openai",
    )
    assert settings.extra_body == {"reasoning_effort": effort, "custom": 7}
    assert settings.reasoning is None


def _connection_error(cause: Exception) -> APIConnectionError:
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    error = APIConnectionError(request=request)
    error.__cause__ = cause
    return error


def test_default_retry_accepts_immediate_connection_failure() -> None:
    normalized = ModelRetryNormalizedError(is_connection_error=True, is_timeout=False)
    context = RetryPolicyContext(
        error=RuntimeError("transport"),
        attempt=1,
        max_retries=1,
        stream=True,
        normalized=normalized,
    )
    settings = default_model_settings()
    assert settings.retry is not None and settings.retry.max_retries == 1
    assert settings.retry.policy is not None
    assert settings.retry.policy(context)
    assert retry_policy_retries_safe_transport_errors(settings.retry.policy)
    assert retry_policies.network_error()(
        RetryPolicyContext(
            error=RuntimeError("network"),
            attempt=1,
            max_retries=1,
            stream=True,
            normalized=ModelRetryNormalizedError(is_network_error=True),
        )
    )


def test_default_retry_rejects_read_timeout_replay() -> None:
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    error = _connection_error(httpx2.ReadTimeout("slow", request=request))
    normalized = _build_normalized_error(error, retry_after=None)
    assert normalized.is_network_error and normalized.is_timeout
    context = RetryPolicyContext(
        error=error,
        attempt=1,
        max_retries=1,
        stream=True,
        normalized=normalized,
    )
    settings = default_model_settings()
    assert settings.retry is not None and settings.retry.policy is not None
    assert not settings.retry.policy(context)
    assert retry_policies.connection_error()(context) is False


def test_default_retry_accepts_connection_refusal() -> None:
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    error = _connection_error(httpx2.ConnectError("refused", request=request))
    normalized = _build_normalized_error(error, retry_after=None)
    assert normalized.is_connection_error and not normalized.is_timeout
    context = RetryPolicyContext(
        error=error,
        attempt=1,
        max_retries=1,
        stream=True,
        normalized=normalized,
    )
    settings = default_model_settings()
    assert settings.retry is not None and settings.retry.policy is not None
    assert settings.retry.policy(context)


def test_default_retry_rejects_midstream_connection_failure() -> None:
    request = httpx2.Request("POST", "https://gateway.example/v1/chat/completions")
    error = _connection_error(httpx2.RemoteProtocolError("provider closed stream", request=request))
    normalized = _build_normalized_error(error, retry_after=None)
    assert normalized.is_network_error and not normalized.is_connection_error
    context = RetryPolicyContext(
        error=error,
        attempt=1,
        max_retries=1,
        stream=True,
        normalized=normalized,
    )
    settings = default_model_settings()
    assert settings.retry is not None and settings.retry.policy is not None
    assert not settings.retry.policy(context)


@pytest.mark.parametrize("streamed", [False, True])
async def test_qwen_none_reaches_wire_without_openai_only_field(streamed: bool) -> None:
    bodies: list[dict[str, Any]] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        completion = {
            "id": "chat-1",
            "object": "chat.completion",
            "created": 1,
            "model": "qwen3.8-omni-flash",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "42"},
                    "finish_reason": "stop",
                }
            ],
        }
        if streamed:
            chunks: list[dict[str, Any]] = [
                {
                    **completion,
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "42"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    **completion,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
            ]
            data = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=data + "data: [DONE]\n\n",
            )
        return httpx2.Response(200, json=completion)

    transport = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://gateway.example", http_client=transport
        )
        model = InteraxChatCompletionsModel(
            model="dashscope/qwen3.8-omni-flash", openai_client=client
        )
        arguments: dict[str, Any] = {
            "system_instructions": None,
            "input": "6*7",
            "model_settings": ModelSettings(),
            "tools": [],
            "output_schema": None,
            "handoffs": [],
            "tracing": ModelTracing.DISABLED,
        }
        if streamed:
            async for _ in model.stream_response(**arguments):
                pass
        else:
            await model.get_response(**arguments)
    assert bodies[0]["enable_thinking"] is False
    assert "reasoning_effort" not in bodies[0]
    assert "thinking" not in bodies[0]


async def test_compatible_chat_omits_none_reasoning_effort() -> None:
    bodies: list[dict[str, Any]] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "chat-1",
                "object": "chat.completion",
                "created": 1,
                "model": "qwen-flash",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "42"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://gateway.example", http_client=transport
        )
        model = OpenAIChatCompletionsModel(model="qwen-flash", openai_client=client)
        await model.get_response(
            system_instructions=None,
            input="6*7",
            model_settings=ModelSettings(reasoning=Reasoning(effort="none")),
            tools=[],
            output_schema=None,
            handoffs=[],
            tracing=ModelTracing.DISABLED,
        )
    assert "reasoning_effort" not in bodies[0]


async def test_compatible_chat_preserves_explicit_reasoning_effort() -> None:
    bodies: list[dict[str, Any]] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "chat-1",
                "object": "chat.completion",
                "created": 1,
                "model": "reasoning-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "42"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://gateway.example", http_client=transport
        )
        model = OpenAIChatCompletionsModel(model="reasoning-model", openai_client=client)
        await model.get_response(
            system_instructions=None,
            input="6*7",
            model_settings=ModelSettings(reasoning=Reasoning(effort="low")),
            tools=[],
            output_schema=None,
            handoffs=[],
            tracing=ModelTracing.DISABLED,
        )
    assert bodies[0]["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    "base_url,strict_supported",
    [
        ("https://api.deepseek.com", False),
        ("https://api.deepseek.com/beta", True),
    ],
)
async def test_deepseek_chat_uses_json_object_and_valid_tool_strictness(
    base_url: str, strict_supported: bool
) -> None:
    bodies: list[dict[str, Any]] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "chat-1",
                "object": "chat.completion",
                "created": 1,
                "model": "deepseek-chat",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"answer":"42"}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with transport:
        client = AsyncOpenAI(api_key="test", base_url=base_url, http_client=transport)
        model = DeepSeekChatCompletionsModel(model="deepseek-chat", openai_client=client)
        await model.get_response(
            system_instructions=None,
            input="Answer with one JSON object",
            model_settings=ModelSettings(),
            tools=[_lookup_fact],
            output_schema=AgentOutputSchema(_StructuredAnswer),
            handoffs=[],
            tracing=ModelTracing.DISABLED,
        )

    body = bodies[0]
    assert body["response_format"] == {"type": "json_object"}
    assert body["thinking"] == {"type": "disabled"}
    assert "JSON Schema" in body["messages"][0]["content"]
    function = body["tools"][0]["function"]
    if strict_supported:
        assert function["strict"] is True
    else:
        assert "strict" not in function


async def test_non_deepseek_chat_keeps_json_schema_response_format() -> None:
    bodies: list[dict[str, Any]] = []

    async def handle(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "chat-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gateway-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"answer":"42"}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    transport = httpx2.AsyncClient(transport=httpx2.MockTransport(handle))
    async with transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://gateway.example", http_client=transport
        )
        model = InteraxChatCompletionsModel(model="gateway-model", openai_client=client)
        await model.get_response(
            system_instructions=None,
            input="Answer with one JSON object",
            model_settings=ModelSettings(),
            tools=[_lookup_fact],
            output_schema=AgentOutputSchema(_StructuredAnswer),
            handoffs=[],
            tracing=ModelTracing.DISABLED,
        )

    assert bodies[0]["response_format"]["type"] == "json_schema"
    assert bodies[0]["tools"][0]["function"]["strict"] is True


def _initial_stream_response(model: str = "test-model") -> Response:
    return Response(
        id="resp-test",
        created_at=1.0,
        model=model,
        object="response",
        output=[],
        tool_choice="auto",
        top_p=None,
        temperature=None,
        tools=[],
        parallel_tool_calls=False,
    )


async def _chunk_stream(
    chunks: list[ChatCompletionChunk],
) -> AsyncIterator[ChatCompletionChunk]:
    for chunk in chunks:
        yield chunk


async def test_chatcmpl_stream_handler_marks_partial_length_truncation_incomplete() -> None:
    chunks = [
        ChatCompletionChunk(
            id="chat-len-1",
            created=1,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(role="assistant", content="<div>partial"),
                    finish_reason=None,
                )
            ],
        ),
        ChatCompletionChunk(
            id="chat-len-1",
            created=1,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(),
                    finish_reason="length",
                )
            ],
        ),
    ]
    events = [
        event
        async for event in ChatCmplStreamHandler.handle_stream(
            _initial_stream_response(),
            cast(AsyncStream[ChatCompletionChunk], _chunk_stream(chunks)),
            model="test-model",
            raise_on_length_truncation=True,
        )
    ]

    assert not any(isinstance(event, ResponseCompletedEvent) for event in events)
    terminal = events[-1]
    assert isinstance(terminal, ResponseIncompleteEvent)
    assert terminal.response.status == "incomplete"
    assert terminal.response.incomplete_details is not None
    assert terminal.response.incomplete_details.reason == "max_output_tokens"
    assert len(terminal.response.output) == 1
    message = terminal.response.output[0]
    assert isinstance(message, ResponseOutputMessage)
    assert message.status == "incomplete"
    assert isinstance(message.content[0], ResponseOutputText)
    assert message.content[0].text == "<div>partial"


async def test_chatcmpl_stream_handler_marks_partial_tool_call_length_truncation_incomplete() -> (
    None
):
    chunks = [
        ChatCompletionChunk(
            id="chat-len-tool",
            created=1,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(
                        role="assistant",
                        tool_calls=[
                            ChoiceDeltaToolCall(
                                index=0,
                                id="call_1",
                                type="function",
                                function=ChoiceDeltaToolCallFunction(
                                    name="lookup",
                                    arguments='{"query":"trunc',
                                ),
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ],
        ),
        ChatCompletionChunk(
            id="chat-len-tool",
            created=1,
            model="test-model",
            object="chat.completion.chunk",
            choices=[
                ChunkChoice(
                    index=0,
                    delta=ChoiceDelta(),
                    finish_reason="length",
                )
            ],
        ),
    ]
    events = [
        event
        async for event in ChatCmplStreamHandler.handle_stream(
            _initial_stream_response(),
            cast(AsyncStream[ChatCompletionChunk], _chunk_stream(chunks)),
            model="test-model",
            raise_on_length_truncation=True,
        )
    ]

    terminal = events[-1]
    assert isinstance(terminal, ResponseIncompleteEvent)
    assert terminal.response.status == "incomplete"
    assert terminal.response.incomplete_details is not None
    assert terminal.response.incomplete_details.reason == "max_output_tokens"
    assert len(terminal.response.output) == 1
    call = terminal.response.output[0]
    assert isinstance(call, ResponseFunctionToolCall)
    assert call.status == "incomplete"
    assert call.arguments == '{"query":"trunc'


async def test_chatcmpl_stream_response_emits_incomplete_and_raises_model_behavior_error() -> None:
    async def handle(request: httpx2.Request) -> httpx2.Response:
        chunks: list[dict[str, Any]] = [
            {
                "id": "chat-trunc",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gateway-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "<section>cut"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chat-trunc",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gateway-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
            },
        ]
        payload = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=payload + "data: [DONE]\n\n",
        )

    observed: list[Any] = []
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://gateway.example", http_client=transport
        )
        model = OpenAIChatCompletionsModel(model="gateway-model", openai_client=client)
        with pytest.raises(ModelBehaviorError, match="response\\.incomplete.*max_output_tokens"):
            async for event in model.stream_response(
                system_instructions=None,
                input="Generate fragment",
                model_settings=ModelSettings(),
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            ):
                observed.append(event)

    assert any(isinstance(event, ResponseIncompleteEvent) for event in observed)
    incomplete = next(event for event in observed if isinstance(event, ResponseIncompleteEvent))
    assert incomplete.response.status == "incomplete"
    assert incomplete.response.incomplete_details is not None
    assert incomplete.response.incomplete_details.reason == "max_output_tokens"


async def test_chatcmpl_stream_response_empty_length_still_raises_model_behavior_error() -> None:
    async def handle(request: httpx2.Request) -> httpx2.Response:
        chunk: dict[str, Any] = {
            "id": "chat-empty-trunc",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gateway-model",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        }
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://gateway.example", http_client=transport
        )
        model = OpenAIChatCompletionsModel(model="gateway-model", openai_client=client)
        with pytest.raises(
            ModelBehaviorError, match="produced no assistant text, tool call, or refusal"
        ):
            async for _ in model.stream_response(
                system_instructions=None,
                input="Generate fragment",
                model_settings=ModelSettings(),
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            ):
                pass


async def test_chatcmpl_stream_response_emits_incomplete_on_partial_content_filter() -> None:
    async def handle(request: httpx2.Request) -> httpx2.Response:
        chunks: list[dict[str, Any]] = [
            {
                "id": "chat-cf",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gateway-model",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": "<section>partial"},
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chat-cf",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "gateway-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}],
            },
        ]
        payload = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=payload + "data: [DONE]\n\n",
        )

    observed: list[Any] = []
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handle)) as transport:
        client = AsyncOpenAI(
            api_key="test", base_url="https://gateway.example", http_client=transport
        )
        model = OpenAIChatCompletionsModel(model="gateway-model", openai_client=client)
        with pytest.raises(ModelBehaviorError, match="response\\.incomplete.*content_filter"):
            async for event in model.stream_response(
                system_instructions=None,
                input="Generate fragment",
                model_settings=ModelSettings(),
                tools=[],
                output_schema=None,
                handoffs=[],
                tracing=ModelTracing.DISABLED,
            ):
                observed.append(event)

    assert any(isinstance(event, ResponseIncompleteEvent) for event in observed)
    incomplete = next(event for event in observed if isinstance(event, ResponseIncompleteEvent))
    assert incomplete.response.status == "incomplete"
    assert incomplete.response.incomplete_details is not None
    assert incomplete.response.incomplete_details.reason == "content_filter"
    assert isinstance(incomplete.response.output[0], ResponseOutputMessage)
    assert incomplete.response.output[0].status == "incomplete"
