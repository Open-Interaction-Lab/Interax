from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import httpx2
import pytest
from openai import APIConnectionError
from openai.types.responses import ResponseTextDeltaEvent
from pydantic import BaseModel

from interax_work import Agent, ClassificationCall, SingleCall, StreamingAgent, StructuredCall
from interax_work.items import TResponseStreamEvent
from interax_work.testing import ModelStep, ScriptedModel, assistant_message
from interax_work.testing.model import ModelCall


def _connection_error() -> APIConnectionError:
    request = httpx2.Request("POST", "https://provider.example/v1/chat")
    error = APIConnectionError(request=request)
    error.__cause__ = httpx2.ConnectError("connection refused", request=request)
    return error


async def test_single_call_streams_and_parses_with_one_turn() -> None:
    class UppercaseCall(SingleCall[str]):
        def parse(self, output: object) -> str:
            return str(output).upper()

    model = ScriptedModel([[assistant_message("hello")]])
    call = UppercaseCall(Agent(name="one", model=model))
    events = [event async for event in call.stream("Greet")]
    assert events[0].type == "model"
    assert events[-1].value == "HELLO"
    assert len(model.calls) == 1
    assert model.calls[0].model_settings.reasoning is not None
    assert model.calls[0].model_settings.reasoning.effort == "none"
    assert model.calls[0].model_settings.retry is not None
    assert model.calls[0].model_settings.retry.max_retries == 1


async def test_single_call_retries_one_safe_transport_failure() -> None:
    model = ScriptedModel([ModelStep(error=_connection_error()), [assistant_message("ready")]])
    call = SingleCall[str](Agent(name="retry", model=model))

    assert await call.run("Answer") == "ready"
    assert len(model.calls) == 2
    model.assert_complete()


async def test_single_call_transport_retry_is_bounded() -> None:
    model = ScriptedModel(
        [ModelStep(error=_connection_error()), ModelStep(error=_connection_error())]
    )

    with pytest.raises(APIConnectionError):
        await SingleCall[str](Agent(name="bounded", model=model)).run("Answer")
    assert len(model.calls) == 2
    model.assert_complete()


async def test_single_call_does_not_replay_after_visible_stream_output() -> None:
    async def interrupted(_call: ModelCall) -> AsyncIterator[TResponseStreamEvent]:
        yield ResponseTextDeltaEvent(
            type="response.output_text.delta",
            item_id="partial",
            output_index=0,
            content_index=0,
            delta="partial",
            logprobs=[],
            sequence_number=0,
        )
        raise _connection_error()

    model = ScriptedModel([ModelStep.stream(interrupted), [assistant_message("ready")]])

    with pytest.raises(APIConnectionError):
        await SingleCall[str](Agent(name="visible", model=model)).run("Answer")
    assert len(model.calls) == 1
    assert model.remaining_steps == 1


async def test_structured_and_classification_contracts() -> None:
    class Route(BaseModel):
        medium: str

    model = ScriptedModel([[assistant_message('{"medium":"browser"}')]])
    result = await StructuredCall(Agent(name="structure", model=model), Route).run("Choose")
    assert result.medium == "browser"
    assert '"properties"' in (model.calls[0].system_instructions or "")
    invalid = ScriptedModel([[assistant_message("unknown")]])
    with pytest.raises(ValueError, match="Classification"):
        await ClassificationCall(Agent(name="route", model=invalid), ("browser", "video")).run(
            "Choose"
        )


async def test_classification_reuses_streaming_agent_provider_without_new_workspace(
    tmp_path: Path,
) -> None:
    model = ScriptedModel([[assistant_message("browser")]])
    agent = StreamingAgent(name="parent", model=model, workspace_parent=tmp_path)
    before = set(tmp_path.iterdir())
    assert await ClassificationCall(agent, ("browser", "video")).run("Choose") == "browser"
    assert set(tmp_path.iterdir()) == before
    assert agent.read_status().request_history == ()
