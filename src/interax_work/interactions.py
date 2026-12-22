"""Composable single-call, structured-output and classification interactions."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, fields
from typing import Any, Generic, TypeVar, cast

from pydantic import BaseModel

from .agent import Agent
from .interax_model_settings import with_default_reasoning
from .run import RunConfig, Runner
from .run_context import RunContextWrapper
from .stream_events import StreamEvent
from .streaming import _close_native_stream

Output = TypeVar("Output")
StructuredOutput = TypeVar("StructuredOutput", bound=BaseModel)


@dataclass(frozen=True)
class InteractionEvent(Generic[Output]):
    type: str
    value: Output | None = None
    upstream_event: StreamEvent | None = None


class SingleCall(Generic[Output]):
    def __init__(self, agent: Agent[Any], *, max_turns: int = 1) -> None:
        if max_turns < 1:
            raise ValueError("Interaction turn limit must be positive")
        self.agent = _base_agent(agent).clone(
            model_settings=with_default_reasoning(agent.model_settings)
        )
        self.max_turns = max_turns

    def parse(self, output: Any) -> Output:
        return cast(Output, output)

    async def stream(
        self, request: str, *, context: Any = None
    ) -> AsyncIterator[InteractionEvent[Output]]:
        result = Runner.run_streamed(
            self.agent,
            input=request,
            context=context,
            max_turns=self.max_turns,
            run_config=RunConfig(tracing_disabled=True),
        )
        events = result.stream_events()
        try:
            async for event in events:
                yield InteractionEvent(type="model", upstream_event=event)
            if result.interruptions:
                raise RuntimeError("Interaction requires tool approval")
            yield InteractionEvent(type="result", value=self.parse(result.final_output))
        finally:
            await _close_native_stream(result, events)

    async def run(self, request: str, *, context: Any = None) -> Output:
        stream = self.stream(request, context=context)
        try:
            async for event in stream:
                if event.type == "result":
                    return cast(Output, event.value)
        finally:
            await stream.aclose()
        raise RuntimeError("Interaction requires a final result")


def _base_agent(agent: Agent[Any]) -> Agent[Any]:
    return Agent(
        **{entry.name: getattr(agent, entry.name) for entry in fields(Agent) if entry.init}
    )


def _with_output_instructions(agent: Agent[Any], instruction: str) -> Agent[Any]:
    async def instructions(wrapper: RunContextWrapper[Any], worker: Agent[Any]) -> str:
        return (await agent.get_system_prompt(wrapper) or "") + "\n" + instruction

    return _base_agent(agent).clone(instructions=instructions, output_type=str)


class StructuredCall(SingleCall[StructuredOutput]):
    def __init__(self, agent: Agent[Any], schema: type[StructuredOutput]) -> None:
        self.schema = schema
        super().__init__(
            _with_output_instructions(
                agent,
                "Return one JSON object matching this schema: "
                + json.dumps(schema.model_json_schema()),
            )
        )

    def parse(self, output: Any) -> StructuredOutput:
        return self.schema.model_validate_json(str(output))


class ClassificationCall(SingleCall[str]):
    def __init__(self, agent: Agent[Any], labels: tuple[str, ...]) -> None:
        if (
            not labels
            or len(set(labels)) != len(labels)
            or any(not label.strip() for label in labels)
        ):
            raise ValueError("Classification requires unique non-empty labels")
        self.labels = labels
        super().__init__(
            _with_output_instructions(agent, "Return exactly one label from: " + ", ".join(labels))
        )

    def parse(self, output: Any) -> str:
        label = str(output).strip()
        if label not in self.labels:
            raise ValueError(f"Classification requires one of {self.labels}")
        return label
