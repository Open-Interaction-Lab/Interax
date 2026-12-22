"""Persistent deep work and immediate questions built on the migrated Agent runtime."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, ClassVar

from .agent import Agent
from .coding_prompts import CODING_INSTRUCTIONS, PLANNING_INSTRUCTIONS
from .interactions import InteractionEvent, SingleCall
from .interax_model_settings import default_model_settings, with_default_reasoning
from .model_settings import ModelSettings
from .models.openai_chatcompletions import OpenAIChatCompletionsModel
from .streaming import SessionAgent
from .tools_extra import external_tools
from .web_tools import WebToolRuntime, web_research_instructions


@dataclass
class CodingAgent(SessionAgent):
    """Plan a coherent solution, then solve and verify substantial work units."""

    agent_type: ClassVar[str] = "coding"
    execution_during_planning: bool = False
    planning_instructions: str = (
        PLANNING_INSTRUCTIONS
        + """
Plan a complete solution before execution. Use substantial coherent work units when they improve
correctness. Include investigation, implementation and verification as appropriate to the request.
Group closely related file edits in one unit and declare every file the worker will access.
For a direct question use one text-only unit with files=[] and resources=[].
The host begins execution after planning_finished. Prioritize complete, evidence-based results.
"""
    )
    worker_instructions: str = (
        CODING_INSTRUCTIONS
        + """
Resolve the assigned work thoroughly. Inspect relevant files, implement the complete change,
exercise available verification capabilities and report evidence and concrete limitations.
Your final response becomes the PlanItem abstract visible to the user. Include the actual answer
for text questions, and the delivered behavior and verification evidence for coding work.
"""
    )


@dataclass
class QuickAgent(Agent[Any]):
    """Immediate streamed questions with request-local context and configurable tools."""

    instructions: str = (
        "Answer this request efficiently. Use available tools when needed and support results "
        "with evidence. Give a concise, direct answer."
    )
    model_settings: ModelSettings = field(default_factory=default_model_settings)
    max_turns: int = 20
    web_runtime: WebToolRuntime | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.model_settings = with_default_reasoning(self.model_settings)
        super().__post_init__()
        if self.max_turns < 1:
            raise ValueError("QuickAgent turn limit must be positive")
        if self.web_runtime is not None:
            requested = {"web_search", "web_fetch"}
            existing_tools = {getattr(tool, "name", None) for tool in self.tools}
            self.tools = [
                *self.tools,
                *(
                    tool
                    for tool in external_tools(
                        requested,
                        web_runtime=self.web_runtime,
                        chat_completions=isinstance(self.model, OpenAIChatCompletionsModel),
                    )
                    if getattr(tool, "name", None) not in existing_tools
                ),
            ]
        web_text = web_research_instructions(
            {tool.name for tool in self.tools if hasattr(tool, "name")},
            role="quick",
        )
        if web_text:
            self.instructions = self.instructions.rstrip() + "\n\n" + web_text

    def interaction(self) -> SingleCall[str]:
        return SingleCall(self, max_turns=self.max_turns)

    async def run(self, request: str, *, context: Any = None) -> str:
        return await self.interaction().run(request, context=context)

    async def stream(
        self, request: str, *, context: Any = None
    ) -> AsyncIterator[InteractionEvent[str]]:
        stream = self.interaction().stream(request, context=context)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()
