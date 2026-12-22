"""Trusted Python workflows compose routing, model stages and streaming execution."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from dataclasses import dataclass, field
from typing import Any

from .plans import PlanProposal, StatusDocument, proposal_plan_item
from .streaming import (
    PlanExecutor,
    PlanRecordNormalizer,
    PlanRecordPreview,
    SessionAgent,
    StreamingEvent,
)

STREAMED_ITEM_GENERATION = (
    "Keep every visual planning record small. Set generate_content=true for each "
    "create_item/update_item, omit final HTML, and let the Worker generate the complete Item. "
    "Use generate_content=false only when this workflow explicitly supplies precomposed content."
)


@dataclass(frozen=True)
class WorkflowContext:
    agent: SessionAgent
    goal: str
    request_id: str | None = None
    values: dict[str, Any] = field(default_factory=dict)
    conversation_language: str | None = None


class Workflow(ABC):
    @abstractmethod
    def run(self, context: WorkflowContext) -> AsyncGenerator[StreamingEvent, None]:
        raise NotImplementedError


@dataclass
class StreamingWorkflow(Workflow):
    granularity: str = "Use focused independently verifiable operations."
    max_items: int | None = None
    concurrency: int | None = None
    renderboard_only: bool = False
    executor_factory: Callable[[WorkflowContext], PlanExecutor] | None = None
    plan_validator: Callable[[PlanProposal, StatusDocument], None] | None = None
    final_plan_validator: Callable[[StatusDocument, str], None] | None = None
    record_normalizer: PlanRecordNormalizer | None = None
    record_schema: dict[str, Any] | None = None
    # Looks at the record the planner is still writing and may admit part of it early.
    record_preview: PlanRecordPreview | None = None
    # False for a Skill whose Items never read or write project files: a request that talks
    # about files is then not held to reading or saving one.
    request_names_files: bool = True

    def __post_init__(self) -> None:
        if any(value is not None and value < 1 for value in (self.max_items, self.concurrency)):
            raise ValueError("Workflow item and concurrency limits must be positive")

    async def run(self, context: WorkflowContext) -> AsyncGenerator[StreamingEvent, None]:
        agent = context.agent
        previous = (
            agent.planning_guidance,
            agent.max_plan_items,
            agent.max_concurrency,
            agent.renderboard_only,
        )
        previous_plan_validator = agent.plan_validator
        previous_final_plan_validator = agent.final_plan_validator
        previous_record_format = (agent.plan_record_normalizer, agent.plan_record_schema)
        previous_record_preview = agent.plan_record_preview
        previous_file_orders = agent.request_names_files
        agent.request_names_files = previous_file_orders and self.request_names_files
        agent.planning_guidance = "\n".join(
            filter(None, (agent.planning_guidance, self.granularity))
        )
        if self.max_items is not None:
            agent.max_plan_items = self.max_items
        if self.concurrency is not None:
            agent.max_concurrency = self.concurrency
        agent.renderboard_only = self.renderboard_only
        if self.plan_validator is not None:
            validator = self.plan_validator

            def validate_plan(items: tuple[Any, ...], document: StatusDocument) -> None:
                validator(
                    PlanProposal(items=tuple(proposal_plan_item(item) for item in items)),
                    document,
                )

            agent.plan_validator = validate_plan
        if self.final_plan_validator is not None:
            agent.final_plan_validator = self.final_plan_validator
        if self.record_normalizer is not None:
            agent.plan_record_normalizer = self.record_normalizer
        if self.record_schema is not None:
            agent.plan_record_schema = self.record_schema
        if self.record_preview is not None:
            agent.plan_record_preview = self.record_preview
        stream = agent.run_streamed(
            request=context.goal,
            _request_id=context.request_id,
            conversation_language=context.conversation_language,
            executor=self.executor_factory(context) if self.executor_factory else None,
        )
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()
            (
                agent.planning_guidance,
                agent.max_plan_items,
                agent.max_concurrency,
                agent.renderboard_only,
            ) = previous
            agent.plan_validator = previous_plan_validator
            agent.final_plan_validator = previous_final_plan_validator
            agent.plan_record_normalizer, agent.plan_record_schema = previous_record_format
            agent.plan_record_preview = previous_record_preview
            agent.request_names_files = previous_file_orders


class RoutedWorkflow(Workflow):
    @abstractmethod
    async def select(self, context: WorkflowContext) -> Workflow:
        raise NotImplementedError

    async def run(self, context: WorkflowContext) -> AsyncGenerator[StreamingEvent, None]:
        selected = await self.select(context)
        stream = selected.run(context)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()


@dataclass
class CodingWorkflow(Workflow):
    """Use the persistent Agent's configured planning and thorough execution policy."""

    renderboard_only: bool = False

    async def run(self, context: WorkflowContext) -> AsyncGenerator[StreamingEvent, None]:
        agent = context.agent
        previous = agent.renderboard_only
        agent.renderboard_only = self.renderboard_only
        stream = agent.run_streamed(
            request=context.goal,
            _request_id=context.request_id,
            conversation_language=context.conversation_language,
        )
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()
            agent.renderboard_only = previous
