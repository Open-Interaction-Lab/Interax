"""Trusted, skill-local Agent construction and Session lifecycle hooks."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import re
import sys
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from .config import AgentConfig, InteraxConfig, build_agent, load_example_config
from .models.openai_provider import OpenAIProvider
from .registry import AgentRegistry
from .skills import Skill
from .streaming import SessionAgent, StreamingEvent
from .workflows import CodingWorkflow, StreamingWorkflow, Workflow, WorkflowContext


class SessionExample:
    """Persistent root Agent lifecycle with a replaceable workflow and Agent registry."""

    def __init__(
        self, config: InteraxConfig, *, workspace_parent: Path, agent_type: str = "streaming"
    ) -> None:
        self.config = config
        self.workspace_parent = workspace_parent
        self.agent_type = agent_type
        self.application_name: str | None = None
        self.agent: SessionAgent | None = None
        self.workspace_root: Path | None = None
        self.provider: OpenAIProvider | None = None

    def registry(self) -> AgentRegistry:
        return AgentRegistry()

    def initialize(self) -> SessionAgent:
        if self.agent is None:
            root_agent = (
                self.config.agents.get("session")
                or self.config.agents.get("default")
                or next(iter(self.config.agents.values()), AgentConfig())
            )
            root_agent = root_agent.model_copy(
                update={
                    "type": self.agent_type,
                    "name": f"{self.agent_type.title()} Agent",
                }
            )
            config = self.config.model_copy(update={"agents": {"session": root_agent}})
            self.agent, self.provider = build_agent(
                config,
                "session",
                workspace_parent=self.workspace_parent,
                workspace_root=self.workspace_root,
                registry=self.registry(),
            )
        return self.agent

    def build_workflow(self) -> Workflow:
        agent = self.initialize()
        return (
            CodingWorkflow()
            if agent.agent_type == "coding"
            else StreamingWorkflow(
                max_items=agent.max_plan_items,
                concurrency=agent.max_concurrency,
            )
        )

    async def delegate(
        self, goal: str, *, request_id: str | None = None, conversation_language: str | None = None
    ) -> AsyncIterator[StreamingEvent]:
        context = WorkflowContext(
            self.initialize(), goal, request_id, conversation_language=conversation_language
        )
        stream = self.build_workflow().run(context)
        try:
            async for event in stream:
                yield event
        finally:
            await stream.aclose()

    async def restore_item(self, page_id: int, item_id: str, revision: int) -> int:
        return await self.initialize().restore_item(page_id, item_id, revision)

    async def close(self) -> None:
        if self.provider is not None:
            await self.provider.aclose()
            self.provider = None


class SkillExample(SessionExample):
    """One skill's domain workflow, instantiated once for each persistent Session."""

    workflow: str = ""

    def __init__(
        self,
        skill: Skill,
        config: InteraxConfig,
        *,
        workspace_parent: Path,
    ) -> None:
        self.skill = skill
        self.config = config
        self.workspace_parent = workspace_parent
        super().__init__(config, workspace_parent=workspace_parent)
        self.agent_type_override: str | None = None

    def registry(self) -> AgentRegistry:
        """Supply skill-local StreamingAgent factories for the configured Agent type."""
        return AgentRegistry()

    def build_workflow(self) -> Workflow:
        """Compose domain stages and routing in trusted Python."""
        return StreamingWorkflow()

    def configure_agent(self, agent: SessionAgent) -> None:
        """Attach domain tools, MCP servers and workflow instructions to this Agent."""
        if self.workflow:
            agent.instructions = (
                (agent.instructions or self.skill.read("SKILL.md")) + "\n\n" + self.workflow
            )

    def initialize(self) -> SessionAgent:
        """Create the skill's Agent, workspace and STATUS with on-demand visual materials."""
        if self.agent is not None:
            return self.agent
        config = load_example_config(
            self.config, self.skill.root / "config.toml", agent_name=self.skill.name
        )
        selected = config.agents[self.skill.name]
        if self.agent_type_override is not None:
            selected.type = self.agent_type_override
        selected.application_name = self.application_name
        if selected.skill_name != self.skill.name:
            raise ValueError("Skill configuration must select its owning skill")
        if selected.skill_root is None or Path(selected.skill_root) != self.skill.root.parent:
            raise ValueError("Skill configuration must select its owning skill root")
        agent, provider = build_agent(
            config,
            self.skill.name,
            workspace_parent=self.workspace_parent,
            workspace_root=self.workspace_root,
            registry=self.registry(),
        )
        self.provider = provider
        self.configure_agent(agent)
        self.agent = agent
        return agent


def load_skill_example(
    root: str | Path,
    name: str,
    config: InteraxConfig,
    *,
    workspace_parent: str | Path,
) -> SkillExample:
    """Load a deployment-owned example module selected by a validated skill name."""
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name) is None:
        raise ValueError("Skill names use letters, numbers, hyphens and underscores")
    skill_root = Path(root).resolve()
    directory = skill_root / name
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"Skill directory is absent: {name}")
    skill = Skill(directory)
    module_path = directory / "example.py"
    if module_path.is_symlink() or not module_path.is_file():
        raise ValueError(f"Skill example.py is absent: {name}")
    digest = hashlib.sha256(str(module_path).encode()).hexdigest()[:24]
    module_name = f"_interax_skill_{digest}"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, module_path)
        if spec is None or spec.loader is None:
            raise ValueError(f"Skill module requires a Python loader: {name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(module_name, None)
            raise
    factory: Any = getattr(module, "Example", None)
    if not inspect.isclass(factory) or not issubclass(factory, SkillExample):
        raise TypeError("Skill example.py must export Example extending SkillExample")
    return factory(skill, config, workspace_parent=Path(workspace_parent))
