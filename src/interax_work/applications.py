"""Explicit application registration for persistent Interax Sessions.

An application is the deployment-owned composition boundary.  It chooses a root Agent
type, optional Skill, workflow, tools, MCP/Computer capabilities and configuration
hooks.  Applications do not need to live in a Skill directory; Skills are one supported
source of domain material and workflow code.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .capabilities import CapabilityConfig
from .config import InteraxConfig
from .skill_runtime import SessionExample, load_skill_example
from .skills import Skill
from .streaming import SessionAgent
from .tool import Tool

ApplicationFactory = Callable[[InteraxConfig, Path, str, Path], SessionExample]
AgentConfigurer = Callable[[SessionAgent], None]


@dataclass(frozen=True)
class AgentApplication:
    """One deployable Session composition.

    ``configure`` runs once after the root Agent and workspace exist.  It may attach
    application-owned tools, MCP servers or instructions.  Capabilities declared here
    override the deployment default for Sessions created from this application.
    """

    name: str
    description: str = ""
    agent_type: Literal["streaming", "coding"] = "streaming"
    skill: str | None = None
    tools: tuple[Tool, ...] = ()
    capabilities: CapabilityConfig | None = None
    example_factory: ApplicationFactory | None = field(default=None, repr=False, compare=False)
    configure: AgentConfigurer | None = field(default=None, repr=False, compare=False)
    quick_instructions: str | None = None
    quick_tools: tuple[Tool, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", self.name) is None:
            raise ValueError(
                "Application names use letters, numbers, dots, hyphens and underscores"
            )
        if (
            self.skill is not None
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", self.skill) is None
        ):
            raise ValueError("Application Skill names use letters, numbers, hyphens or underscores")

    def create_example(
        self,
        config: InteraxConfig,
        *,
        skill_root: Path,
        workspace_parent: Path,
        agent_type: str | None = None,
    ) -> SessionExample:
        selected_type = agent_type or self.agent_type
        if selected_type not in {"streaming", "coding"}:
            raise ValueError("Application root type must be streaming or coding")
        if self.example_factory is not None:
            example = self.example_factory(config, skill_root, selected_type, workspace_parent)
        elif self.skill is not None:
            example = load_skill_example(
                skill_root, self.skill, config, workspace_parent=workspace_parent
            )
            example.agent_type_override = selected_type
        else:
            example = SessionExample(
                config, workspace_parent=workspace_parent, agent_type=selected_type
            )
        if not isinstance(example, SessionExample):
            raise TypeError("Application factories must return SessionExample instances")
        example.application_name = self.name
        return example

    def configure_agent(self, agent: SessionAgent) -> None:
        if self.tools:
            names = {getattr(tool, "name", None) for tool in agent.tools}
            agent.tools = [
                *agent.tools,
                *(tool for tool in self.tools if getattr(tool, "name", None) not in names),
            ]
        if self.configure is not None:
            self.configure(agent)

    def catalog(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "agentType": self.agent_type,
            "skill": self.skill,
            "capabilities": {
                "mcpServers": sorted(self.capabilities.mcp) if self.capabilities else [],
                "shell": bool(self.capabilities and self.capabilities.shell.enabled),
                "computerUse": bool(self.capabilities and self.capabilities.computer.enabled),
            },
            "metadata": self.metadata,
        }


class ApplicationRegistry:
    """Resolve applications by stable deployment name."""

    def __init__(self) -> None:
        self._applications: dict[str, AgentApplication] = {}

    def register(self, application: AgentApplication) -> AgentApplication:
        if application.name in self._applications:
            raise ValueError(f"Duplicate application name: {application.name}")
        self._applications[application.name] = application
        return application

    def get(self, name: str) -> AgentApplication:
        try:
            return self._applications[name]
        except KeyError as error:
            raise KeyError(f"Application does not exist: {name}") from error

    def catalog(self) -> list[dict[str, Any]]:
        return [self._applications[name].catalog() for name in sorted(self._applications)]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._applications))


def default_registry(skill_root: str | Path) -> ApplicationRegistry:
    """Register the generic application and one compatibility app per Skill."""
    registry = ApplicationRegistry()
    registry.register(
        AgentApplication(
            name="default",
            description="General persistent Agent for text, workspace and visual work.",
            agent_type="streaming",
        )
    )
    root = Path(skill_root)
    if root.is_dir() and not root.is_symlink():
        for directory in sorted(root.iterdir()):
            if directory.is_symlink() or not directory.is_dir():
                continue
            if not (directory / "SKILL.md").is_file() or not (directory / "example.py").is_file():
                continue
            registry.register(
                AgentApplication(
                    name=directory.name,
                    description=Skill(directory).description,
                    skill=directory.name,
                    metadata={"source": "skill"},
                )
            )
    return registry


def merge_registry(
    base: ApplicationRegistry, applications: Sequence[AgentApplication]
) -> ApplicationRegistry:
    for application in applications:
        base.register(application)
    return base


__all__ = [
    "AgentApplication",
    "ApplicationRegistry",
    "default_registry",
    "merge_registry",
]
