from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .agent import Agent

AgentFactory = Callable[..., Agent[Any]]


@dataclass(frozen=True)
class AgentRegistration:
    type: str
    factory: AgentFactory
    display_name: str
    description: str

    def metadata(self) -> dict[str, str]:
        return {
            "type": self.type,
            "display_name": self.display_name,
            "description": self.description,
        }


class AgentRegistry:
    """Host registry for custom Agent/StreamingAgent factories used by applications."""

    def __init__(self) -> None:
        self._registrations: dict[str, AgentRegistration] = {}

    def register(
        self,
        name: str,
        factory: AgentFactory,
        *,
        display_name: str | None = None,
        description: str = "",
    ) -> None:
        if not name.strip() or name in self._registrations:
            raise ValueError(f"Invalid or duplicate agent type: {name!r}")
        self._registrations[name] = AgentRegistration(
            type=name,
            factory=factory,
            display_name=display_name or name,
            description=description,
        )

    def create(self, agent_type: str, **kwargs: Any) -> Agent[Any]:
        try:
            registration = self._registrations[agent_type]
        except KeyError as exc:
            raise ValueError(f"Unknown agent type: {agent_type}") from exc
        return registration.factory(**kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._registrations))

    def registrations(self) -> tuple[AgentRegistration, ...]:
        return tuple(self._registrations[name] for name in sorted(self._registrations))

    def catalog(self) -> tuple[dict[str, str], ...]:
        return tuple(registration.metadata() for registration in self.registrations())
