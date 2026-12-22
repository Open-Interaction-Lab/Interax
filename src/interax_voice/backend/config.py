"""A2A agent connection settings."""

from pydantic import BaseModel, ConfigDict, Field


class AgentConfig(BaseModel):
    """A configured A2A service; credentials stay on the frontend server."""

    model_config = ConfigDict(extra="forbid")
    url: str = "http://127.0.0.1:8766"
    token_env: str | None = None


class A2AConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agents: dict[str, AgentConfig] = Field(default_factory=dict)
    poll_interval_s: float = Field(default=1.0, gt=0)
    timeout_s: float = Field(default=30.0, gt=0)
