"""Opt-in settings for the independent intent model."""

import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr


class AgentGuidance(BaseModel):
    """Ordered, operator-authored Markdown files for one configured backend."""

    model_config = ConfigDict(extra="forbid")
    preparation: list[Path] = Field(default_factory=list[Path])
    handoff: list[Path] = Field(default_factory=list[Path])


class IntentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool = False
    yield_context_on_main_use: bool = True
    agent_guidance: dict[str, AgentGuidance] = Field(default_factory=dict)
    min_interval_s: float = Field(default=5, gt=0)
    timeout_s: float = Field(default=20, gt=0)
    history_turns: int = Field(default=24, ge=2, le=200)
    max_input_chars: int = Field(default=48000, ge=4000, le=200000)
    compact_trigger_chars: int = Field(default=192000, ge=8000)
    compact_keep_rounds: int = Field(default=3, ge=1, le=20)
    compact_summary_chars: int = Field(default=8000, ge=1000, le=16000)
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-flash"
    extra_body: dict[str, Any] = Field(default_factory=lambda: {"thinking": {"type": "disabled"}})
    api_key: SecretStr | None = None
    api_key_env: str | None = "DEEPSEEK_API_KEY"

    def resolve_api_key(self) -> str:
        if self.api_key is not None and self.api_key.get_secret_value():
            return self.api_key.get_secret_value()
        if self.api_key_env is None:
            return "no-auth"
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ValueError(f"Intent model API key missing: {self.api_key_env}")
        return key
