from __future__ import annotations

import os
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from interax_work.models.openai_provider import OpenAIProvider

from .capabilities import CapabilityConfig
from .interax_models import InteraxChatCompletionsModel
from .models.interface import Model
from .registry import AgentRegistry
from .web_tools import WebToolRuntime, is_deepseek_base_url

if TYPE_CHECKING:
    from .streaming import SessionAgent

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib  # type: ignore[import-not-found]


class ProviderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    api_key: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    base_url: str | None = None
    api: Literal["responses", "chat_completions"] = "responses"
    thinking: Literal["auto", "native", "deepseek", "qwen", "openai", "omit"] = "auto"
    model: str
    organization: str | None = None
    project: str | None = None
    default_headers: dict[str, str] = Field(default_factory=dict)
    default_headers_env: dict[str, str] = Field(default_factory=dict)
    default_query: dict[str, str | int | float | bool] = Field(default_factory=dict)
    strict_feature_validation: bool = False
    buffer_streamed_tool_calls: bool = False
    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=0, ge=0)

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @field_validator("api_key_env")
    @classmethod
    def validate_api_key_source(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("api_key_env must contain an environment variable name or API key")
        return value

    @field_validator("default_headers_env")
    @classmethod
    def validate_default_headers_env(cls, value: dict[str, str]) -> dict[str, str]:
        for env_name in value.values():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env_name):
                raise ValueError(
                    "default_headers_env values must contain environment variable names"
                )
        return value


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str = "streaming"
    name: str = "Coding Agent"
    provider: str | None = None
    max_concurrency: int = Field(default=6, ge=1)
    max_turns: int = Field(default=20, ge=1)
    max_planning_retries: int = Field(default=3, ge=0)
    max_generation_retries: int = Field(default=2, ge=0)
    max_plan_items: int = Field(default=64, ge=1)
    planning_guidance: str = ""
    instructions: str | None = None
    planning_instructions: str | None = None
    worker_instructions: str | None = None
    execution_during_planning: bool | None = None
    progress_flush_interval: float = Field(default=0.25, gt=0)
    answer_max_chars: int = Field(default=2000, ge=1, le=2000)
    max_child_depth: int = Field(default=2, ge=0)
    required_worker_tools: tuple[str, ...] = ()
    event_buffer_size: int = Field(default=256, ge=1)
    model_settings: dict[str, Any] = Field(
        default_factory=lambda: {"reasoning": {"effort": "none"}}
    )
    renderboard_mode: Literal["single", "multi"] = "single"
    renderboard_template: str | None = None
    renderboard_assets: dict[str, str] = Field(default_factory=dict)
    skill_root: str | None = None
    skill_name: str | None = None
    application_name: str | None = None

    @model_validator(mode="after")
    def apply_reasoning_default(self) -> AgentConfig:
        settings = dict(self.model_settings)
        reasoning = settings.get("reasoning")
        if reasoning is None:
            settings["reasoning"] = {"effort": "none"}
        elif isinstance(reasoning, dict) and reasoning.get("effort") is None:
            settings["reasoning"] = {**reasoning, "effort": "none"}
        self.model_settings = settings
        return self


class InteraxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    default_provider: str = "openai"
    providers: dict[str, ProviderConfig]
    agents: dict[str, AgentConfig] = {"coding": AgentConfig()}
    capabilities: CapabilityConfig = Field(default_factory=CapabilityConfig)


class ExampleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent: AgentConfig


class _ConfiguredProvider(OpenAIProvider):
    def __init__(self, *args: Any, thinking_mode: str = "auto", **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.thinking_mode = thinking_mode

    def get_model(self, model_name: str | None) -> Model:
        client = self._get_client()
        if not self._use_responses:
            return InteraxChatCompletionsModel(
                model=model_name or "chat-model",
                openai_client=client,
                strict_feature_validation=self._strict_feature_validation,
                buffer_streamed_tool_calls=self._buffer_streamed_tool_calls,
                thinking_mode=self.thinking_mode,
            )
        return super().get_model(model_name)

    async def aclose(self) -> None:
        await super().aclose()
        await self._get_client().close()


def _read_toml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as stream:
        return tomllib.load(stream)  # type: ignore[no-any-return]


def load_config(path: str | Path) -> InteraxConfig:
    """Read a TOML config without modifying the source file.

    ``api_key`` supplies a key directly in the deployment file. ``api_key_env`` names the
    environment variable used when no file key exists. Both forms stay outside STATUS and
    error messages.
    """
    raw = _read_toml(path)
    voice_sections = {
        "server",
        "asr",
        "tts",
        "llm",
        "a2a",
        "turn",
        "log",
        "memory",
        "intent",
        "conversation",
        "recording",
        "search",
        "lecture",
    }
    data = {
        key: value
        for key, value in raw.items()
        if key in {"default_provider", "providers", "agents", "capabilities"}
        or key not in voice_sections
    }
    return InteraxConfig.model_validate(data)


def load_example_config(
    root_config: InteraxConfig | str | Path,
    example_config: str | Path,
    *,
    agent_name: str | None = None,
) -> InteraxConfig:
    """Combine root provider settings with one example-local Agent configuration."""
    config = root_config if isinstance(root_config, InteraxConfig) else load_config(root_config)
    example_path = Path(example_config).resolve()
    local = ExampleConfig.model_validate(_read_toml(example_path))
    selected_name = agent_name or example_path.parent.name
    agent = local.agent.model_copy(deep=True)
    if agent.skill_root is not None:
        skill_root = Path(agent.skill_root)
        if not skill_root.is_absolute():
            skill_root = (example_path.parent / skill_root).resolve()
        agent.skill_root = skill_root.as_posix()
    return config.model_copy(update={"agents": {selected_name: agent}})


def _resolve_api_key(name: str, provider_config: ProviderConfig) -> str:
    if provider_config.api_key is not None:
        return provider_config.api_key
    source = provider_config.api_key_env
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", source):
        api_key = os.environ.get(source)
        if not api_key:
            raise RuntimeError(
                f"Missing API key: set providers.{name}.api_key in the deployment file "
                f"or the {source} environment variable"
            )
        return api_key
    return source


def _resolve_default_headers(provider_config: ProviderConfig) -> dict[str, str]:
    default_headers = dict(provider_config.default_headers)
    for header_name, env_name in provider_config.default_headers_env.items():
        header_value = os.environ.get(env_name)
        if not header_value:
            raise RuntimeError(f"Missing header environment variable: {env_name}")
        default_headers[header_name] = header_value
    return default_headers


def build_web_runtime(provider_name: str, provider_config: ProviderConfig) -> WebToolRuntime | None:
    """Build the native web tool transport for an official DeepSeek provider."""
    if not is_deepseek_base_url(provider_config.base_url):
        return None
    return WebToolRuntime(
        base_url=provider_config.base_url or "https://api.deepseek.com",
        api_key=_resolve_api_key(provider_name, provider_config),
        timeout_seconds=provider_config.timeout_seconds,
        default_headers=_resolve_default_headers(provider_config),
    )


def build_provider(
    config: InteraxConfig, provider_name: str | None = None
) -> tuple[OpenAIProvider, str]:
    name = provider_name or config.default_provider
    try:
        provider_config = config.providers[name]
    except KeyError as exc:
        raise ValueError(f"Unknown provider: {name}") from exc
    api_key = _resolve_api_key(name, provider_config)
    default_headers = _resolve_default_headers(provider_config)
    provider = _ConfiguredProvider(
        openai_client=AsyncOpenAI(
            api_key=api_key,
            base_url=provider_config.base_url,
            timeout=provider_config.timeout_seconds,
            max_retries=provider_config.max_retries,
            organization=provider_config.organization,
            project=provider_config.project,
            default_headers=default_headers or None,
            default_query=provider_config.default_query or None,
        ),
        use_responses=provider_config.api == "responses",
        strict_feature_validation=provider_config.strict_feature_validation,
        buffer_streamed_tool_calls=provider_config.buffer_streamed_tool_calls,
        thinking_mode=provider_config.thinking,
    )
    return provider, provider_config.model


def build_agent(
    config: InteraxConfig,
    agent_name: str = "coding",
    *,
    provider_name: str | None = None,
    workspace_parent: str | Path | None = None,
    workspace_root: str | Path | None = None,
    registry: AgentRegistry | None = None,
) -> tuple[SessionAgent, OpenAIProvider]:
    """Build the default extensible agent type on top of the migrated runtime."""
    from .streaming import SessionAgent, StreamingAgent
    from .task_agents import CodingAgent

    try:
        agent_config = config.agents[agent_name]
    except KeyError as exc:
        raise ValueError(f"Unknown agent config: {agent_name}") from exc
    selected_provider = provider_name or agent_config.provider
    provider, model_name = build_provider(config, selected_provider)
    provider_name = selected_provider or config.default_provider
    web_runtime = build_web_runtime(provider_name, config.providers[provider_name])
    kwargs: dict[str, Any] = {
        "name": agent_config.name,
        "model": provider.get_model(model_name),
        "model_settings": agent_config.model_settings,
        "max_concurrency": agent_config.max_concurrency,
        "max_turns": agent_config.max_turns,
        "max_planning_retries": agent_config.max_planning_retries,
        "max_generation_retries": agent_config.max_generation_retries,
        "event_buffer_size": agent_config.event_buffer_size,
        "workspace_parent": workspace_parent,
        "workspace_root_path": workspace_root,
        "renderboard_mode": agent_config.renderboard_mode,
        "renderboard_template": agent_config.renderboard_template,
        "renderboard_assets": agent_config.renderboard_assets,
        "skill_root": agent_config.skill_root,
        "skill_name": agent_config.skill_name,
        "application_name": agent_config.application_name,
        "web_runtime": web_runtime,
        "max_plan_items": agent_config.max_plan_items,
        "planning_guidance": agent_config.planning_guidance,
        "instructions": agent_config.instructions,
        "progress_flush_interval": agent_config.progress_flush_interval,
        "answer_max_chars": agent_config.answer_max_chars,
        "max_child_depth": agent_config.max_child_depth,
        "required_worker_tools": agent_config.required_worker_tools,
    }
    for name in (
        "planning_instructions",
        "worker_instructions",
        "execution_during_planning",
    ):
        value = getattr(agent_config, name)
        if value is not None:
            kwargs[name] = value
    if agent_config.type == "streaming":
        agent: SessionAgent = StreamingAgent(**kwargs)
    elif agent_config.type == "coding":
        agent = CodingAgent(**kwargs)
    elif registry is not None:
        candidate = registry.create(agent_config.type, **kwargs)
        if not isinstance(candidate, SessionAgent):
            raise TypeError("Configured agent factories must return SessionAgent instances")
        agent = candidate
    else:
        raise ValueError(f"No factory registered for agent type: {agent_config.type}")
    return agent, provider


def example_config() -> dict[str, Any]:
    return {
        "default_provider": "openai",
        "providers": {
            "openai": {"api_key_env": "OPENAI_API_KEY", "model": "gpt-5.6-luna"},
            "openai-compatible": {
                "api_key_env": "OPENAI_COMPATIBLE_API_KEY",
                "base_url": "https://provider.example/v1",
                "api": "chat_completions",
                "model": "provider-model",
                "buffer_streamed_tool_calls": True,
            },
        },
        "agents": {"coding": {"type": "streaming", "name": "Coding Agent"}},
    }
