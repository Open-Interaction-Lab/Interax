from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from interax_work import AgentRegistry, build_agent, load_config
from interax_work.capabilities import ComputerCapabilityConfig
from interax_work.config import ProviderConfig
from interax_work.streaming import StreamingAgent


@pytest.mark.parametrize("api", ["responses", "chat_completions"])
def test_toml_config_resolves_openai_compatible_provider_without_persisting_key(
    api: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = tmp_path / "interax.toml"
    config_path.write_text(
        f"""
default_provider = "deepseek"
[providers.deepseek]
api_key_env = "DEEPSEEK_API_KEY"
base_url = "https://api.deepseek.com/v1"
api = "{api}"
model = "deepseek-chat"
[agents.coding]
type = "streaming"
name = "DeepSeek coder"
"""
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-secret")
    config = load_config(config_path)
    agent, _provider = build_agent(config, workspace_parent=tmp_path / "workspaces")
    assert agent.name == "DeepSeek coder"
    assert agent.model is not None
    assert agent.model_settings.reasoning is not None
    assert agent.model_settings.reasoning.effort == "none"
    assert config.providers["deepseek"].base_url == "https://api.deepseek.com/v1"
    assert "test-secret" not in config_path.read_text()
    assert agent.workspace_root.parent == tmp_path / "workspaces"


def test_computer_origin_configuration_normalizes_and_validates() -> None:
    config = ComputerCapabilityConfig(allowed_origins=("https://example.com/",))
    assert config.allowed_origins == ("https://example.com",)
    for invalid in (
        "example.com",
        "https://example.com/path",
        "ftp://example.com",
        "https://user@example.com",
    ):
        with pytest.raises(ValueError):
            ComputerCapabilityConfig(allowed_origins=(invalid,))


def test_toml_request_defaults_and_model_settings_reach_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_path = _write_config(
        tmp_path,
        """
default_provider = "gateway"
[providers.gateway]
api_key_env = "GATEWAY_KEY"
base_url = "https://gateway.example/v1"
api = "chat_completions"
model = "gateway-model"
default_headers = { X-Tenant = "tenant-a" }
default_headers_env = { X-Trace = "TRACE_ID" }
default_query = { region = "us", priority = 2 }
buffer_streamed_tool_calls = true
[agents.coding]
type = "streaming"
model_settings = { temperature = 0.2, max_tokens = 512 }
max_planning_retries = 2
max_generation_retries = 1
""",
    )
    monkeypatch.setenv("GATEWAY_KEY", "test-key")
    monkeypatch.setenv("TRACE_ID", "trace-a")
    config = load_config(config_path)
    agent, provider = build_agent(config, workspace_parent=tmp_path / "workspaces")
    client = provider.__dict__["_client"]
    assert client is not None
    assert client.default_headers["X-Tenant"] == "tenant-a"
    assert client.default_headers["X-Trace"] == "trace-a"
    assert client.default_query == {"region": "us", "priority": 2}
    assert agent.model_settings.temperature == 0.2
    assert agent.model_settings.max_tokens == 512
    assert agent.max_planning_retries == 2
    assert agent.clone().max_planning_retries == 2
    assert agent.create_child_agent(name="child").max_planning_retries == 2
    assert agent.max_generation_retries == 1
    assert agent.clone().max_generation_retries == 1
    assert agent.create_child_agent(name="generation-child").max_generation_retries == 1
    assert agent.model_settings.reasoning is not None
    assert agent.model_settings.reasoning.effort == "none"


def test_registry_is_explicit_and_supports_future_agent_factories() -> None:
    registry = AgentRegistry()

    def custom_factory(**_: Any) -> StreamingAgent:
        return StreamingAgent(name="Custom")

    registry.register("custom", custom_factory)
    assert registry.names() == ("custom",)
    assert registry.create("custom") is not None


def test_file_config_can_select_a_registered_streaming_subclass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(
        _write_config(
            tmp_path,
            """
default_provider = "local"
[providers.local]
api_key_env = "LOCAL_KEY"
base_url = "http://localhost:9999/v1"
api = "chat_completions"
model = "local-model"
[agents.special]
type = "special"
name = "Special"
""",
        )
    )
    monkeypatch.setenv("LOCAL_KEY", "test")
    registry = AgentRegistry()

    def special_factory(**kwargs: Any) -> StreamingAgent:
        return StreamingAgent(**kwargs)

    registry.register("special", special_factory)
    agent, _ = build_agent(config, "special", registry=registry, workspace_parent=tmp_path)
    assert agent.name == "Special"


def test_provider_configuration_accepts_direct_api_keys_and_rejects_empty_sources() -> None:
    provider = ProviderConfig(api_key="provider-secret-value", model="model")
    assert provider.api_key == "provider-secret-value"
    with pytest.raises(ValidationError):
        ProviderConfig(api_key_env="", model="model")


def test_file_api_key_takes_priority_over_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(
        _write_config(
            tmp_path,
            """
default_provider = "local"
[providers.local]
api_key = "file-secret"
api_key_env = "LOCAL_KEY"
base_url = "http://localhost:9999/v1"
api = "chat_completions"
model = "local-model"
""",
        )
    )
    monkeypatch.setenv("LOCAL_KEY", "environment-secret")
    _agent, provider = build_agent(config, workspace_parent=tmp_path / "workspaces")
    client = provider.__dict__["_client"]
    assert client is not None
    assert client.api_key == "file-secret"


def test_missing_api_key_error_names_configuration_fields_without_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(
        _write_config(
            tmp_path,
            """
default_provider = "local"
[providers.local]
api_key_env = "LOCAL_KEY"
base_url = "http://localhost:9999/v1"
api = "chat_completions"
model = "local-model"
""",
        )
    )
    monkeypatch.delenv("LOCAL_KEY", raising=False)
    with pytest.raises(RuntimeError, match=r"providers\.local\.api_key.*LOCAL_KEY"):
        build_agent(config, workspace_parent=tmp_path / "workspaces")


def _write_config(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(content)
    return path
