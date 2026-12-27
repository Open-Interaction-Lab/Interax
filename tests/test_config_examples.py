from pathlib import Path
from typing import Any, cast

import pytest
from openai.types.shared import Reasoning
from pydantic import ValidationError

from interax_work.config import load_config, load_example_config
from interax_work.model_settings import ModelSettings
from interax_work.models.default_models import get_default_model_settings
from interax_work.run import RunConfig
from interax_work.sandbox.config import MemoryGenerateConfig
from interax_work.streaming import StreamingAgent, UpstreamExecutor


def test_root_provider_config_and_example_agent_config_load_separately() -> None:
    root_path = Path("interax.example.toml")
    original_bytes = root_path.read_bytes()
    root = load_config(root_path)
    assert root.default_provider == "deepseek"
    assert set(root.providers) == {"deepseek"}
    assert root.agents["coding"].name == "Coding Agent"
    config = load_example_config(
        root,
        Path("skills/live-slides/config.toml"),
        agent_name="presentation",
    )
    assert set(config.agents) == {"presentation"}
    assert config.agents["presentation"].skill_name == "live-slides"
    assert config.agents["presentation"].skill_root == str(Path("skills").resolve())
    assert root_path.read_bytes() == original_bytes


@pytest.mark.parametrize(
    "preset_name",
    [
        "backend-a2a.toml",
        "voice-api-bailian.toml",
        "voice-api-openai-live.toml",
    ],
)
def test_config_presets_validate_for_work_backend(preset_name: str) -> None:
    preset = Path("config/presets") / preset_name
    assert preset.is_file()
    config = load_config(preset)
    assert config.default_provider == "deepseek"
    assert "deepseek" in config.providers
    assert config.agents["coding"].model_settings == {"reasoning": {"effort": "none"}}


def test_reasoning_defaults_to_none_in_config() -> None:
    config = load_config(Path("interax.example.toml"))
    assert config.agents["coding"].model_settings == {"reasoning": {"effort": "none"}}


def test_backend_config_ignores_shared_voice_sections_and_rejects_unknown_sections(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "interax.toml"
    config_path.write_text(
        """
[providers.deepseek]
model = "deepseek-flash"
[asr]
health_url = "http://127.0.0.1:8000/health"
"""
    )
    assert load_config(config_path).providers["deepseek"].model == "deepseek-flash"

    config_path.write_text(
        """
[providers.deepseek]
model = "deepseek-flash"
[typo]
enabled = true
"""
    )
    with pytest.raises(ValidationError, match="typo"):
        load_config(config_path)


def test_partial_model_settings_receive_none_reasoning_default(tmp_path: Path) -> None:
    config_path = tmp_path / "interax.toml"
    config_path.write_text(
        """
[providers.openai]
model = "gpt-5.6-luna"
[agents.coding]
model_settings = { temperature = 0.2, reasoning = {} }
"""
    )

    config = load_config(config_path)

    assert config.agents["coding"].model_settings == {
        "temperature": 0.2,
        "reasoning": {"effort": "none"},
    }


def test_streaming_agent_reasoning_default_preserves_overrides(tmp_path: Path) -> None:
    default_agent = StreamingAgent(name="default", workspace_parent=tmp_path)
    named_model_agent = StreamingAgent(
        name="named-model",
        model="gpt-5",
        workspace_parent=tmp_path,
    )
    tuned_agent = StreamingAgent(
        name="tuned",
        model_settings=ModelSettings(temperature=0.2),
        workspace_parent=tmp_path,
    )
    empty_reasoning_agent = StreamingAgent(
        name="empty-reasoning",
        model_settings=ModelSettings(reasoning=Reasoning()),
        workspace_parent=tmp_path,
    )
    explicit_agent = StreamingAgent(
        name="explicit",
        model_settings=ModelSettings(reasoning=Reasoning(effort="low")),
        workspace_parent=tmp_path,
    )

    assert default_agent.model_settings.reasoning is not None
    assert default_agent.model_settings.reasoning.effort == "none"
    assert named_model_agent.model_settings.reasoning is not None
    assert named_model_agent.model_settings.reasoning.effort == "none"
    assert tuned_agent.model_settings.temperature == 0.2
    assert tuned_agent.model_settings.reasoning is not None
    assert tuned_agent.model_settings.reasoning.effort == "none"
    assert empty_reasoning_agent.model_settings.reasoning is not None
    assert empty_reasoning_agent.model_settings.reasoning.effort == "none"
    assert explicit_agent.model_settings.reasoning is not None
    assert explicit_agent.model_settings.reasoning.effort == "low"


def test_streaming_run_config_preserves_explicit_reasoning_override() -> None:
    normalize_run_config = cast(Any, StreamingAgent)._normalize_run_config
    run_config = normalize_run_config(
        RunConfig(model_settings=ModelSettings(reasoning=Reasoning(effort="low")))
    )

    assert run_config.model_settings is not None
    assert run_config.model_settings.reasoning is not None
    assert run_config.model_settings.reasoning.effort == "low"


def test_streaming_empty_run_config_leaves_agent_reasoning_in_control() -> None:
    normalize_run_config = cast(Any, StreamingAgent)._normalize_run_config
    run_config = normalize_run_config(RunConfig())

    assert run_config.model_settings is None


def test_direct_upstream_executor_preserves_agent_reasoning_default() -> None:
    executor = UpstreamExecutor(StreamingAgent(name="executor"), RunConfig())

    assert executor.run_config.model_settings is None


def test_all_default_model_reasoning_efforts_are_none() -> None:
    for model in (
        "gpt-4.1",
        "gpt-5",
        "gpt-5-chat-latest",
        "gpt-5.2-pro",
        "gpt-5.4-pro",
        "gpt-5.6-luna",
        "deepseek-chat",
    ):
        settings = get_default_model_settings(model)

        assert settings.reasoning is not None
        assert settings.reasoning.effort == "none"


def test_sandbox_memory_model_reasoning_defaults_to_none() -> None:
    config = MemoryGenerateConfig()

    assert config.phase_one_model_settings is not None
    assert config.phase_one_model_settings.reasoning is not None
    assert config.phase_one_model_settings.reasoning.effort == "none"
    assert config.phase_two_model_settings is not None
    assert config.phase_two_model_settings.reasoning is not None
    assert config.phase_two_model_settings.reasoning.effort == "none"
