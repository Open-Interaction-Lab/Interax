from __future__ import annotations

from dataclasses import replace
from typing import Any

from openai.types.shared import Reasoning

from .model_settings import ModelSettings
from .retry import ModelRetryBackoffSettings, ModelRetrySettings, retry_policies


def default_model_settings() -> ModelSettings:
    """Return Interax's low-latency, transport-resilient model defaults.

    The retry policy covers one immediate connection failure before any user-visible stream
    content. Read timeouts are not replayed because a long generation that already consumed its
    request budget cannot be recovered by repeating the same work. Runner retry handling also
    refuses replay after visible output.
    """
    return ModelSettings(
        reasoning=Reasoning(effort="none"),
        retry=ModelRetrySettings(
            max_retries=1,
            backoff=ModelRetryBackoffSettings(
                initial_delay=0.05,
                max_delay=0.05,
                multiplier=1,
                jitter=False,
            ),
            policy=retry_policies.connection_error(),
        ),
    )


def with_default_reasoning(
    settings: ModelSettings | dict[str, Any] | None,
) -> ModelSettings:
    """Apply Interax's low-latency reasoning default while preserving overrides."""
    if settings is None:
        return default_model_settings()
    if isinstance(settings, dict):
        normalized = dict(settings)
        reasoning = normalized.get("reasoning")
        if reasoning is None:
            normalized["reasoning"] = {"effort": "none"}
        elif isinstance(reasoning, dict) and reasoning.get("effort") is None:
            normalized["reasoning"] = {**reasoning, "effort": "none"}
        return default_model_settings().resolve(normalized)

    reasoning = settings.reasoning
    if reasoning is not None and reasoning.effort is None:
        settings = replace(
            settings,
            reasoning=reasoning.model_copy(update={"effort": "none"}),
        )
    return default_model_settings().resolve(settings)
