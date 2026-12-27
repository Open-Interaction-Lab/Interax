"""Language policy contracts, independent of live model compliance."""

import re
from pathlib import Path

import pytest

pytest.importorskip("pipecat")

from a2a_adapters.capabilities import application_skill, quick_answer_skill
from interax_voice.backend.processor import SEND_TOOL
from interax_voice.harness.character_task.character_task_harness import CHARACTER_TASK_PROMPT
from interax_voice.harness.prompt.backend import (
    A2A_PROMPT,
    A2A_PROMPT_EN,
    PROCESS_PROMPT,
    PROCESS_PROMPT_EN,
)
from interax_voice.harness.prompt.output_order import OUTPUT_ORDER_PROMPT
from interax_voice.harness.prompt.total_prompt import (
    AUDIO_DUPLEX_INSTRUCTIONS_EN,
    LANGUAGE_PROMPT,
    LANGUAGE_PROMPT_EN,
    LIVE_CHARACTER_PROMPT,
    build_system_prompt,
)
from interax_voice.pipeline import TOOL_FILLERS
from interax_work.applications import default_registry
from interax_work.coding_prompts import (
    CODING_INSTRUCTIONS,
    LANGUAGE_INSTRUCTIONS,
    PLANNING_INSTRUCTIONS,
)
from voice_intent.prompt import INTENT_PROMPT


@pytest.mark.parametrize("search_enabled", [False, True])
@pytest.mark.parametrize("action_tags_enabled", [False, True])
@pytest.mark.parametrize("character_prompt", [None, "You are a helpful teacher."])
def test_language_policy_reaches_every_composed_prompt(
    search_enabled: bool, action_tags_enabled: bool, character_prompt: str | None
) -> None:
    prompt = build_system_prompt(
        search_enabled=search_enabled,
        action_tags_enabled=action_tags_enabled,
        character_prompt=character_prompt,
        application_prompt="Application-specific instructions.",
    )
    assert prompt.count(LANGUAGE_PROMPT) == 1
    assert prompt.index(LANGUAGE_PROMPT) > prompt.index("Application-specific instructions.")
    assert prompt.endswith(OUTPUT_ORDER_PROMPT.strip())
    assert "用自然中文短句" not in prompt


def test_conversation_and_artifact_language_are_independent() -> None:
    assert "locked" in LANGUAGE_PROMPT
    assert "Short acknowledgements" in LANGUAGE_PROMPT
    assert "backend notices" in LANGUAGE_PROMPT
    assert "Track artifact language separately" in LANGUAGE_PROMPT
    assert "preserve the language of\nan existing artifact on edits" in LANGUAGE_PROMPT
    assert "Chinese, English or bilingual" in LANGUAGE_PROMPT
    assert "set_conversation_language" not in LANGUAGE_PROMPT


def test_backend_handoff_and_reports_preserve_language_constraints() -> None:
    assert "只能依据" in A2A_PROMPT
    assert "cannot inspect the rendered page" in A2A_PROMPT_EN
    assert "returned titles, summaries, or explicit task results" in A2A_PROMPT_EN
    assert "成果语言及面向用户的进展、结果语言" in A2A_PROMPT
    assert "不会重置用户的语言偏好" in PROCESS_PROMPT
    schema = SEND_TOOL.to_default_dict()
    description = schema["parameters"]["properties"]["message"]["description"]
    assert "artifact language" in description
    assert "progress and results" in description
    assert "Carry the artifact language into every relevant PlanItem" in PLANNING_INSTRUCTIONS
    assert "original artifact language for edits" in PLANNING_INSTRUCTIONS
    assert "Artifact language and progress/report language can differ" in CODING_INSTRUCTIONS
    assert "report language into each PlanItem instruction" in PLANNING_INSTRUCTIONS
    assert "independently of the artifact language" in CODING_INSTRUCTIONS
    assert "conversation_language" in LANGUAGE_INSTRUCTIONS
    assert "errors, reports and every abstract" in LANGUAGE_INSTRUCTIONS
    assert "conversation_language" in INTENT_PROMPT


def test_default_personas_and_fillers_do_not_force_chinese() -> None:
    assert "用自然中文短句" not in CHARACTER_TASK_PROMPT
    assert "用自然中文短句" not in LIVE_CHARACTER_PROMPT
    assert not TOOL_FILLERS


@pytest.mark.parametrize("search", [True, False])
@pytest.mark.parametrize("tags", [True, False])
def test_english_framework_instructions(search: bool, tags: bool) -> None:
    prompt = build_system_prompt(language="en", search_enabled=search, action_tags_enabled=tags)
    assert ("web_search" in prompt) == search
    assert LANGUAGE_PROMPT_EN in prompt and "send_message" in prompt
    for instructions in (prompt, AUDIO_DUPLEX_INSTRUCTIONS_EN, PROCESS_PROMPT_EN):
        assert instructions and re.search(r"[\u4e00-\u9fff]", instructions) is None
    assert build_system_prompt(language="zh") == build_system_prompt()


def test_builtin_agent_card_skills_use_english() -> None:
    registry = default_registry(Path(__file__).resolve().parents[2] / "skills")
    skills = [application_skill(registry.get(name)) for name in registry.names()]
    for skill in [*skills, quick_answer_skill()]:
        assert skill.description and re.search(r"[\u4e00-\u9fff]", skill.description) is None
