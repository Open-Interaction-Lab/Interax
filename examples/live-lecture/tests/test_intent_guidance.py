import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("pipecat")

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
from interax_live_lecture.prompt import LECTURE_CHARACTER_PROMPT, LECTURE_PROMPT

from voice_intent.config import AgentGuidance, IntentConfig
from voice_intent.model import Decision, IntentModel
from voice_intent.prompt import handoff_prompt, intent_prompt


async def test_lecture_guides_load_into_their_system_prompts() -> None:
    guidance_dir = Path(__file__).resolve().parents[1] / "guidance"
    preparation_path = guidance_dir / "lecture-preparation.md"
    handoff_path = guidance_dir / "lecture-handoff.md"
    guidance = AgentGuidance(preparation=[preparation_path], handoff=[handoff_path])
    config = IntentConfig(enabled=True, agent_guidance={"interax": guidance}, api_key_env=None)
    preparation = preparation_path.read_text(encoding="utf-8").strip()
    handoff = handoff_path.read_text(encoding="utf-8").strip()
    assert preparation and handoff

    model = IntentModel(config)
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=Decision().model_dump_json()))]
        )
    )
    model.client.chat.completions.create = create
    try:
        await model({"dialogue": []})
    finally:
        await model.close()

    create.assert_awaited_once()
    messages = create.call_args.kwargs["messages"]
    main_guidance = handoff_prompt(config)
    assert messages[0]["role"] == "system"
    assert preparation in messages[0]["content"]
    assert handoff not in messages[0]["content"]
    assert handoff in main_guidance
    assert preparation not in main_guidance


def test_lecture_handoff_prioritizes_get_task_for_unchanged_pages() -> None:
    guide = Path(__file__).resolve().parents[1] / "guidance" / "lecture-handoff.md"
    ready, edits = guide.read_text(encoding="utf-8").split("1. ", 1)[1].split("2. ", 1)
    assert all(
        word in ready
        for word in (
            "无需修改",
            "直接调用",
            "get_task",
            "不要",
            "send_message",
        )
    )
    assert all(word in edits.split("3. ", 1)[0] for word in ("局部调整", "send_message"))


def test_lecture_preparation_checks_learner_signals_and_pending_main_work() -> None:
    guide = Path(__file__).resolve().parents[1] / "guidance" / "lecture-preparation.md"
    config = IntentConfig(agent_guidance={"interax": AgentGuidance(preparation=[guide])})
    guidance = intent_prompt(config).split("# Live Lecture 准备指南", 1)[1]
    before, during = guidance.split("## 讲课中独立预备", 1)
    during = during.split("## 材料与课程范围", 1)[0]
    assert "主题明确" in before and "直接准备" in before
    assert all(word in during for word in ("没有", "困惑", "兴趣", "不预备"))
    assert all(word in during for word in ("main_operations", "pending", "同一需求", "禁止"))
    assert all(word in during for word in ("先口头", "后面还想听", "独立 Context"))


def test_lecture_guides_distinguish_private_preparation_from_display_and_superseded_work() -> None:
    guides = Path(__file__).resolve().parents[1] / "guidance"
    config = IntentConfig(
        agent_guidance={
            "interax": AgentGuidance(
                preparation=[guides / "lecture-preparation.md"],
                handoff=[guides / "lecture-handoff.md"],
            )
        }
    )
    preparation = intent_prompt(config)
    handoff = handoff_prompt(config)

    assert "先口头用一句话聊聊，先别画黑板" in preparation
    assert "暂不展示黑板" in preparation and "私下预备" in preparation
    assert "【简短补充】" in preparation
    assert "先口头用一句话聊聊，先别画黑板" in handoff
    assert "明确要求上板" in handoff
    for guide in (preparation, handoff):
        assert "小学四年级" in guide
        assert "取消仍在运行的旧预备" in guide and "不要在旧 Context 改写" in guide


def test_replacing_the_whole_deck_with_a_new_topic_starts_a_new_context() -> None:
    instructions = next((line for line in LECTURE_PROMPT.split("。") if "新主题" in line), "")
    assert all(
        word in instructions
        for word in (
            "整份",
            "send_message",
            "省略",
            "context_id",
            "task_id",
        )
    )


def test_lecture_character_discourages_spoken_fillers() -> None:
    assert "额" in LECTURE_CHARACTER_PROMPT
    assert "避免" in LECTURE_CHARACTER_PROMPT


@pytest.mark.parametrize("language", ["en", "zh"])
@pytest.mark.parametrize(
    "override",
    ["none", "preparation", "empty_handoff", "both"],
)
async def test_lecture_guidance_from_the_pipeline_is_scoped_and_merged_by_role(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: str,
    language: Literal["en", "zh"],
) -> None:
    from interax_live_lecture.application import lecture_application
    from interax_live_lecture.artifacts import EXTENSION
    from interax_live_lecture.config import VoiceConfig
    from pipecat.tests.utils import SleepFrame, run_test

    import interax_voice.pipeline as voice_pipeline
    from interax_voice.backend.config import AgentConfig
    from tests.voice.test_pipeline import (
        CONNECT_WAIT,
        LLM_KEY_ENV,
        PIPELINE_PARAMS,
        FakeASR,
        FakeInterax,
        FakeModels,
        FakeTransport,
        fake_upstreams,
        silence,
        utterance,
    )

    class CourseBackend(FakeInterax):
        async def card(self, request: web.Request) -> web.Response:
            card = await super().card(request)
            assert card.text is not None
            result = json.loads(card.text)
            result["capabilities"] = {"extensions": [{"uri": EXTENSION}]}
            return web.json_response(result)

    guidance_dir = Path(__file__).resolve().parents[1] / "guidance"
    suffix = ".en.md" if language == "en" else ".md"
    default_preparation = (guidance_dir / f"lecture-preparation{suffix}").read_text().strip()
    default_handoff = (guidance_dir / f"lecture-handoff{suffix}").read_text().strip()
    custom_preparation, custom_handoff = tmp_path / "prepare.md", tmp_path / "handoff.md"
    custom_preparation.write_text("Custom preparation", encoding="utf-8")
    custom_handoff.write_text("Custom handoff", encoding="utf-8")
    configured = {}
    if override in {"preparation", "both"}:
        configured["preparation"] = [custom_preparation]
    if override == "empty_handoff":
        configured["handoff"] = []
    elif override == "both":
        configured["handoff"] = [custom_handoff]

    decide = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=Decision().model_dump_json()))]
        )
    )

    def intent_model(*args, **kwargs):
        model = IntentModel(*args, **kwargs)
        model.client.chat.completions.create = decide
        return model

    monkeypatch.setattr(voice_pipeline, "IntentModel", intent_model)
    monkeypatch.setenv(LLM_KEY_ENV, "test-key")
    query = "Just introduce base system from scratch." if language == "en" else "需要准备一堂课"
    asr, models = FakeASR([query], {}), FakeModels(["Okay." if language == "en" else "收到。"])
    calendar = web.Application()
    calendar.router.add_get("/.well-known/agent-card.json", FakeInterax().card)
    async with (
        TestServer(calendar) as calendar_server,
        fake_upstreams(asr, models, CourseBackend()) as base,
        aiohttp.ClientSession() as http,
    ):
        config = VoiceConfig.model_validate(base.model_dump())
        config.a2a.agents["course"] = config.a2a.agents.pop("interax")
        config.a2a.agents["calendar"] = AgentConfig(url=str(calendar_server.make_url("")))
        config.intent = IntentConfig(
            enabled=True,
            min_interval_s=0.05,
            api_key_env=None,
            agent_guidance={"course": AgentGuidance(**configured)} if configured else {},
        )
        await run_test(
            voice_pipeline.create_pipeline(
                config,
                FakeTransport(),
                http,
                "test",
                application=lecture_application(config.lecture),
                conversation_language=language,
            ),
            frames_to_send=[SleepFrame(CONNECT_WAIT), *utterance(), *silence(1)],
            pipeline_params=PIPELINE_PARAMS,
        )

    preparation = decide.await_args_list[-1].kwargs["messages"][0]["content"]
    main = next(
        message["content"]
        for message in models.chat_requests[0]["messages"]
        if message["role"] == "system"
    )
    if language == "en":
        for content in (
            main,
            preparation,
            json.dumps(models.chat_requests[0]["tools"], ensure_ascii=False),
        ):
            assert re.search(r"[\u4e00-\u9fff]", content) is None
        assert "From scratch" in main and "How old are you, or what grade are you in?" in main
        assert "Never think aloud" in main
    else:
        assert LECTURE_PROMPT in main and LECTURE_CHARACTER_PROMPT in main
    header = "Agent course guidance" if language == "en" else "Agent course 的使用指南"
    assert header in preparation
    assert (default_preparation in preparation) == ("preparation" not in configured)
    assert ("Custom preparation" in preparation) == ("preparation" in configured)
    assert (default_handoff in main) == ("handoff" not in configured)
    assert ("Custom handoff" in main) == (override == "both")
    assert (header in main) == (override != "empty_handoff")
    assert "Agent calendar" not in preparation
    assert "Agent calendar" not in main


def test_lecture_persona_respects_selected_language() -> None:
    assert "用中文短句" not in LECTURE_CHARACTER_PROMPT
    assert "用用户选择的语言" in LECTURE_CHARACTER_PROMPT


def test_delegations_follow_the_conversation_language() -> None:
    guides = Path(__file__).resolve().parents[1] / "guidance"
    for prompt in (
        LECTURE_PROMPT,
        (guides / "lecture-handoff.md").read_text(),
        (guides / "lecture-preparation.md").read_text(),
    ):
        assert "已经问过学习者，直接开讲，不要再提问。" not in prompt
        assert "英文" in prompt and "会话语言" in prompt


def test_english_agent_card_and_explicit_guide_paths() -> None:
    from a2a_adapters.capabilities import application_skill
    from interax_work.applications import default_registry

    root = Path(__file__).resolve().parents[1]
    skill = application_skill(default_registry(root / "skills").get("live-lecture"))
    guidance = AgentGuidance(
        preparation=[root / "guidance/lecture-preparation.md"],
        handoff=[root / "guidance/lecture-handoff.md"],
    )
    config = IntentConfig(agent_guidance={"course": guidance})
    for content in (skill.description, intent_prompt(config, "en"), handoff_prompt(config, "en")):
        assert content and re.search(r"[\u4e00-\u9fff]", content) is None
    assert "Live Lecture preparation" in intent_prompt(config, "en")
    assert "Live Lecture handoff" in handoff_prompt(config, "en")
