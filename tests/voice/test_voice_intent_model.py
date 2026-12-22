"""Persistent Intent conversations, input deltas and history compaction."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("pipecat")

from voice_intent.config import AgentGuidance, IntentConfig
from voice_intent.model import Decision, IntentModel


async def test_system_prefix_is_stable_across_dynamic_snapshots(tmp_path):
    guide = tmp_path / "prepare.md"
    guide.write_text("Prepare reusable pages.")
    model = IntentModel(
        IntentConfig(
            api_key_env=None,
            agent_guidance={"a": AgentGuidance(preparation=[guide])},
        )
    )
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=Decision().model_dump_json()),
                )
            ]
        )
    )
    model.client.chat.completions.create = create
    model.set_agents([{"agent": "b"}, {"agent": "a"}])
    try:
        await model({"dialogue": ["first"]})
        guide.write_text("Changed instructions for the next session.")
        await model({"dialogue": ["second"]})
        first, second = [call.kwargs["messages"] for call in create.call_args_list]
        assert first[0] == second[0]
        assert "Prepare reusable pages." in first[0]["content"]
        assert first[1] == second[1]
        assert second[2]["role"] == "assistant"
        assert second[3]["role"] == "user"
        assert first[0]["content"].index('"agent": "a"') < first[0]["content"].index('"agent": "b"')
        assert len(first) == 2
        assert len(second) == 4
    finally:
        await model.close()


async def test_intent_history_appends_decisions_and_only_new_dialogue():
    model = IntentModel(IntentConfig(api_key_env=None))
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=Decision(memo="Remember the goal").model_dump_json()
                    )
                )
            ]
        )
    )
    model.client.chat.completions.create = create
    try:
        first = {"role": "user", "content": "Explain objects"}
        second = {"role": "user", "content": "Prepare examples next"}
        await model({"dialogue": [first], "dialogue_revision": 1, "work": []})
        await model({"dialogue": [first, second], "dialogue_revision": 2, "work": []})
        await model({"dialogue": [first, second], "dialogue_revision": 2, "work": []})
        requests = [call.kwargs["messages"] for call in create.call_args_list]
        assert [len(messages) for messages in requests] == [2, 4, 6]
        assert requests[1][:-1] == requests[2][:-3]
        assert json.loads(requests[1][-1]["content"])["dialogue"] == [second]
        assert json.loads(requests[2][-1]["content"])["dialogue"] == []
        assert json.loads(requests[2][2]["content"])["memo"] == "Remember the goal"
    finally:
        await model.close()


async def test_intent_compaction_preserves_recent_rounds_and_failed_summary_keeps_history():
    from voice_intent.prompt import COMPACT_PROMPT

    model = IntentModel(
        IntentConfig(
            api_key_env=None,
            compact_trigger_chars=8000,
            compact_keep_rounds=2,
        )
    )
    requests = []
    summaries = []
    fail_summary = False

    async def create(**kwargs):
        messages = kwargs["messages"]
        if messages[0]["content"] == COMPACT_PROMPT:
            summaries.append(json.loads(messages[1]["content"]))
            content = "{}" if fail_summary else json.dumps({"summary": "The user wants examples."})
        else:
            requests.append(messages)
            content = Decision(memo="next step").model_dump_json()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    model.client.chat.completions.create = AsyncMock(side_effect=create)
    try:
        for index in range(3):
            await model({"dialogue": [str(index)], "work": [], "padding": "x" * 4000})
        old = list(model._history)
        await model({"dialogue": ["new"], "work": []})
        assert summaries[0]["rounds"] == old[:2]
        assert requests[-1][-5:-1] == old[-4:]
        assert "The user wants examples." in requests[-1][1]["content"]
        assert requests[-1][0] == requests[0][0]
        assert len(model._history) == 6  # Two retained rounds plus the new one.
        history = list(model._history)
        fail_summary = True
        with pytest.raises(ValueError, match="no summary"):
            await model({"dialogue": ["failure"], "work": [], "padding": "y" * 8000})
        assert model._history == history
        assert model._summary == "The user wants examples."
        assert summaries[-1]["previous_summary"] == model._summary
    finally:
        await model.close()


async def test_failed_decision_keeps_history_and_retries_unseen_dialogue():
    def response(content):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    model = IntentModel(IntentConfig(api_key_env=None))
    create = AsyncMock(
        side_effect=[
            response(Decision(memo="original goal").model_dump_json()),
            response("invalid JSON"),
            response("still invalid"),
            response(Decision(memo="revised goal").model_dump_json()),
        ]
    )
    model.client.chat.completions.create = create
    first = {"role": "user", "content": "Prepare examples"}
    second = {"role": "user", "content": "Keep them short"}
    third = {"role": "user", "content": "Use Python"}
    try:
        await model({"dialogue": [first], "dialogue_revision": 1, "work": []})
        history = list(model._history)
        with pytest.raises(ValueError):
            await model({"dialogue": [first, second], "dialogue_revision": 2, "work": []})
        assert model._history == history
        assert model._dialogue_revision == 1
        await model({"dialogue": [first, second, third], "dialogue_revision": 3, "work": []})
        request = create.call_args.kwargs["messages"]
        assert request[1:-1] == history
        assert json.loads(request[-1]["content"])["dialogue"] == [second, third]
        assert len(model._history) == 4
    finally:
        await model.close()


async def test_repeated_compaction_carries_summary_and_preserves_latest_ownership():
    summaries = []
    requests = []
    from voice_intent.prompt import COMPACT_PROMPT

    async def create(**kwargs):
        messages = kwargs["messages"]
        if messages[0]["content"] == COMPACT_PROMPT:
            summaries.append(json.loads(messages[1]["content"]))
            content = json.dumps({"summary": f"Earlier preparation, summary {len(summaries)}"})
        else:
            requests.append(messages)
            content = Decision().model_dump_json()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    model = IntentModel(
        IntentConfig(
            api_key_env=None,
            compact_trigger_chars=8000,
            compact_keep_rounds=1,
        )
    )
    model.client.chat.completions.create = AsyncMock(side_effect=create)
    prepared = {"agent": "a", "context_id": "c", "task_id": "t", "owner": "intent"}
    try:
        await model({"work": [prepared], "dialogue": [], "padding": "x" * 8000})
        await model({"work": [prepared], "dialogue": [], "padding": "x" * 8000})
        await model({"work": [], "yielded_contexts": [{"agent": "a", "context_id": "c"}]})
        latest_pair = list(model._history[-2:])
        await model({"work": [], "yielded_contexts": [], "padding": "x" * 8000})
        assert len(summaries) == 2
        assert summaries[-1]["previous_summary"] == "Earlier preparation, summary 1"
        assert requests[-1][-3:-1] == latest_pair
        assert json.loads(requests[-1][-3]["content"])["work"] == []
        assert json.loads(requests[-1][-1]["content"])["work"] == []
        assert json.loads(requests[-1][-1]["content"])["yielded_contexts"] == []
        assert len(model._history) == 4
    finally:
        await model.close()
