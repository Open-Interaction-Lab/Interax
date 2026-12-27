"""Rendering projection, validation and consumer integration without a browser or live provider."""

import copy
import json
from unittest.mock import AsyncMock

import pytest

pytest.importorskip("pipecat")
pytest.importorskip("a2a")

from interax_voice.backend.renderable_html import (
    HTML_EXTENSION,
    collection_data,
    model_reference,
)
from interax_voice.backend.ui import RtviBackendBridge
from tests.voice.test_interaction import make_processor, snapshot, update_task


def artifact():
    return {
        "artifactId": "presentation",
        "extensions": [HTML_EXTENSION],
        "parts": [
            {
                "mediaType": "application/json",
                "data": {
                    "htmlId": "deck",
                    "htmlVersion": 1.0,
                    "pages": [
                        {
                            "id": "one",
                            "title": "First page",
                            "html": "<h1>private source</h1>",
                            "baseUri": "https://assets.example/page.html",
                            "viewport": {"width": 1280, "height": 720},
                        }
                    ],
                },
            }
        ],
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda data: data.update(htmlVersion=True),
        lambda data: data.update(htmlVersion=0),
        lambda data: data.update(htmlVersion=1.5),
        lambda data: data.update(htmlId=""),
        lambda data: data.update(pages=None),
        lambda data: data["pages"].append(copy.deepcopy(data["pages"][0])),
        lambda data: data["pages"][0].update(html=""),
        lambda data: data["pages"][0].update(baseUri="/relative"),
        lambda data: data["pages"][0].update(baseUri="javascript:alert(1)"),
        lambda data: data["pages"][0].update(viewport={"width": -1, "height": 20}),
    ],
)
def test_reject_invalid_rendering_fields(change):
    item = artifact()
    change(item["parts"][0]["data"])
    with pytest.raises(ValueError):
        collection_data(item)
    assert model_reference(item) == [{"renderableHtml": "invalid"}]


def test_preserve_empty_snapshots_and_full_payload_but_keep_html_out_of_reference():
    item = artifact()
    item["parts"][0]["data"]["pages"][0]["actions"] = [{"id": "play"}]
    assert collection_data(item) == item["parts"][0]["data"]
    assert "private source" not in json.dumps(model_reference(item))
    assert "actions" not in json.dumps(model_reference(item))
    item["parts"][0]["data"]["pages"] = []
    assert collection_data(item)["pages"] == []


async def test_html_consumer_runs_during_speech_without_model_run_and_projects_tool_references():
    events = AsyncMock()
    processor, aggregator = await make_processor()
    assert processor.html is not None
    ui = RtviBackendBridge(processor.backend, html=processor.html, emit=events)
    await ui.start()
    try:
        processor._user_speaking = True
        task = snapshot()
        task["artifacts"] = [artifact()]
        await update_task(processor, "slides", task)
        await processor.html.flush()
        await ui.flush()
        await processor.html.flush()
        await ui.flush()
        html_events = [
            c.args[0] for c in events.call_args_list if c.args[0]["type"] == "renderable_html"
        ]
        assert len(html_events) == 1
        event = html_events[0]
        assert event["type"] == "renderable_html"
        assert event["data"]["pages"][0]["html"] == "<h1>private source</h1>"
        assert event["taskId"] == task["id"]
        assert HTML_EXTENSION in processor.backend._registry.extensions
        assert "private source" not in json.dumps(processor.views[("slides", task["id"])].reference)
        assert aggregator.frames == []
        await update_task(processor, "slides", {**task, "artifacts": []})
        await processor.html.flush()
        await ui.flush()
        assert sum(c.args[0]["type"] == "renderable_html" for c in events.call_args_list) == 1
    finally:
        await ui.close()
        await processor.cleanup()


async def test_invalid_artifact_emits_local_error_then_a_valid_update_recovers():
    events = AsyncMock()
    processor, _ = await make_processor()
    assert processor.html is not None
    ui = RtviBackendBridge(processor.backend, html=processor.html, emit=events)
    await ui.start()
    try:
        item = artifact()
        item["parts"][0]["data"]["htmlVersion"] = 0
        await update_task(processor, "slides", {**snapshot(), "artifacts": [item]})
        await processor.html.flush()
        await ui.flush()
        assert events.call_args.args[0]["type"] == "renderable_html_error"
        await update_task(processor, "slides", {**snapshot(), "artifacts": [artifact()]})
        await processor.html.flush()
        await ui.flush()
        assert events.call_args.args[0]["type"] == "renderable_html"
    finally:
        await ui.close()
        await processor.cleanup()


async def test_a_page_is_sent_once_and_named_afterwards_and_task_updates_stay_small():
    """Browser messages share the connection with the bot's audio."""
    events = AsyncMock()
    processor, _ = await make_processor()
    assert processor.html is not None
    ui = RtviBackendBridge(processor.backend, html=processor.html, emit=events)
    await ui.start()
    try:
        first = artifact()
        task = {
            **snapshot(),
            "artifacts": [first, {"artifactId": "answer", "parts": [{"text": "好"}]}],
        }
        await update_task(processor, "slides", task)
        await processor.html.flush()
        await ui.flush()
        grown = copy.deepcopy(first)
        data = grown["parts"][0]["data"]
        data["htmlVersion"] = 2.0
        data["pages"].append({"id": "two", "title": "Second page", "html": "<h1>second</h1>"})
        await update_task(processor, "slides", {**task, "artifacts": [grown, task["artifacts"][1]]})
        await processor.html.flush()
        await ui.flush()

        sent = [c.args[0] for c in events.call_args_list]
        collections = [m["data"]["pages"] for m in sent if m["type"] == "renderable_html"]
        assert [sorted(page) for page in collections[0]] == [
            ["baseUri", "html", "htmlKey", "id", "title", "viewport"]
        ]
        again, added = collections[1]
        assert "html" not in again and again["htmlKey"] == collections[0][0]["htmlKey"]
        assert added["html"] == "<h1>second</h1>" and added["htmlKey"] != again["htmlKey"]
        updates = [m["task"] for m in sent if m["type"] == "a2a_task"]
        assert updates and all("private source" not in json.dumps(update) for update in updates)
        kept = {a["artifactId"]: a.get("parts") for a in updates[-1]["artifacts"]}
        assert kept == {"presentation": [], "answer": [{"text": "好"}]}
    finally:
        await ui.close()
        await processor.cleanup()


async def test_context_scope_keeps_foreign_html_out_of_browser_delivery_and_replay():
    from interax_voice.backend.config import A2AConfig
    from interax_voice.backend.interface import BackendInterface
    from interax_voice.backend.renderable_html import RenderableHtml

    async with BackendInterface(config=A2AConfig(), contexts=[("slides", "main")]) as backend:
        html = RenderableHtml(backend)
        await html.start()
        try:
            for context_id in ("main", "preparation"):
                task = {**snapshot(task_id=context_id), "contextId": context_id}
                item = artifact()
                item["parts"][0]["data"]["pages"][0]["html"] = context_id
                task["artifacts"] = [item]
                await backend._update_task("slides", task)
            await html.flush()
            # A newly attached UI must not recover foreign content from either baseline.
            events = AsyncMock()
            ui = RtviBackendBridge(backend, html=html, emit=events)
            await ui.start()
            try:
                await ui.flush()
                payload = json.dumps([call.args[0] for call in events.call_args_list])
                assert "main" in payload
                assert "preparation" not in payload
                assert html.read("slides", "preparation", "presentation") is None
                assert {call.args[0]["type"] for call in events.call_args_list} == {
                    "a2a_task",
                    "renderable_html",
                }
            finally:
                await ui.close()
        finally:
            await html.close()


@pytest.mark.parametrize("lost_first_emit", [True, False], ids=["retry", "eviction"])
async def test_bridge_resends_missing_html_after_failure_or_eviction(lost_first_emit: bool):
    processor, _ = await make_processor()
    assert processor.html is not None
    delivered = []
    attempts = 0

    async def emit(message):
        nonlocal attempts
        if message["type"] != "renderable_html":
            return
        attempts += 1
        if lost_first_emit and attempts == 1:
            raise OSError("send failed before delivery")
        delivered.append(message["data"]["pages"])

    ui = RtviBackendBridge(processor.backend, html=processor.html, emit=emit)
    await ui.start()
    try:
        item = artifact()
        data = item["parts"][0]["data"]
        first = data["pages"][0]
        if not lost_first_emit:
            data["pages"].extend(
                {"id": str(index), "title": str(index), "html": f"<p>{index}</p>"}
                for index in range(400)
            )
        await update_task(processor, "slides", {**snapshot(), "artifacts": [item]})
        await processor.html.flush()
        await ui.flush()
        if not lost_first_emit:
            data.update(htmlVersion=2, pages=[first])
            await update_task(processor, "slides", {**snapshot(), "artifacts": [item]})
            await processor.html.flush()
            await ui.flush()
        assert attempts == 2
        assert delivered[-1][0]["html"] == first["html"]
        await ui.close()
        ui = RtviBackendBridge(processor.backend, html=processor.html, emit=emit)
        await ui.start()
        await ui.flush()
        assert attempts == 3
        assert delivered[-1][0]["html"] == first["html"]
    finally:
        await ui.close()
        await processor.cleanup()


def test_model_reference_normalizes_protobuf_float_html_version_to_int():
    from google.protobuf.json_format import MessageToDict, ParseDict

    from a2a_adapters.artifacts import html_artifact

    proto = html_artifact(
        "session-1",
        "board",
        [{"id": "p1", "title": "First page", "html": "<h1>Hello</h1>"}],
    )
    payload = MessageToDict(proto.parts[0].data)
    payload["htmlVersion"] = 2
    ParseDict(payload, proto.parts[0].data)
    serialized = MessageToDict(proto)
    assert isinstance(serialized["parts"][0]["data"]["htmlVersion"], float)
    ref = model_reference(serialized)
    assert type(ref[0]["htmlVersion"]) is int
    assert ref[0]["htmlVersion"] == 2
