"""Drive real Work plans through loopback A2A and the Chromium voice frontend."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any, Literal, TypedDict

import pytest
from openai.types.responses import ResponseTextDeltaEvent
from playwright.async_api import Page, expect

pytest.importorskip("pipecat")
pytest.importorskip("a2a")
pytest.importorskip("sqlalchemy")

from a2a.utils.errors import InvalidParamsError

from interax_voice.backend.config import A2AConfig
from interax_voice.backend.interface import BackendInterface
from interax_voice.backend.protocol import TERMINAL, state_name
from interax_voice.backend.renderable_html import HTML_EXTENSION, collection_data
from interax_voice.backend.timeline import TIMELINE, TimelineRecords
from interax_work import RenderboardOperation
from interax_work.applications import AgentApplication, ApplicationRegistry
from interax_work.harness import SessionService
from interax_work.items import TResponseStreamEvent
from interax_work.plans import ComponentBounds
from interax_work.streaming import SessionAgent
from interax_work.testing import ScriptedModel, assistant_message
from tests.helpers import item
from tests.test_skill_runtime import root_config
from tests.voice.delivery_helpers import (
    browser_delivery,
    completed_task,
    deliver_to_browser,
    serve_delivery,
)
from tests.voice.test_live_browser import open_voice
from tests.voice.test_live_browser import voice_page as voice_page


class SlideMessage(TypedDict):
    message: str
    context_id: str
    message_id: str


AGENT = "interax"
BODY = "Liquid water covers most of Earth's surface."


def component(
    plan_id: str,
    *,
    item_id: str,
    kind: Literal["heading", "body"],
    content: str,
    page_title: str | None = None,
    action: Literal["create_item", "update_item"] = "create_item",
) -> str:
    bounds = (
        ComponentBounds(x=72, y=40, width=1136, height=112)
        if kind == "heading"
        else ComponentBounds(x=804, y=176, width=404, height=448)
    )
    plan = item(
        plan_id,
        kind=kind,
        files=(),
        resources=("renderboard",),
        pageid=0,
        generate_content=False,
        renderboard_operation=RenderboardOperation(
            action=action,
            pageid=0,
            item_id=item_id,
            content=content,
            bounds=bounds,
            page_title=page_title,
        ),
    )
    return json.dumps({"plan_item": plan.model_dump(mode="json")})


def plan_text(*records: str) -> str:
    return "\n".join(('{"supersede":[]}', *records, ""))


@asynccontextmanager
async def serve_slides(
    tmp_path: Path, model: ScriptedModel
) -> AsyncIterator[tuple[SessionService, A2AConfig]]:
    def use_script(agent: SessionAgent) -> None:
        agent.model = model

    applications = ApplicationRegistry()
    applications.register(
        AgentApplication(name="live-slides", skill="live-slides", configure=use_script)
    )
    service = SessionService(
        root_config(),
        skill_root=Path(__file__).resolve().parents[2] / "skills",
        workspace_parent=tmp_path / "work",
        application_registry=applications,
    )
    async with serve_delivery(
        service, tmp_path / "tasks.sqlite3", application="live-slides"
    ) as config:
        yield service, config


def html_result(task: dict[str, Any]) -> dict[str, Any]:
    (artifact,) = [
        artifact
        for artifact in task["artifacts"]
        if HTML_EXTENSION in artifact.get("extensions", ())
    ]
    return collection_data(artifact)


def user_messages(task: dict[str, Any]) -> list[str]:
    return [message["messageId"] for message in task["history"] if message["role"] == "ROLE_USER"]


async def test_three_rounds_keep_unedited_content_and_replay_original_receipts(
    tmp_path: Path, voice_page: Page
) -> None:
    await open_voice(voice_page)
    initial_heading = component(
        "initial-heading",
        item_id="heading",
        kind="heading",
        content="<h1>Earth</h1>",
        page_title="Earth",
    )
    initial_body = component(
        "initial-body", item_id="facts", kind="body", content=f"<p>{BODY}</p>", page_title="Earth"
    )
    second_heading = component(
        "second-heading",
        item_id="heading",
        kind="heading",
        content="<h1>Blue Planet</h1>",
        action="update_item",
    )
    third_heading = component(
        "third-heading",
        item_id="heading",
        kind="heading",
        content="<h1>Our Home Planet</h1>",
        action="update_item",
    )
    model = ScriptedModel(
        [
            [assistant_message(plan_text(initial_heading, initial_body))],
            [assistant_message(plan_text(second_heading))],
            [assistant_message(plan_text(third_heading))],
        ]
    )
    requests = (
        ("create", "Create a page titled Earth with a fact about water.", "Earth"),
        ("first-edit", "Change only the heading to Blue Planet.", "Blue Planet"),
        ("second-edit", "Change only the heading to Our Home Planet.", "Our Home Planet"),
    )
    slide = voice_page.frame_locator("#html-board iframe")
    heading = slide.frame_locator('iframe[data-item-id="heading"]').get_by_role("heading", level=1)
    facts = slide.frame_locator('iframe[data-item-id="facts"]').get_by_text(BODY, exact=True)
    async with (
        serve_slides(tmp_path, model) as (service, config),
        BackendInterface(config=config, extensions=(HTML_EXTENSION,)) as backend,
        browser_delivery(backend, partial(deliver_to_browser, voice_page)),
    ):
        context_id = ""
        request_ids: list[str] = []
        sent: list[tuple[SlideMessage, dict[str, Any]]] = []
        session = work = None
        last_collection = None
        for index, (message_id, prompt, title) in enumerate(requests, start=1):
            message: SlideMessage = {
                "message": prompt,
                "context_id": context_id,
                "message_id": message_id,
            }
            receipt = await backend.send_message(AGENT, **message)
            task_id = receipt["task"]["id"]
            context_id = context_id or receipt["task"]["contextId"]
            task = await completed_task(backend, AGENT, task_id)
            assert task["contextId"] == context_id
            assert all(task_id != original["id"] for _, original in sent)
            assert user_messages(task) == [message_id]
            sent.append((message, task))

            (session,) = await service.sessions()
            work = await service.delivery_snapshot(session.session_id)
            assert [(entry.input, entry.state) for entry in work.requests] == [
                (earlier_prompt, "completed") for _, earlier_prompt, _ in requests[:index]
            ]
            assert [entry.request_id for entry in work.requests[:-1]] == request_ids
            request_ids.append(work.requests[-1].request_id)
            assert len(set(request_ids)) == index
            assert len(model.calls) == index
            items = {entry.id: entry for entry in work.items}
            plan_requests: dict[str | None, str | None] = {
                plan.id: plan.request_id for plan in work.plan_items
            }
            assert [
                plan_requests[revision.plan_item_id]
                for revision in items["renderboard:0:heading"].revisions
            ] == request_ids
            assert [
                plan_requests[revision.plan_item_id]
                for revision in items["renderboard:0:facts"].revisions
            ] == request_ids[:1]

            collection = html_result(task)
            (page,) = collection["pages"]
            if last_collection is not None:
                assert collection["htmlId"] == last_collection["htmlId"]
                assert page["id"] == last_collection["pages"][0]["id"]
                assert collection["htmlVersion"] > last_collection["htmlVersion"]
            last_collection = collection
            await expect(heading).to_have_text(title)
            await expect(facts).to_be_visible()

        for message, original in sent:
            replay = (await backend.send_message(AGENT, **message))["task"]
            assert replay["id"] == original["id"]
            assert replay["contextId"] == context_id
            assert state_name(replay) == "completed"
            assert user_messages(replay) == [message["message_id"]]
            assert html_result(replay) == html_result(original)

        with pytest.raises(InvalidParamsError, match="messageId was already used"):
            await backend.send_message(
                AGENT, "Replace the whole page.", context_id=context_id, message_id="second-edit"
            )

        assert session is not None and work is not None
        latest = await backend.get_task(AGENT, sent[-1][1]["id"], context_id=context_id)
        assert html_result(latest["task"]) == last_collection
        assert await service.delivery_snapshot(session.session_id) == work
        assert len(model.calls) == len(requests)
        model.assert_complete()
        await expect(heading).to_have_text("Our Home Planet")
        await expect(facts).to_be_visible()


async def test_active_followup_finishes_while_unobserved_and_restores_board(
    tmp_path: Path, voice_page: Page
) -> None:
    await open_voice(voice_page)
    release = asyncio.Event()
    draft = component(
        "draft", item_id="heading", kind="heading", content="<h1>Draft</h1>", page_title="Draft"
    )
    final = component(
        "final",
        item_id="heading",
        kind="heading",
        content="<h1>Final heading</h1>",
        action="update_item",
    )

    draft_plan = plan_text(draft)

    class PausedDraft(ScriptedModel):
        async def stream_response(
            self, *args: Any, **kwargs: Any
        ) -> AsyncIterator[TResponseStreamEvent]:
            stream = super().stream_response(*args, **kwargs)
            assert isinstance(stream, AsyncGenerator)
            async with aclosing(stream) as events:
                async for event in events:
                    yield event
                    if isinstance(event, ResponseTextDeltaEvent) and event.delta == draft_plan:
                        await release.wait()

    model = PausedDraft([[assistant_message(draft_plan)], [assistant_message(plan_text(final))]])
    initial_prompt = "Create a page with the heading Draft."
    followup_prompt = "Use Final heading instead of Draft for the page heading."
    board = voice_page.locator("#html-board iframe")
    heading = board.content_frame.frame_locator('iframe[data-item-id="heading"]').get_by_role(
        "heading", level=1
    )
    async with (
        serve_slides(tmp_path, model) as (service, config),
        BackendInterface(config=config, extensions=(HTML_EXTENSION, TIMELINE)) as backend,
        browser_delivery(backend, partial(deliver_to_browser, voice_page)),
        BackendInterface(config=config, extensions=(HTML_EXTENSION, TIMELINE)) as lookup,
    ):
        try:
            first = await backend.send_message(AGENT, initial_prompt, message_id="draft")
            task_id, context_id = first["task"]["id"], first["task"]["contextId"]
            await expect(heading).to_have_text("Draft")
            assert backend.task_state(AGENT, task_id) not in TERMINAL

            followup = await backend.send_message(
                AGENT, followup_prompt, task_id=task_id, message_id="followup"
            )
            assert followup["task"]["id"] == task_id
            assert followup["task"]["contextId"] == context_id
            assert user_messages(followup["task"]) == ["draft", "followup"]
            assert len(model.calls) == 1

            await backend.unobserve(AGENT, task_id, context_id=context_id)
            retained = backend.snapshot(AGENT, task_id)
            assert retained is not None and state_name(retained) not in TERMINAL
            notifications = TimelineRecords()
            seen = notifications.update(retained)
            assert seen

            release.set()
            await lookup.get_task(AGENT, task_id, context_id=context_id)
            remote = await completed_task(lookup, AGENT, task_id)
            assert backend.snapshot(AGENT, task_id) == retained
            await expect(heading).to_have_text("Draft")
            assert html_result(remote)["htmlVersion"] > html_result(retained)["htmlVersion"]

            (session,) = await service.sessions()
            work = await service.delivery_snapshot(session.session_id)
            assert [(request.input, request.state) for request in work.requests] == [
                (initial_prompt, "superseded"),
                (followup_prompt, "completed"),
            ]
            assert work.requests[0].request_id != work.requests[1].request_id
            assert [(plan.request_id, plan.status) for plan in work.plan_items] == [
                (work.requests[0].request_id, "done"),
                (work.requests[1].request_id, "done"),
            ]

            # The browser remains attached to the original frontend session.
            await backend.observe(AGENT, task_id, context_id=context_id)
            await expect(heading).to_have_text("Final heading")
            recovered = await completed_task(backend, AGENT, task_id)
            assert user_messages(recovered) == ["draft", "followup"]
            assert html_result(recovered) == html_result(remote)

            missed = notifications.update(recovered)
            assert missed and missed[0]["seq"] == seen[-1]["seq"] + 1
            repeated = await backend.observe(AGENT, task_id, context_id=context_id)
            assert notifications.update(repeated["task"]) == []
            assert html_result(repeated["task"]) == html_result(remote)
            assert len(model.calls) == 2
            model.assert_complete()
        finally:
            release.set()
