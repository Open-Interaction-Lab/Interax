from __future__ import annotations

from pathlib import Path

from interax_work import RenderboardOperation, StatusDocument, parse_status, render_status
from interax_work.plans import ConfigRecord, RequestRecord
from interax_work.session import CodingSession
from interax_work.streaming import (
    _planner_plan_items,  # pyright: ignore[reportPrivateUsage]
    _planner_project,  # pyright: ignore[reportPrivateUsage]
    _planner_request_history,  # pyright: ignore[reportPrivateUsage]
)

from .helpers import create_session, internal_renderboard, item


def configured_session(root: Path) -> CodingSession:
    session = create_session(root)
    session.set_configuration(
        [
            ConfigRecord(
                id="agent",
                item_id="config:agent",
                title="Agent policy",
                abstract="One concurrent root Agent",
                value={"concurrency": 1},
            ),
            ConfigRecord(
                id="mcp",
                item_id="config:mcp",
                title="MCP servers",
                abstract="One MCP server enabled",
                value={"servers": ["docs"]},
            ),
        ]
    )
    return session


def test_status_retains_complete_request_history_and_actions(tmp_path: Path) -> None:
    session = configured_session(tmp_path)
    requests = tuple(
        RequestRecord(
            request_id=f"request-{index:02d}",
            input=f"Goal {index}",
            abstract=f"Completed goal {index}",
            state="completed",
        )
        for index in range(20)
    )
    session.store.update(lambda document: {"request_history": requests})
    snapshot = parse_status((tmp_path / "STATUS.md").read_text())
    assert [record.request_id for record in snapshot.requests] == [
        record.request_id for record in requests
    ]
    assert all(record.abstract for record in snapshot.requests)
    assert [record.seq for record in snapshot.actions] == list(range(1, len(snapshot.actions) + 1))
    assert all(record.abstract.strip() for record in snapshot.actions)


def test_planner_context_is_bounded_without_truncating_status(tmp_path: Path) -> None:
    session = configured_session(tmp_path)
    plans = tuple(
        item(f"plan-{index}", status="done", result=f"Full result {index}") for index in range(20)
    ) + (item("pending"),)
    session.store.update(lambda document: {"plan_items": plans})
    document = session.snapshot()
    summaries = _planner_plan_items(document)
    assert len([entry for entry in summaries if entry["status"] == "done"]) == 8
    assert any(entry["id"] == "pending" for entry in summaries)
    assert all("result" not in entry for entry in summaries)
    assert all("instruction" not in entry for entry in summaries)
    assert len(parse_status(render_status(document)).plan_items) == 21
    assert len(_planner_request_history(document)) == 0


def test_planner_context_prioritizes_the_requested_file(tmp_path: Path) -> None:
    session = configured_session(tmp_path)
    target = tmp_path / "dp-code.html"
    target.write_text("<p>code</p>")
    document = session.refresh_index()
    selected = _planner_project(document, "只修改 dp-code.html")
    assert selected[0]["path"] == "dp-code.html"


def test_status_plan_items_publish_frontend_fields_without_private_execution_text(
    tmp_path: Path,
) -> None:
    session = create_session(
        tmp_path,
        plan_items=[item("answer", kind="answer", files=())],
    )
    session.update_item("answer", status="done", result="private-answer")
    text = render_status(session.snapshot())
    plan = parse_status(text).plan_items[0]
    assert plan.kind == "answer"
    assert plan.abstract
    assert not hasattr(plan, "result")
    assert all(
        key not in text for key in ('"progress":', '"instruction":', '"result":', '"project_tree":')
    )


def test_file_and_configuration_revisions_restore_only_their_item(tmp_path: Path) -> None:
    session = configured_session(tmp_path)
    session.record_file_revision(
        path="answer.md",
        content="draft",
        deleted=False,
        plan_item_id="write-answer",
        abstract="Created answer.md with the draft answer",
        operation="create",
    )
    session.record_file_revision(
        path="answer.md",
        content="final",
        deleted=False,
        plan_item_id="edit-answer",
        abstract="Updated answer.md with the final answer",
        operation="write",
    )
    session.set_configuration(
        [
            ConfigRecord(
                id="agent",
                item_id="config:agent",
                title="Agent policy",
                abstract="Two concurrent root Agents",
                value={"concurrency": 2},
            )
        ]
    )
    config_before = next(entry for entry in session.snapshot().configuration if entry.id == "mcp")
    config_item = next(entry for entry in session.snapshot().items if entry.id == "config:agent")
    assert [revision.revision for revision in config_item.revisions] == [0, 1]
    restored = session.restore_config_item("config:agent", 0)
    current = {entry.id: entry for entry in restored.configuration}
    assert current["agent"].value == {"concurrency": 1}
    assert current["mcp"] == config_before
    restored_item = next(entry for entry in restored.items if entry.id == "config:agent")
    assert [revision.revision for revision in restored_item.revisions] == [0, 1, 2]
    file_item = next(entry for entry in restored.items if entry.id == "file:answer.md")
    assert [revision.revision for revision in file_item.revisions] == [0, 1]
    assert file_item.active_revision == 1


async def test_renderboard_restore_appends_revision_and_status_contains_all_content(
    tmp_path: Path,
) -> None:
    configured_session(tmp_path)
    agent = __import__("interax_work").StreamingAgent(name="status", workspace_parent=tmp_path)
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(action="create_item", pageid=0, item_id="scene", content="<p>one</p>")
    )
    board.apply(
        RenderboardOperation(action="update_item", pageid=0, item_id="scene", content="<p>two</p>")
    )
    active = await agent.restore_item(0, "scene", 0)
    assert active == 2
    document = agent.read_status()
    board_item = document.renderboard.items[0]
    assert [revision.revision for revision in board_item.revisions] == [0, 1, 2]
    snapshot = parse_status(agent.status_path.read_text())
    renderboard_item = next(entry for entry in snapshot.items if entry.id == "renderboard:0:scene")
    assert renderboard_item.active_revision == 2
    assert [revision.content for revision in renderboard_item.revisions] == [
        "<p>one</p>",
        "<p>two</p>",
        "<p>one</p>",
    ]
    assert [revision.item_id for revision in renderboard_item.revisions] == ["scene"] * 3
    assert [revision.pageid for revision in renderboard_item.revisions] == [0] * 3
    page = next(entry for entry in snapshot.renderboard.pages if entry.pageid == 0)
    assert page.item_ids == ("renderboard:0:scene",)
    assert page.html is not None and "<iframe" in page.html
    assert page.state_version >= 3
    assert all(plan.abstract for plan in snapshot.plan_items) or not snapshot.plan_items
    assert all(entry.abstract for entry in snapshot.configuration)


def test_revision_numbers_are_local_and_migrations_publish_v3(tmp_path: Path) -> None:
    session = create_session(tmp_path)
    session.record_item_revision(
        item_id="component:a",
        kind="component",
        title="A",
        abstract="Created component A",
        content="a0",
        operation="create",
    )
    session.record_item_revision(
        item_id="component:a",
        kind="component",
        title="A",
        abstract="Updated component A",
        content="a1",
        operation="write",
    )
    session.record_item_revision(
        item_id="component:b",
        kind="component",
        title="B",
        abstract="Created component B",
        content="b0",
        operation="create",
    )
    document = session.snapshot()
    by_id = {entry.id: entry for entry in document.items}
    assert [revision.revision for revision in by_id["component:a"].revisions] == [0, 1]
    assert [revision.revision for revision in by_id["component:b"].revisions] == [0]
    legacy = StatusDocument(
        session_id="legacy",
        plan_items=(item("legacy-plan", status="done", result="legacy result"),),
        request_history=(
            RequestRecord(
                request_id="legacy-request",
                input="Legacy goal",
                abstract="Legacy request",
                state="completed",
            ),
        ),
    )
    blocks = tuple(
        (name, value)
        for name, value in (
            ("session", legacy.model_dump(mode="json", exclude={"plan_items"})),
            ("planItem", [entry.model_dump(mode="json") for entry in legacy.plan_items]),
            ("projectTree", []),
        )
    )
    text = "\n".join(
        f"## {name}\n```json\n{__import__('json').dumps(value)}\n```\n" for name, value in blocks
    )
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    (legacy_root / "STATUS.md").write_text(text)
    reopened = CodingSession.open(legacy_root)
    snapshot = parse_status(reopened.store.path.read_text())
    assert snapshot.schema_version == 3
    assert snapshot.requests[0].request_id == "legacy-request"


def test_reopen_keeps_status_sequence_stable(tmp_path: Path) -> None:
    session = configured_session(tmp_path)
    sequence = session.snapshot().status_seq
    reopened = CodingSession.open(tmp_path)
    assert reopened.snapshot().status_seq == sequence
    assert parse_status((tmp_path / "STATUS.md").read_text()).status_seq == sequence
    (tmp_path / "STATUS.md").write_text("damaged projection")
    recovered = CodingSession.open(tmp_path)
    assert recovered.snapshot().status_seq == sequence
    assert parse_status((tmp_path / "STATUS.md").read_text()).status_seq == sequence


def test_all_configuration_and_item_abstracts_are_present(tmp_path: Path) -> None:
    session = configured_session(tmp_path)
    session.record_item_revision(
        item_id="component:card",
        kind="component",
        title="Card",
        abstract="Created a readable result card",
        content="<p>card</p>",
        operation="create",
    )
    document = session.snapshot()
    assert all(entry.abstract.strip() for entry in document.items)
    assert all(entry.abstract.strip() for entry in document.configuration)
    assert all(
        revision.abstract.strip() for entry in document.items for revision in entry.revisions
    )
    snapshot = parse_status(render_status(document))
    assert all(entry.abstract.strip() for entry in snapshot.items)
    assert all(entry.abstract.strip() for entry in snapshot.configuration)
    assert all(
        revision.abstract.strip() for entry in snapshot.items for revision in entry.revisions
    )
