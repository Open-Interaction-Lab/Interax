from __future__ import annotations

import asyncio
import html
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from interax_work import RenderboardOperation, StreamingAgent, parse_status
from interax_work import plans as plan_contracts

from .helpers import internal_renderboard


def test_identical_content_keeps_revision_and_applies_agent_presentation(tmp_path: Path) -> None:
    agent = StreamingAgent(name="same-content", workspace_parent=tmp_path)
    board = internal_renderboard(agent)
    for identity in ("current", "previous"):
        board.apply(
            RenderboardOperation(
                action="create_item", pageid=0, item_id=identity, content="<p>Keep source</p>"
            )
        )
    board.apply(
        RenderboardOperation(
            action="update_item",
            pageid=0,
            item_id="current",
            content="<p>Keep source</p>",
            expected_revision=0,
            hidden=False,
            z_index=3,
            title="Verified current content",
            replaces=("previous",),
        )
    )
    current, previous = board.state.items
    assert current.title == "Verified current content"
    assert current.z_index == 3 and not current.hidden
    assert current.active_revision == 0 and len(current.revisions) == 1
    assert previous.hidden
    with pytest.raises(ValueError, match="revision"):
        board.apply(
            RenderboardOperation(
                action="update_item",
                pageid=0,
                item_id="current",
                content="<p>Keep source</p>",
                expected_revision=1,
            )
        )


def test_stale_item_edit_preserves_active_and_immutable_versions(tmp_path: Path) -> None:
    agent = StreamingAgent(name="conflict", workspace_parent=tmp_path)
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(action="create_item", pageid=0, item_id="scene", content="first")
    )
    board.apply(
        RenderboardOperation(action="update_item", pageid=0, item_id="scene", content="second")
    )
    before = board.state
    with pytest.raises(ValueError, match="revision"):
        board.apply(
            RenderboardOperation(
                action="update_item",
                pageid=0,
                item_id="scene",
                content="stale",
                expected_revision=0,
            )
        )
    assert board.state == before
    assert (agent.workspace_root / before.items[0].html_path).read_text() == "second"
    assert (agent.workspace_root / before.items[0].revisions[0].html_path).read_text() == "first"


def render_item(operation: RenderboardOperation) -> Any:
    return cast(Any, plan_contracts)._PlanItem(
        id="render-item",
        title="Render one Item",
        abstract="Apply one declared Renderboard operation",
        instruction="Apply the declared Renderboard operation.",
        kind="module",
        acceptance=("The Renderboard operation is active",),
        renderboard_operation=operation,
    )


def test_streaming_agent_creates_default_renderboard_on_demand(tmp_path: Path) -> None:
    agent = StreamingAgent(name="board", workspace_parent=tmp_path)
    assert not agent.read_status().renderboard.enabled
    assert not (agent.workspace_root / "renderboard").exists()
    internal_renderboard(agent)
    page = agent.workspace_root / "renderboard/pages/page-0.html"
    text = page.read_text(encoding="utf-8")
    assert "width: 100%" in text
    assert "background: #ffffff" in text
    assert 'data-pageid="0"' in text
    status = parse_status((agent.workspace_root / "STATUS.md").read_text(encoding="utf-8"))
    assert status.renderboard.pages[0].pageid == 0
    assert status.renderboard.pages[0].abstract
    assert [entry for entry in status.items if entry.kind == "renderboard/item"] == []
    assert "## renderboard" in (agent.workspace_root / "STATUS.md").read_text(encoding="utf-8")


def test_renderboard_copy_on_write_and_rollback(tmp_path: Path) -> None:
    agent = StreamingAgent(name="board", workspace_parent=tmp_path)
    board = internal_renderboard(agent)
    board.apply(RenderboardOperation(action="create_item", pageid=0, item_id="title", content="A"))
    board.apply(RenderboardOperation(action="update_item", pageid=0, item_id="title", content="B"))
    item = board.state.items[0]
    assert item.active_revision == 1
    assert len(item.revisions) == 2
    assert all((agent.workspace_root / revision.html_path).is_file() for revision in item.revisions)
    indexed_paths = {entry.path for entry in agent.read_status().project_tree}
    assert {
        "renderboard/items/page-0/title/revision-0.html",
        "renderboard/items/page-0/title/revision-1.html",
        "renderboard/pages/page-0.html",
    } <= indexed_paths
    board.rollback_item(0, "title", 0)
    rolled_back = board.state.items[0]
    assert rolled_back.active_revision == 2
    assert (agent.workspace_root / rolled_back.html_path).read_text(encoding="utf-8") == "A"
    assert "A" in (agent.workspace_root / "renderboard/pages/page-0.html").read_text(
        encoding="utf-8"
    )


def test_multi_page_operations_and_single_page_constraints(tmp_path: Path) -> None:
    multi = StreamingAgent(name="multi", workspace_parent=tmp_path, renderboard_mode="multi")
    internal_renderboard(multi).apply(RenderboardOperation(action="create_page"))
    assert [page.pageid for page in internal_renderboard(multi).state.pages] == [0, 1]
    assert "renderboard/pages/page-1.html" in {
        entry.path for entry in multi.read_status().project_tree
    }
    internal_renderboard(multi).apply(RenderboardOperation(action="delete_page", pageid=1))
    assert internal_renderboard(multi).state.pages[1].status == "deleted"

    single = StreamingAgent(name="single", workspace_parent=tmp_path)
    with pytest.raises(ValueError, match="cannot create pages"):
        internal_renderboard(single).apply(RenderboardOperation(action="create_page"))


def test_multi_page_can_delete_the_root_page_and_select_the_remaining_page(
    tmp_path: Path,
) -> None:
    agent = StreamingAgent(name="root-delete", workspace_parent=tmp_path, renderboard_mode="multi")
    board = internal_renderboard(agent)
    board.create_item(0, "vpn", "<h1>VPN</h1>")
    board.create_page(1)
    board.create_item(1, "cpp", "<h1>C++</h1>")

    board.delete_page(0)

    state = board.state
    assert state.pages[0].status == "deleted"
    assert state.current_pageid == 1
    assert state.current_item_id == "cpp"
    assert state.pages[1].status == "active"
    with pytest.raises(ValueError, match="one active page"):
        board.delete_page(1)


def test_renderboard_plan_item_executes_exactly_one_operation(tmp_path: Path) -> None:
    agent = StreamingAgent(name="planned", workspace_parent=tmp_path)
    operation = RenderboardOperation(
        action="create_item", pageid=0, item_id="headline", content="<h1>Hello</h1>"
    )
    plan = render_item(operation)
    assert plan.resources == ("renderboard",)
    from .helpers import add_plan, internal_session

    add_plan(internal_session(agent), [plan])
    completed = asyncio.run(agent.run())
    assert completed.completed
    assert internal_renderboard(agent).state.items[0].active_revision == 0
    assert "<h1>Hello</h1>" in html.unescape(
        (agent.workspace_root / "renderboard/pages/page-0.html").read_text(encoding="utf-8")
    )


def test_new_page_clears_previous_item_selection(tmp_path: Path) -> None:
    agent = StreamingAgent(name="pages", workspace_parent=tmp_path, renderboard_mode="multi")
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(
            action="create_item", pageid=0, item_id="title", content="<h1>Solar system</h1>"
        )
    )
    board.apply(RenderboardOperation(action="create_page", pageid=1))
    state = agent.read_status().renderboard
    assert state.current_pageid == 1
    assert state.current_item_id is None
    assert state.current_revision == 0
    board.apply(
        RenderboardOperation(
            action="create_item", pageid=1, item_id="earth", content="<h1>Earth</h1>"
        )
    )
    assert agent.read_status().renderboard.current_item_id == "earth"


def test_a_page_asked_for_on_another_stands_right_after_it(tmp_path: Path) -> None:
    agent = StreamingAgent(name="asked", workspace_parent=tmp_path, renderboard_mode="multi")
    board = internal_renderboard(agent)
    for pageid in range(4):
        board.apply(
            RenderboardOperation(
                action="create_item", pageid=pageid, item_id="slide", content=f"<p>{pageid}</p>"
            )
        )
    # Two pages asked for on page 1, the later one made first, and one more asked for on 2.
    for pageid, asked_on in ((5, 1), (4, 1), (6, 2)):
        board.apply(
            RenderboardOperation(
                action="create_item",
                pageid=pageid,
                item_id="slide",
                content=f"<p>{pageid}</p>",
                page_title=f"Page {pageid}",
                after_pageid=asked_on,
            )
        )

    shown = sorted(board.state.pages, key=lambda page: page.index)
    assert [page.pageid for page in shown] == [0, 1, 4, 5, 2, 6, 3]
    assert [page.index for page in shown] == list(range(7))


def test_renderboard_operation_payload_is_strict() -> None:
    with pytest.raises(ValidationError):
        RenderboardOperation(action="create_item", pageid=0, item_id="title")
    with pytest.raises(ValidationError):
        RenderboardOperation(action="delete_page", pageid=0, item_id="title")


def test_renderboard_accepts_custom_template_and_assets(tmp_path: Path) -> None:
    template = (
        '<!doctype html><main data-pageid="{{pageid}}" data-assets="{{assets}}">{{items}}</main>'
    )
    agent = StreamingAgent(
        name="custom",
        workspace_parent=tmp_path,
        renderboard_template=template,
        renderboard_assets={"logo": "logo.svg"},
    )
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(action="create_item", pageid=0, item_id="hero", content="Hello")
    )
    page_html = (agent.workspace_root / "renderboard/pages/page-0.html").read_text(encoding="utf-8")
    assert "&quot;logo&quot;" in page_html
    assert (agent.workspace_root / "renderboard/assets.json").is_file()


def test_renderboard_page_and_item_abstracts(tmp_path: Path) -> None:
    def plan(_: str, __: Any) -> tuple[RenderboardOperation, ...]:
        return (
            RenderboardOperation(
                action="create_page", pageid=1, title="Animations", abstract="Motion page"
            ),
            RenderboardOperation(
                action="create_item",
                pageid=1,
                item_id="intro",
                content="<p>Hello</p>",
                title="Intro",
                abstract="First visible Item",
            ),
        )

    agent = StreamingAgent(
        name="abstracts",
        workspace_parent=tmp_path,
        renderboard_mode="multi",
        renderboard_planner=plan,
    )
    import asyncio

    async def consume() -> None:
        async for _ in agent.run_streamed(request="Create the abstract Renderboard"):
            pass

    asyncio.run(consume())
    status = agent.read_status()
    assert status.renderboard.pages[1].abstract == "Motion page"
    assert status.renderboard.items[0].title == "Intro"
    assert status.renderboard.items[0].abstract == "First visible Item"
    assert "Motion page" in agent.status_path.read_text()


def test_renderboard_create_operations_supply_display_abstracts() -> None:
    page = RenderboardOperation(action="create_page")
    item = RenderboardOperation(action="create_item", pageid=0, item_id="summary", content="x")

    assert page.abstract == "New page"
    assert item.abstract == "summary"


def test_renderboard_rejects_blank_abstracts() -> None:
    with pytest.raises(ValidationError):
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="summary",
            content="x",
            abstract="   ",
        )


def test_renderboard_visibility_actions_enforce_expected_revision(tmp_path: Path) -> None:
    agent = StreamingAgent(name="vis-rev", workspace_parent=tmp_path)
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="panel",
            content="<p>v0</p>",
            hidden=True,
        )
    )
    board.apply(
        RenderboardOperation(
            action="show_item",
            pageid=0,
            item_id="panel",
            expected_revision=0,
        )
    )
    assert board.state.items[0].hidden is False

    board.apply(
        RenderboardOperation(
            action="update_item",
            pageid=0,
            item_id="panel",
            content="<p>v1</p>",
            hidden=True,
            expected_revision=0,
        )
    )
    assert board.state.items[0].active_revision == 1
    assert board.state.items[0].hidden is True

    with pytest.raises(ValueError, match="Edit conflict"):
        board.apply(
            RenderboardOperation(
                action="show_item",
                pageid=0,
                item_id="panel",
                expected_revision=0,
            )
        )
    assert board.state.items[0].hidden is True

    board.apply(
        RenderboardOperation(
            action="show_item",
            pageid=0,
            item_id="panel",
            expected_revision=1,
        )
    )
    assert board.state.items[0].hidden is False

    with pytest.raises(ValueError, match="Edit conflict"):
        board.apply(
            RenderboardOperation(
                action="hide_item",
                pageid=0,
                item_id="panel",
                expected_revision=0,
            )
        )
    assert board.state.items[0].hidden is False


def test_renderboard_apply_enforces_expected_peer_states_atomically(tmp_path: Path) -> None:
    agent = StreamingAgent(name="peer-precond", workspace_parent=tmp_path)
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="base",
            content="<p>base-v0</p>",
        )
    )
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="overlay",
            content="<p>overlay-v0</p>",
            hidden=True,
        )
    )

    # Matching peer state succeeds.
    board.apply(
        RenderboardOperation(
            action="update_item",
            pageid=0,
            item_id="base",
            content="<p>base-v1</p>",
            expected_revision=0,
        ),
        expected_peer_states={(0, "overlay"): (0, True)},
    )
    base = next(entry for entry in board.state.items if entry.item_id == "base")
    assert base.active_revision == 1

    # Peer revision or visibility drift atomically rejects the update without mutating target.
    board.apply(
        RenderboardOperation(
            action="update_item",
            pageid=0,
            item_id="overlay",
            content="<p>overlay-v1</p>",
            hidden=False,
        )
    )
    with pytest.raises(ValueError, match="Edit conflict"):
        board.apply(
            RenderboardOperation(
                action="update_item",
                pageid=0,
                item_id="base",
                content="<p>base-stale-marker</p>",
                expected_revision=1,
            ),
            expected_peer_states={(0, "overlay"): (0, True)},
        )
    with pytest.raises(ValueError, match="Edit conflict"):
        board.apply(
            RenderboardOperation(
                action="update_item",
                pageid=0,
                item_id="base",
                content="<p>base-stale-vis</p>",
                expected_revision=1,
            ),
            expected_peer_states={(0, "overlay"): (1, True)},
        )
    with pytest.raises(ValueError, match="Edit conflict"):
        board.apply(
            RenderboardOperation(
                action="update_item",
                pageid=0,
                item_id="base",
                content="<p>base-missing-peer</p>",
                expected_revision=1,
            ),
            expected_peer_states={(0, "nonexistent"): (0, False)},
        )
    base_after = next(entry for entry in board.state.items if entry.item_id == "base")
    assert base_after.active_revision == 1
    assert (agent.workspace_root / base_after.html_path).read_text() == "<p>base-v1</p>"
