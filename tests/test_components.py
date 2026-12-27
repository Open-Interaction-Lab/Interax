from __future__ import annotations

import asyncio
import json
import re
import shutil
from pathlib import Path

import pytest

from interax_work import RenderboardOperation, StreamingAgent, TaskContext
from interax_work.components import component_document
from interax_work.plans import ComponentBounds
from interax_work.status import parse_status
from interax_work.status_view import StatusSnapshot
from interax_work.streaming import EventEmitter

from .helpers import CallbackExecutor, add_plan, internal_renderboard, internal_session, item

ROOT = Path(__file__).resolve().parents[1]


def configured_agent(tmp_path: Path) -> StreamingAgent:
    directory = tmp_path / "skills" / "custom"
    shutil.copytree(ROOT / "skills/live-slides", directory)
    visual = json.loads((directory / "visual.json").read_text())
    visual["canvas"] = {"width": 1600, "height": 900, "padding": 24, "gap": 12, "max_items": 2}
    visual["layout"] = {
        "single": {"x": 24, "y": 24, "width": 1552, "height": 852},
        "left": {"x": 24, "y": 24, "width": 764, "height": 852},
        "right": {"x": 812, "y": 24, "width": 764, "height": 852},
    }
    (directory / "visual.json").write_text(json.dumps(visual))
    return StreamingAgent(
        name="custom", skill_root=directory.parent, skill_name="custom", workspace_parent=tmp_path
    )


def test_skill_canvas_controls_rendering_limits_and_new_pages(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    bounds = ComponentBounds(x=24, y=24, width=1500, height=120)
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="heading",
            content="<h1>Custom</h1>",
            bounds=bounds,
        )
    )
    before = board.state
    with pytest.raises(ValueError, match="fit the Skill canvas"):
        board.apply(
            RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="overflow",
                content="bad",
                bounds=ComponentBounds(x=1500, y=24, width=101, height=100),
            )
        )
    assert board.state == before
    with pytest.raises(ValueError, match="overlap"):
        board.apply(
            RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="overlapping",
                content="bad",
                bounds=ComponentBounds(x=24, y=100, width=800, height=100),
            )
        )
    assert board.state == before
    board.create_item(0, "second", "second")
    with pytest.raises(ValueError, match="at most 2"):
        board.create_item(0, "third", "third")
    board.update_item(0, "heading", "<h1>Updated</h1>")
    board.rollback_item(0, "heading", 0)
    assert board.state.items[0].bounds == bounds
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=4,
            page_title="A separate subject",
            item_id="topic",
            content="Topic",
        )
    )
    page = board.state.pages[-1]
    assert page.canvas == board.state.pages[0].canvas
    assert page.material_source == board.state.pages[0].material_source
    assert page.title == "A separate subject"
    source = (agent.workspace_root / page.html_path).read_text()
    assert "--canvas-width:1600px" in source
    snapshot = StatusSnapshot.from_document(agent.read_status())
    assert snapshot.renderboard.pages[0].canvas == page.canvas
    renderboard_items = [entry for entry in snapshot.items if entry.kind == "renderboard/item"]
    assert renderboard_items[0].bounds == bounds


def test_component_documents_isolate_markup_and_preserve_source(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    content = "<style>body{color:red}</style><button>Act</button><script>window.count=0;</script>"
    board.create_item(0, "widget", content)
    source = (agent.workspace_root / board.state.pages[0].html_path).read_text()
    assert 'sandbox="allow-scripts allow-downloads"' in source
    assert "<button>Act</button>" not in source
    match = re.search(r'id="interax-page-items">(.*?)</script>', source, re.S)
    assert match
    metadata = json.loads(match.group(1))
    assert content in metadata["items"][0]["html"]
    assert (agent.workspace_root / board.state.items[0].html_path).read_text() == content


def test_component_documents_autoplay_video_with_a_sound_fallback() -> None:
    source = component_document("<video controls src='scene.mp4'></video>")
    assert "video.autoplay=true" in source
    assert "video.play()" in source


def test_component_documents_keep_fragment_links_inside_the_component() -> None:
    source = component_document(
        '<a href="#details">Details</a><section id="details">Text</section>'
    )

    assert "href.startsWith('#')" in source
    assert "scrollIntoView" in source
    assert "video.muted=true" in source
    assert "开启声音" in source
    assert "loadeddata" in source


def test_page_and_unmarked_widgets_follow_the_visible_component(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_item(0, "heading", '<div lang="zh-CN">标题</div>')
    board.create_item(0, "video", "<video></video>")
    source = (agent.workspace_root / board.state.pages[0].html_path).read_text()
    assert '<html lang="zh">' in source
    assert "开启声音" in source and "Enable sound" not in source


def test_hidden_item_changes_advance_page_revision(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_item(0, "scene", "First")
    board.apply(RenderboardOperation(action="hide_item", pageid=0, item_id="scene"))
    hidden = board.state.pages[0]
    board.update_item(0, "scene", "Second")
    updated = board.state.pages[0]
    assert updated.state_version == hidden.state_version + 1
    assert updated.selected_items == hidden.selected_items == ()
    board.delete_item(0, "scene")
    deleted = board.state.pages[0]
    assert deleted.state_version == updated.state_version + 1
    source = (agent.workspace_root / deleted.html_path).read_text()
    metadata = re.search(r'id="interax-page-items">(.*?)</script>', source, re.S)
    assert metadata is not None
    assert json.loads(metadata.group(1))["items"] == []
    board.rollback_item(0, "scene", 0)
    assert board.state.pages[0].state_version == deleted.state_version + 1
    assert board.state.items[0].hidden


def test_page_runtime_publishes_the_same_visibility_used_by_the_shell(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_item(0, "scene", "<p>Scene</p>")
    board.apply(RenderboardOperation(action="hide_item", pageid=0, item_id="scene"))
    source = (agent.workspace_root / board.state.pages[0].html_path).read_text()
    metadata = re.search(r'id="interax-page-items">(.*?)</script>', source, re.S)

    assert metadata is not None
    descriptor = json.loads(metadata.group(1))["items"][0]
    assert descriptor["hidden"] is True
    assert descriptor["revision"] == 0


def test_component_runtime_does_not_echo_events_to_the_source_frame(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_item(0, "first", "<p>First</p>")
    board.create_item(0, "second", "<p>Second</p>")

    runtime = (agent.workspace_root / board.state.pages[0].html_path).read_text()
    assert "const sourceFrame = frames().find(" in runtime
    assert 'if (frame !== sourceFrame) frame.contentWindow.postMessage(update, "*")' in runtime
    assert "const base = update.assetBase" in runtime
    assert "interax-download-request" in runtime
    assert "interax-download" in component_document("<p>Download</p>")
    assert "frame.srcdoc = base + item.html" in runtime


def test_component_runtime_forwards_host_events_to_every_frame(tmp_path: Path) -> None:
    """The host can address all components; late frames receive the latest value on load."""
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_item(0, "first", "<p>First</p>")

    runtime = (agent.workspace_root / board.state.pages[0].html_path).read_text()
    host_branch = runtime.split(
        'if (event.source === parent && update?.type === "interax-component-event"'
    )
    assert len(host_branch) == 2
    forwarded = host_branch[1].split("return;", 1)[0]
    assert "values.set(update.topic, update);" in forwarded
    assert 'frames().forEach((frame) => frame.contentWindow.postMessage(update, "*"));' in forwarded


def test_component_runtime_lets_the_host_hear_component_events(tmp_path: Path) -> None:
    """A component's event reaches the host as well, e.g. the choice a learner picked."""
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_item(0, "first", "<p>First</p>")

    runtime = (agent.workspace_root / board.state.pages[0].html_path).read_text()
    component_branch = runtime.split(
        'if (update?.type === "interax-component-event" && typeof update.topic === "string") {'
    )[1].split("return;", 1)[0]
    assert 'parent.postMessage({ ...update, pageId: state.page_id }, "*");' in component_branch


async def test_interactive_item_kind_focuses_its_isolated_frame(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    items_path = tmp_path / "skills" / "custom" / "items.json"
    items = json.loads(items_path.read_text())
    interactive_kind = next(entry for entry in items["kinds"] if entry["kind"] == "interactive")
    interactive_kind["auto_focus"] = True
    items_path.write_text(json.dumps(items))
    interactive = item(
        "interactive-surface",
        kind="interactive",
        files=(),
        renderboard_operation=RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="interactive",
            content="<button>Act</button>",
            abstract="Interactive surface",
        ),
    )
    add_plan(internal_session(agent), [interactive])

    result = await agent.run(
        executor=CallbackExecutor(lambda context, emit: asyncio.sleep(0, "shown"))
    )

    assert result.completed, result.status.run_error
    source = (agent.workspace_root / agent.read_status().renderboard.pages[0].html_path).read_text()
    metadata = re.search(r'id="interax-page-items">(.*?)</script>', source, re.S)
    assert metadata is not None
    descriptor = json.loads(metadata.group(1))["items"][0]
    assert descriptor["auto_focus"] is True
    assert 'tabindex="0" data-auto-focus="true"' in source


def test_restoration_keeps_deleted_items_hidden_and_validates_agent_show(tmp_path: Path) -> None:
    board = internal_renderboard(configured_agent(tmp_path))
    first = RenderboardOperation(
        action="create_item",
        pageid=0,
        item_id="first",
        content="First",
        bounds=ComponentBounds(x=24, y=24, width=500, height=120),
    )
    board.apply(first)
    board.apply(
        first.model_copy(
            update={
                "item_id": "second",
                "bounds": ComponentBounds(x=600, y=24, width=500, height=120),
            }
        )
    )
    board.delete_item(0, "first")
    board.apply(first.model_copy(update={"item_id": "third"}))
    board.rollback_item(0, "first", 0)
    assert board.state.items[0].hidden
    assert not board.state.items[0].deleted
    before = board.state
    with pytest.raises(ValueError, match="overlap"):
        board.apply(RenderboardOperation(action="show_item", pageid=0, item_id="first"))
    assert board.state == before
    board.delete_item(0, "third")
    board.apply(
        first.model_copy(
            update={
                "item_id": "fourth",
                "bounds": ComponentBounds(x=24, y=300, width=500, height=120),
            }
        )
    )
    before = board.state
    with pytest.raises(ValueError, match="at most 2"):
        board.apply(RenderboardOperation(action="show_item", pageid=0, item_id="first"))
    assert board.state == before
    board.delete_item(0, "fourth")
    board.apply(RenderboardOperation(action="show_item", pageid=0, item_id="first"))
    assert len([item for item in board.state.items if not item.deleted and not item.hidden]) == 2


async def test_generated_replacement_keeps_previous_scene_until_commit(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    bounds = ComponentBounds(x=24, y=24, width=1500, height=800)
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="old",
            content="Old scene",
            bounds=bounds,
        )
    )
    replacement = item(
        "transition",
        files=(),
        generate_content=True,
        renderboard_operation=RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="new",
            content="Loading",
            bounds=bounds,
            replaces=("old",),
            abstract="Replace old with the new scene",
        ),
    )
    add_plan(internal_session(agent), [replacement])

    async def generate(context: TaskContext, emit: EventEmitter) -> str:
        old, new = board.state.items
        assert not old.hidden
        assert new.hidden
        assert board.state.pages[0].selected_items == (("old", 0),)
        return "<h1>New scene</h1>"

    result = await agent.run(executor=CallbackExecutor(generate))
    assert result.completed, result.status.run_error
    old, new = board.state.items
    assert old.hidden
    assert not new.hidden
    assert board.state.pages[0].selected_items == (("new", 1),)
    restored = await agent.restore_item(0, "old", 0)
    assert restored == 1
    assert board.state.items[0].hidden
    assert board.state.pages[0].selected_items == (("new", 1),)


def test_failed_replacement_is_atomic_and_visibility_preserves_revisions(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    bounds = ComponentBounds(x=24, y=24, width=500, height=200)
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            item_id="scene",
            content="Scene",
            bounds=bounds,
        )
    )
    before = board.state
    with pytest.raises(ValueError, match="fit"):
        board.apply(
            RenderboardOperation(
                action="create_item",
                pageid=0,
                item_id="bad",
                content="Bad",
                bounds=ComponentBounds(x=24, y=24, width=2000, height=200),
                replaces=("scene",),
            )
        )
    assert board.state == before
    board.apply(RenderboardOperation(action="hide_item", pageid=0, item_id="scene"))
    assert board.state.pages[0].state_version > before.pages[0].state_version
    assert board.state.items[0].revisions == before.items[0].revisions
    board.apply(RenderboardOperation(action="show_item", pageid=0, item_id="scene"))
    assert board.state.items[0].revisions == before.items[0].revisions


@pytest.mark.parametrize(
    "action", ["update_item", "hide_item", "show_item", "delete_item", "replace", "delete_page"]
)
async def test_restore_supersedes_waiting_writes_and_dependents(
    tmp_path: Path, action: str
) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_page(1)
    board.create_item(1, "scene", "First")
    board.update_item(1, "scene", "Second")
    plans = [
        item(
            "stale",
            files=(),
            renderboard_operation=RenderboardOperation.model_validate(
                {
                    "action": action if action != "replace" else "create_item",
                    "pageid": 1,
                    "item_id": None
                    if action == "delete_page"
                    else ("new-scene" if action == "replace" else "scene"),
                    "content": "Stale" if action in {"update_item", "replace"} else None,
                    "replaces": ("scene",) if action == "replace" else (),
                }
            ),
        ),
        item("dependent", depends_on=("stale",)),
        item("independent"),
    ]
    add_plan(internal_session(agent), plans)
    assert await agent.restore_item(1, "scene", 0) == 2
    assert [plan.status for plan in agent.read_status().plan_items] == [
        "superseded",
        "superseded",
        "pending",
    ]
    assert board.state.current_revision == 2
    assert board.state.last_operation == "restore_item"
    before = board.state
    with pytest.raises(KeyError):
        await agent.restore_item(1, "scene", 999)
    assert board.state == before
    board.delete_item(1, "scene")
    tombstone = board.state.items[0].active_revision
    before = board.state
    with pytest.raises(ValueError, match="content revision"):
        await agent.restore_item(1, "scene", tombstone)
    assert board.state == before


async def test_restore_preserves_current_presentation_and_rejects_deleted_page(
    tmp_path: Path,
) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_page(1)
    board.create_item(1, "scene", "First")
    bounds = ComponentBounds(x=600, y=300, width=500, height=200)
    board.apply(
        RenderboardOperation(
            action="update_item",
            pageid=1,
            item_id="scene",
            content="Second",
            bounds=bounds,
            z_index=7,
            hidden=True,
        )
    )
    assert await agent.restore_item(1, "scene", 0) == 2
    restored = board.state.items[0]
    assert restored.bounds == bounds and restored.z_index == 7 and restored.hidden
    assert (agent.workspace_root / restored.html_path).read_text() == "First"
    board.delete_page(1)
    before = board.state
    with pytest.raises(ValueError, match="deleted"):
        await agent.restore_item(1, "scene", 0)
    assert board.state == before


async def test_generic_item_restore_resolves_renderboard_identity(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_item(0, "scene", "First")
    board.update_item(0, "scene", "Second")

    assert await agent.restore_content_item("renderboard:0:scene", 0) == 2
    restored = board.state.items[0]
    assert restored.active_revision == 2
    assert (agent.workspace_root / restored.html_path).read_text() == "First"
    snapshot = parse_status(agent.status_path.read_text())
    item = next(entry for entry in snapshot.items if entry.id == "renderboard:0:scene")
    assert item.active_revision == 2
    assert [revision.content for revision in item.revisions] == ["First", "Second", "First"]

    with pytest.raises(KeyError, match="revision"):
        await agent.restore_content_item("renderboard:0:scene", 99)
    with pytest.raises(KeyError, match="Item does not exist"):
        await agent.restore_content_item("renderboard:0:missing", 0)


async def test_generators_on_different_pages_overlap_and_same_page_remains_exclusive(
    tmp_path: Path,
) -> None:
    agent = configured_agent(tmp_path)
    started: set[str] = set()
    both_started = asyncio.Event()

    async def generate(context: TaskContext, emit: EventEmitter) -> str:
        started.add(context.item.id)
        if len(started) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), 2)
        return "<p>Completed " + context.item.id + "</p>"

    plans = [
        item(
            identity,
            files=(),
            generate_content=True,
            renderboard_operation=RenderboardOperation(
                action="create_item", pageid=pageid, item_id=identity, content="Loading"
            ),
        )
        for pageid, identity in enumerate(("first", "second"))
    ]
    from interax_work.plans import conflicts

    assert not conflicts(plans[0], plans[1])
    assert conflicts(plans[0], plans[0])
    same_page = plans[1].renderboard_operation.model_copy(update={"pageid": 0})
    assert conflicts(plans[0], plans[1].model_copy(update={"renderboard_operation": same_page}))
    add_plan(internal_session(agent), plans)
    result = await agent.run(executor=CallbackExecutor(generate))
    assert result.completed
    assert both_started.is_set()
    assert all(entry.active_revision == 1 for entry in agent.read_status().renderboard.items)


@pytest.mark.parametrize(("lang", "label"), [("zh-CN", "开启声音"), ("EN-US", "Enable sound")])
def test_video_fallback_uses_component_language(lang: str, label: str) -> None:
    source = component_document(
        f"<div lang='{lang}'><video controls src='scene.mp4'></video></div>"
    )
    assert f"button.textContent='{label}'" in source


@pytest.mark.parametrize(
    ("heading", "language", "label"),
    [
        ("<h1>太阳系</h1>", "zh", "开启声音"),
        ('<h1>Solar system <span lang="zh">太阳系</span></h1>', "en", "Enable sound"),
        ('<h1><span lang="zh">太阳系</span> in English</h1>', "en", "Enable sound"),
    ],
)
def test_unmarked_video_inherits_heading_language(
    tmp_path: Path, heading: str, language: str, label: str
) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.create_item(0, "heading", heading)
    path = board.create_item(0, "video", "<video controls></video>")
    document = (agent.workspace_root / path).read_text()
    assert f'<html lang="{language}">' in document
    frames = re.findall('srcdoc="([^"]+)"', document)
    assert len(frames) == 2 and label in frames[1]


def test_explicit_page_language_survives_unmarked_edits(tmp_path: Path) -> None:
    agent = configured_agent(tmp_path)
    board = internal_renderboard(agent)
    board.apply(
        RenderboardOperation(
            action="create_item",
            pageid=0,
            page_language="en",
            item_id="heading",
            content="<h1>中文引文</h1>",
        )
    )
    board.create_item(0, "video", "<video controls></video>")
    path = board.update_item(0, "heading", "<h1>另一段引文</h1>")
    document = (agent.workspace_root / path).read_text()
    assert '<html lang="en">' in document
    assert "Enable sound" in re.findall('srcdoc="([^"]+)"', document)[1]
