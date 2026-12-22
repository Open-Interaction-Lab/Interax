from __future__ import annotations

import errno
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from interax_work import (
    FileRef,
    RenderboardItem,
    RenderboardPage,
    RenderboardRevision,
    RenderboardState,
    StatusDocument,
    StatusSnapshot,
    parse_status,
    render_status,
)
from interax_work.plans import TaskMetadata
from interax_work.session import CodingSession
from interax_work.status import StatusStore, renderboard_content
from interax_work.streaming import _parse_plan_proposal  # pyright: ignore[reportPrivateUsage]

from .helpers import add_plan, create_session, item


def test_planner_output_normalizes_model_json_to_internal_plan_items() -> None:
    proposal = _parse_plan_proposal(
        "Planner summary:\n```json\n"
        '{"items": [{"id": "1", "abstract": "Write the module", '
        '"dependencies": [], "resource_keys": [], "files": ["module.py"], '
        '"acceptance_criteria": ["The module runs"]}]}\n```'
    )
    assert proposal.plan_items[0].title == "Write the module"
    assert proposal.plan_items[0].instruction == "Write the module"
    assert proposal.plan_items[0].depends_on == ()
    assert proposal.plan_items[0].files[0].path == "module.py"
    assert proposal.plan_items[0].files[0].access == "write"
    assert proposal.plan_items[0].acceptance == ("The module runs",)


def test_planner_infers_read_access_for_read_only_worker_shorthand() -> None:
    proposal = _parse_plan_proposal(
        json.dumps(
            {
                "plan_items": [
                    {
                        "id": "inspect-source",
                        "kind": "test",
                        "abstract": "Inspect the rendered counter source",
                        "files": ["renderboard/items/page-0/counter/revision-1.html"],
                        "worker_tools": ["read_file"],
                    }
                ]
            }
        )
    )
    reference = proposal.plan_items[0].files[0]
    assert reference.path == "renderboard/items/page-0/counter/revision-1.html"
    assert reference.access == "read"


def test_planner_keeps_write_default_for_paths_without_access_or_read_only_tools() -> None:
    proposal = _parse_plan_proposal(
        json.dumps(
            {
                "plan_items": [
                    {
                        "id": "write-report",
                        "kind": "docs",
                        "abstract": "Write report.md",
                        "files": ["report.md"],
                    },
                    {
                        "id": "update-report",
                        "kind": "docs",
                        "abstract": "Update report.md",
                        "files": [{"path": "report.md"}],
                        "worker_tools": ["edit_file"],
                    },
                ]
            }
        )
    )
    assert proposal.plan_items[0].files[0].access == "write"
    assert proposal.plan_items[1].files[0].access == "write"


def test_planner_output_ignores_extra_renderboard_descriptions() -> None:
    proposal = _parse_plan_proposal(
        '{"plan_items": [{"id": "scene", "title": "Scene", '
        '"abstract": "Render the scene", "renderboard_operation": {'
        '"action": "create_item", "pageid": 0, "item_id": "scene", '
        '"content": "<p>Scene</p>", "requirement": "Model explanation", '
        '"title": "Scene", "abstract": "Scene"}}]}'
    )
    assert proposal.plan_items[0].renderboard_operation is not None
    assert proposal.plan_items[0].renderboard_operation.item_id == "scene"


def test_planner_output_maps_planned_status_to_pending() -> None:
    proposal = _parse_plan_proposal(
        '{"plan_items": [{"id": "draft", "title": "Draft", '
        '"abstract": "Draft the result", "status": "planned", '
        '"resources": ["workspace"]}]}'
    )
    assert proposal.plan_items[0].status == "pending"


@pytest.mark.parametrize(
    "reference",
    [
        {"path": "STATUS.md", "access": "read"},
        {"path": "STATUS.md", "access": "write"},
        {"path": ".interax/status.lock", "access": "read"},
        ".interax/tree.lock",
        ".git/config",
        "pkg/.interax/state.json",
    ],
)
def test_planner_output_returns_owned_path_error_for_correction(reference: Any) -> None:
    with pytest.raises(RuntimeError, match="Session-owned path.*automatically publishes"):
        _parse_plan_proposal(
            json.dumps(
                {
                    "plan_items": [
                        {
                            "id": "verify",
                            "title": "Verify output",
                            "instruction": "Read the rendered output.",
                            "abstract": "Confirm the rendered output is present",
                            "kind": "test",
                            "acceptance": ["The output is present"],
                            "files": [
                                {"path": "renderboard/pages/page-0.html", "access": "read"},
                                reference,
                            ],
                        }
                    ]
                }
            )
        )


def test_public_session_creation_accepts_workspace_only(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        CodingSession.create(tmp_path, plan_items=[item("injected")])  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "path", ["../secret", "/tmp/file", "a/../b", "a\\b", "./file", "a//b", "C:/x"]
)
def test_paths_are_normalized_and_project_relative(path: str) -> None:
    with pytest.raises(ValidationError):
        FileRef(path=path)


def test_line_ranges_are_one_based_and_ordered() -> None:
    assert FileRef(path="a.py", start_line=2, end_line=3).end_line == 3
    for values in ({"start_line": 0}, {"end_line": 4}, {"start_line": 4, "end_line": 2}):
        with pytest.raises(ValidationError):
            FileRef.model_validate({"path": "a.py", **values})


@pytest.mark.parametrize("case", ["cycle", "missing", "duplicate", "self"])
def test_invalid_dependency_graphs_are_rejected(case: str) -> None:
    with pytest.raises(ValidationError):
        plans = {
            "cycle": lambda: (item("a", depends_on=("b",)), item("b", depends_on=("a",))),
            "missing": lambda: (item("a", depends_on=("missing",)),),
            "duplicate": lambda: (item("a"), item("a")),
            "self": lambda: (item("a", depends_on=("a",)),),
        }[case]()
        StatusDocument(session_id="test", plan_items=plans)


def test_status_has_one_compact_plan_section_and_round_trips() -> None:
    document = StatusDocument(
        session_id="test", plan_items=(item("a"), item("b", depends_on=("a",)))
    )
    text = render_status(document)
    assert "Complete frontend data plane" in text
    assert text.count("## planItem\n") == 1
    assert parse_status(text) == StatusSnapshot.from_document(document)
    with pytest.raises(ValueError):
        parse_status(text + text[text.index("## planItem") : text.index("## Renderboard")])
    with pytest.raises(ValueError):
        parse_status("# invalid")


def test_status_serializes_each_component_once() -> None:
    document = StatusDocument(
        session_id="projection",
        task=TaskMetadata(task_id="projection", abstract="A projection task"),
        plan_items=(item("build", abstract="Build the visible result"),),
    )
    text = render_status(document)
    assert text.count('"Build the visible result"') == 1
    assert text.count('"renderboard/pages/page-0.html"') == 1
    assert "projectTree" not in text
    assert "## Plan\n" not in text
    assert "## requests" in text
    assert parse_status(text) == StatusSnapshot.from_document(document)


def test_status_exposes_each_plan_page_and_item_summary_and_file_path() -> None:
    plan = item(
        "compose",
        abstract="Compose the current preview",
        files=(
            FileRef(
                path="src/view.tsx",
                access="write",
                abstract="Preview component",
                purpose="Render the requested view",
            ),
        ),
    )
    page = RenderboardPage(
        pageid=1,
        title="Preview",
        abstract="Interactive preview page",
        html_path="renderboard/pages/page-1.html",
        material_source="renderboard/templates/preview.html",
    )
    revision = RenderboardRevision(
        revision=2,
        html_path="renderboard/items/1/preview/revision-2.html",
        abstract="Updated preview content",
        plan_item_id="compose",
    )
    board_item = RenderboardItem(
        pageid=1,
        item_id="preview",
        title="Preview panel",
        abstract="Current rendered preview",
        html_path=revision.html_path,
        revisions=(revision,),
        active_revision=2,
    )
    document = StatusDocument(
        session_id="projection-details",
        plan_items=(plan,),
        renderboard=RenderboardState(
            mode="multi",
            pages=(
                RenderboardPage(
                    pageid=0,
                    html_path="renderboard/pages/page-0.html",
                    abstract="Root page",
                    role="shell",
                ),
                page,
            ),
            items=(board_item,),
        ),
    )

    text = render_status(document)

    assert '"abstract": "Compose the current preview"' in text
    assert '"src/view.tsx"' in text
    assert '"abstract": "Interactive preview page"' in text
    assert '"html_path": "renderboard/pages/page-1.html"' in text
    assert '"abstract": "Current rendered preview"' in text
    assert '"html_path": "renderboard/items/1/preview/revision-2.html"' in text
    snapshot = parse_status(text)
    assert snapshot == StatusSnapshot.from_document(document)
    pages = {page.pageid: page for page in snapshot.renderboard.pages}
    assert pages[0].item_ids == ()
    assert pages[1].item_ids == ("renderboard:1:preview",)


def test_private_execution_data_stays_out_of_status(tmp_path: Path) -> None:
    session = create_session(tmp_path, plan_items=[item("work")])
    session.store.update(
        lambda _: {
            "progress": "private-planning" * 10_000,
            "run_error": "private-exception",
        }
    )
    session.update_item(
        "work",
        instruction="private-instructions",
        result="private-html" * 10_000,
        progress="private-tool-output",
        last_error="private-stack-trace",
    )
    text = session.store.path.read_text()
    assert "private-planning" not in text
    assert "private-instructions" not in text
    assert "private-html" not in text
    assert "private-tool-output" not in text
    assert "private-exception" in text
    assert "private-stack-trace" in text
    assert parse_status(text).plan_items[0].needs_attention
    assert session.snapshot().plan_items[0].result == "private-html" * 10_000
    assert session.store.state_path.stat().st_mode & 0o777 == 0o600
    reopened = CodingSession.open(tmp_path)
    assert reopened.snapshot() == session.snapshot()


def test_model_deltas_leave_frontend_revision_and_file_unchanged(tmp_path: Path) -> None:
    session = create_session(tmp_path, plan_items=[item("work")])
    previous = session.store.path.read_bytes()
    modified = session.store.path.stat().st_mtime_ns
    session.update_item("work", progress="one model delta", last_event="text_delta")
    session.update_item("work", progress="another model delta", last_event="text_delta")
    assert session.store.path.read_bytes() == previous
    assert session.store.path.stat().st_mtime_ns == modified
    assert session.snapshot().plan_items[0].progress == "another model delta"
    session.start_item("work")
    assert (
        parse_status(session.store.path.read_text()).status_seq
        > parse_status(previous.decode()).status_seq
    )


def test_open_repairs_projection_from_private_state(tmp_path: Path) -> None:
    session = create_session(tmp_path, plan_items=[item("work")])
    session.store.path.write_text("interrupted public projection")
    reopened = CodingSession.open(tmp_path)
    assert parse_status(reopened.store.path.read_text()).plan_items[0].id == "work"


def test_status_read_reopens_after_a_stale_shared_filesystem_handle(
    tmp_path: Path,
) -> None:
    session = create_session(tmp_path)
    expected_session_id = session.store.read().session_id
    state_path = session.store.state_path
    read_text = Path.read_text
    attempts = 0

    def read_with_stale_first_attempt(
        path: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        nonlocal attempts
        if path == state_path and attempts == 0:
            attempts += 1
            raise OSError(errno.ESTALE, "Stale file handle", str(path))
        return read_text(path, encoding=encoding, errors=errors)

    with patch.object(Path, "read_text", read_with_stale_first_attempt):
        actual_session_id = StatusStore(session.root).read().session_id

    assert actual_session_id == expected_session_id
    assert attempts == 1


def test_renderboard_projection_reopens_after_a_stale_shared_filesystem_handle(
    tmp_path: Path,
) -> None:
    session = create_session(tmp_path)
    html_path = "renderboard/pages/page-0.html"
    page_path = session.root / html_path
    page_path.parent.mkdir(parents=True)
    page_path.write_text("<p>Page</p>")
    session.store.update(
        lambda document: {
            "renderboard": RenderboardState(
                mode="multi",
                pages=(
                    RenderboardPage(
                        pageid=0, html_path=html_path, title="Page", abstract="Test page"
                    ),
                ),
            )
        }
    )
    state = session.snapshot()
    read_text = Path.read_text
    attempts = 0

    def read_with_stale_first_attempt(
        path: Path, encoding: str | None = None, errors: str | None = None
    ) -> str:
        nonlocal attempts
        if path == page_path and attempts == 0:
            attempts += 1
            raise OSError(errno.ESTALE, "Stale file handle", str(path))
        return read_text(path, encoding=encoding, errors=errors)

    with patch.object(Path, "read_text", read_with_stale_first_attempt):
        contents = renderboard_content(state, session.root)

    assert contents[html_path] == "<p>Page</p>"
    assert attempts == 1


def test_open_migrates_legacy_status_without_losing_execution_data(tmp_path: Path) -> None:
    document = StatusDocument(session_id="legacy", plan_items=(item("work"),), progress="private")
    metadata = document.model_dump(mode="json", exclude={"plan_items", "project_tree"})
    blocks: tuple[tuple[str, Any], ...] = (
        ("session", metadata),
        ("planItem", [plan.model_dump(mode="json") for plan in document.plan_items]),
        ("projectTree", []),
    )
    legacy = "\n".join(f"## {name}\n```json\n{json.dumps(value)}\n```\n" for name, value in blocks)
    (tmp_path / "STATUS.md").write_text(legacy)
    session = CodingSession.open(tmp_path)
    assert session.snapshot() == document
    assert "private" not in session.store.path.read_text()
    assert parse_status(session.store.path.read_text()).schema_version == 3


def test_legacy_task_abstract_loads_into_task_metadata() -> None:
    document = StatusDocument.model_validate(
        {
            "session_id": "legacy",
            "task": {"task_id": "legacy", "name": "Legacy task"},
            "task_abstract": "Migrated task summary",
        }
    )

    assert document.task is not None
    assert document.task.abstract == "Migrated task summary"
    assert "task_abstract" not in document.model_dump(mode="json")


def test_plan_item_abstract_is_required_and_normalized() -> None:
    plan = item("summary", abstract="  Implement\nvisible status  ")
    assert plan.abstract == "Implement visible status"

    with pytest.raises(ValidationError):
        item("empty-summary", abstract="  \n ")


def test_add_batch_is_validated_before_atomic_commit(tmp_path: Path) -> None:
    session = create_session(tmp_path, plan_items=[item("a")])
    previous = (tmp_path / "STATUS.md").read_bytes()
    with pytest.raises(ValidationError):
        add_plan(session, [item("b", depends_on=("missing",))])
    assert (tmp_path / "STATUS.md").read_bytes() == previous
    document = add_plan(session, [item("b", depends_on=("a",)), item("c", depends_on=("b",))])
    assert [plan.id for plan in document.plan_items] == ["a", "b", "c"]
    with pytest.raises(ValueError, match="fresh pending"):
        add_plan(session, [item("fake", status="done")])
    with pytest.raises(FileExistsError):
        CodingSession.create(tmp_path)


def test_store_serializes_concurrent_writers_without_lost_updates(tmp_path: Path) -> None:
    session = CodingSession.create(tmp_path)
    initial = session.snapshot().status_seq

    def append(number: int) -> None:
        add_plan(CodingSession.open(tmp_path), [item(f"item_{number}")])
        for _ in range(5):
            assert parse_status((tmp_path / "STATUS.md").read_text()).session_id

    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(append, range(20)))
    assert len(session.snapshot().plan_items) == 20
    assert session.snapshot().status_seq == initial + 20


def test_status_symlinks_and_metadata_symlinks_are_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "project"
    root.mkdir()
    (root / ".interax").symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        CodingSession.create(root)


def test_deep_dependency_graph_does_not_depend_on_python_recursion_limit() -> None:
    plans = tuple(
        item(f"task_{number}", depends_on=(f"task_{number - 1}",) if number else ())
        for number in range(1500)
    )
    document = StatusDocument(session_id="deep", plan_items=plans)
    assert len(parse_status(render_status(document)).plan_items) == 1500
