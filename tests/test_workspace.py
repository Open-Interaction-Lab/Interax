from __future__ import annotations

from pathlib import Path

import pytest

from interax_work import FileRef, TaskContext, TextEdit
from interax_work.session import CodingSession

from .helpers import add_plan, create_session, item


def test_exact_edits_preserve_bytes_and_reject_ambiguous_or_stale_changes(tmp_path: Path) -> None:
    plan = item("edit", files=(FileRef(path="value.py", access="write"),))
    session = create_session(tmp_path, plan_items=[plan])
    workspace = TaskContext(session, plan).workspace
    path = tmp_path / "value.py"
    original = b"# preserve\r\nvalue = 1\r\n# preserve\r\n"
    path.write_bytes(original)
    workspace.edit_file("value.py", (TextEdit(old="value = 1", new="value = 2"),))
    expected = original.replace(b"value = 1", b"value = 2")
    assert path.read_bytes() == expected
    with pytest.raises(ValueError, match="found 2"):
        workspace.edit_file("value.py", (TextEdit(old="# preserve", new="# changed"),))
    with pytest.raises(ValueError, match="source changed"):
        workspace.edit_file(
            "value.py", (TextEdit(old="value = 2", new="value = 3"),), expected_sha256="stale"
        )
    assert path.read_bytes() == expected


def test_readmes_are_one_level_preserve_prose_and_follow_file_changes(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# Human guide\n\nKeep this paragraph.\n")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "inner").mkdir()
    (tmp_path / "pkg" / "inner" / "example.py").write_text("value = 1\n")
    session = CodingSession.create(tmp_path)
    root_readme = (tmp_path / "README.md").read_text()
    assert "Keep this paragraph." in root_readme
    assert '"pkg" — directory' in root_readme
    assert "example.py" not in root_readme
    for directory in (tmp_path, tmp_path / "pkg", tmp_path / "pkg" / "inner"):
        assert (directory / "README.md").is_file()
    assert '"inner" — directory' in (tmp_path / "pkg" / "README.md").read_text()
    assert "example.py" not in (tmp_path / "pkg" / "README.md").read_text()
    previous = (tmp_path / "README.md").read_bytes()
    session.refresh_index()
    assert (tmp_path / "README.md").read_bytes() == previous
    assert any(entry.path == "pkg/inner/example.py" for entry in session.snapshot().project_tree)


def test_workspace_records_actual_lines_and_preserves_file_mode(tmp_path: Path) -> None:
    path = tmp_path / "script.py"
    path.write_text("first\nsecond\nthird\n")
    path.chmod(0o755)
    plan = item(
        "edit", files=(FileRef(path="script.py", access="write", start_line=2, end_line=2),)
    )
    session = create_session(tmp_path, plan_items=[plan])
    workspace = TaskContext(session, plan).workspace
    changes = workspace.write_file("script.py", "first\nreplacement\nthird\n")
    assert len(changes) == 1
    assert changes[0].start_line == changes[0].end_line == 2
    assert changes[0].before_start_line == changes[0].before_end_line == 2
    assert path.stat().st_mode & 0o777 == 0o755
    assert session.snapshot().plan_items[0].changes == changes
    assert workspace.read_file("script.py", start_line=2, end_line=2) == "replacement\n"


def test_workspace_reads_undeveloped_write_file_as_empty(tmp_path: Path) -> None:
    plan = item("create", files=(FileRef(path="new.py", access="write"),))
    session = create_session(tmp_path, plan_items=[plan])
    workspace = TaskContext(session, plan).workspace

    assert workspace.read_file("new.py") == ""
    workspace.write_file("new.py", "value = 1\n")
    assert workspace.read_file("new.py") == "value = 1\n"


def test_workspace_keeps_missing_read_file_as_error(tmp_path: Path) -> None:
    plan = item("inspect", files=(FileRef(path="missing.py", access="read"),))
    session = create_session(tmp_path, plan_items=[plan])
    workspace = TaskContext(session, plan).workspace

    with pytest.raises(FileNotFoundError):
        workspace.read_file("missing.py")


def test_new_directories_receive_indexes_and_deletions_update_them(tmp_path: Path) -> None:
    plan = item("edit", files=(FileRef(path="pkg/value.py", access="write"),))
    session = create_session(tmp_path, plan_items=[plan])
    workspace = TaskContext(session, plan).workspace
    workspace.write_file("pkg/value.py", "value = 1\n")
    assert (tmp_path / "pkg" / "README.md").is_file()
    assert '"value.py" — file' in (tmp_path / "pkg" / "README.md").read_text()
    assert any(change.operation == "index" for change in session.snapshot().plan_items[0].changes)
    deletion = item("delete", files=(FileRef(path="pkg/value.py", access="delete"),))
    add_plan(session, [deletion])
    changes = TaskContext(session, deletion).workspace.delete_file("pkg/value.py")
    assert changes[0].operation == "delete"
    assert changes[0].start_line is None
    assert changes[0].before_start_line == 1
    assert "value.py" not in (tmp_path / "pkg" / "README.md").read_text()


def test_workspace_rejects_undeclared_access_control_files_and_symlinks(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("private")
    (tmp_path / "link.txt").symlink_to(outside)
    plan = item(
        "edit",
        files=tuple(
            FileRef(path=path, access="write")
            for path in ("link.txt", "STATUS.md", ".interax/file")
        ),
    )
    session = create_session(tmp_path, plan_items=[plan])
    workspace = TaskContext(session, plan).workspace
    for path in ("other.py", "link.txt", "STATUS.md", ".interax/file"):
        with pytest.raises(PermissionError):
            workspace.write_file(path, "overwrite")
    assert outside.read_text() == "private"
    assert not (tmp_path / "other.py").exists()


def test_managed_readme_cannot_be_deleted(tmp_path: Path) -> None:
    plan = item("delete", files=(FileRef(path="README.md", access="delete"),))
    session = create_session(tmp_path, plan_items=[plan])
    with pytest.raises(PermissionError, match="README"):
        TaskContext(session, plan).workspace.delete_file("README.md")


def test_index_preserves_existing_readme_bytes_and_is_idempotent(tmp_path: Path) -> None:
    original = b"# Handwritten\r\n\r\nKeep these exact line endings.\r\n"
    readme = tmp_path / "README.md"
    readme.write_bytes(original)
    session = CodingSession.create(tmp_path)
    first = readme.read_bytes()
    assert first.startswith(original)
    session.refresh_index()
    assert readme.read_bytes() == first
