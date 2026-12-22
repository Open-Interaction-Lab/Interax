"""Private execution persistence and compact, Agent-owned STATUS publication."""

from __future__ import annotations

import errno
import json
import os
import re
import stat
import tempfile
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .plans import StatusDocument, utc_now
from .status_view import StatusSnapshot


class SessionBusyError(RuntimeError):
    """Another scheduler owns the same session."""


def read_text(path: Path, encoding: str = "utf-8") -> str:
    """Reopen one shared-filesystem path after a stale-handle error."""
    try:
        return path.read_text(encoding=encoding)
    except OSError as error:
        if error.errno != errno.ESTALE:
            raise
        return path.read_text(encoding=encoding)


@dataclass(frozen=True)
class StatusReader:
    """Read-only view of the STATUS.md file owned by one StreamingAgent.

    Planning, execution, Renderboard changes, and STATUS persistence remain Agent operations.
    """

    _path: Path

    def read_text(self, encoding: str = "utf-8", errors: str | None = None) -> str:
        return self._path.read_text(encoding=encoding, errors=errors)

    def read_bytes(self) -> bytes:
        return self._path.read_bytes()

    def read(self) -> StatusSnapshot:
        return parse_status(self.read_text())

    def exists(self) -> bool:
        return self._path.exists()

    def is_file(self) -> bool:
        return self._path.is_file()

    def __str__(self) -> str:
        return str(self._path)

    def __repr__(self) -> str:
        return f"StatusReader({self._path!s})"


@contextmanager
def file_lock(path: Path, *, blocking: bool = True) -> Generator[None]:
    """POSIX advisory locks are released by the OS even after a process crash."""
    import fcntl

    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Session control paths require regular filesystem entries")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise SessionBusyError(f"Session is already in use: {path.parent.parent}") from error
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def atomic_write(path: Path, text: str, *, mode: int | None = None) -> None:
    if path.is_symlink():
        raise ValueError("Refusing to replace a symlink")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(
            descriptor,
            mode
            if mode is not None
            else stat.S_IMODE(path.stat().st_mode)
            if path.exists()
            else 0o644,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def render_status(document: StatusDocument | StatusSnapshot, *, root: Path | None = None) -> str:
    snapshot = (
        StatusSnapshot.from_document(
            document,
            renderboard_content=renderboard_content(document, root),
        )
        if isinstance(document, StatusDocument)
        else document
    )
    blocks = (
        ("session", "## session", snapshot.session.model_dump(mode="json")),
        (
            "requests",
            "## requests",
            [record.model_dump(mode="json") for record in snapshot.requests],
        ),
        (
            "planItem",
            "## planItem",
            [item.model_dump(mode="json") for item in snapshot.plan_items],
        ),
        (
            "configuration",
            "## configuration",
            [entry.model_dump(mode="json") for entry in snapshot.configuration],
        ),
        (
            "items",
            "## items",
            [item.model_dump(mode="json") for item in snapshot.items],
        ),
        (
            "actions",
            "## actions",
            [record.model_dump(mode="json") for record in snapshot.actions],
        ),
        ("renderboard", "## renderboard", snapshot.renderboard.model_dump(mode="json")),
    )

    def encode(value: Any) -> str:
        if isinstance(value, list):
            return (
                "[\n"
                + ",\n".join(
                    json.dumps(record, ensure_ascii=False, separators=(",", ": "))
                    for record in value
                )
                + "\n]"
            )
        return json.dumps(value, ensure_ascii=False, separators=(",", ": "))

    return (
        "# Session STATUS\n\n"
        "Complete frontend data plane. This file is the sole backend result surface; "
        "external access is read-only.\n\n"
        + "\n".join(
            f"<!-- interax:{key}:begin -->\n{heading}\n```json\n"
            f"{encode(value)}\n```\n"
            f"<!-- interax:{key}:end -->\n"
            for key, heading, value in blocks
        )
    )


def renderboard_content(document: StatusDocument, root: Path | None) -> dict[str, str]:
    """Read immutable Renderboard revisions once so STATUS remains self-contained."""
    if root is None:
        return {}
    content: dict[str, str] = {}
    for page in document.renderboard.pages:
        path = root / page.html_path
        if path.is_file() and not path.is_symlink():
            content[page.html_path] = read_text(path)
    for item in document.renderboard.items:
        for revision in item.revisions:
            if revision.content is not None or revision.deleted:
                continue
            path = root / revision.html_path
            if path.is_file() and not path.is_symlink():
                content[revision.html_path] = read_text(path)
    return content


def _legacy_projection(blocks: dict[str, Any]) -> StatusSnapshot:
    """Project a v1/v2 STATUS without discarding its existing legacy fields."""
    if {"session", "planItem", "projectTree"} <= blocks.keys():
        document = _legacy_document(blocks)
    elif {"session", "planItem", "mode", "pages", "Items"} <= blocks.keys():
        metadata = dict(blocks["session"])
        metadata.pop("schema_version", None)
        enabled = metadata.pop("renderboard_enabled", True)
        document = StatusDocument.model_validate(
            {
                **metadata,
                "plan_items": blocks["planItem"],
                "renderboard": {
                    "enabled": enabled,
                    "mode": blocks["mode"],
                    "pages": blocks["pages"],
                    "items": blocks["Items"],
                },
            }
        )
    else:
        raise ValueError("Legacy STATUS requires session, planItem and Renderboard sections")
    return StatusSnapshot.from_document(document)


def parse_status(text: str) -> StatusSnapshot:
    blocks = _sections(text)
    session = blocks.get("session")
    if not isinstance(session, dict):
        raise ValueError("STATUS requires a session JSON section")
    if session.get("schema_version", 1) != 3:
        return _legacy_projection(blocks)
    required = {
        "session",
        "requests",
        "planItem",
        "configuration",
        "items",
        "actions",
        "renderboard",
    }
    if set(blocks) != required:
        raise ValueError(
            "STATUS v3 requires session, requests, planItem, configuration, items, "
            "actions and renderboard sections"
        )
    metadata = dict(blocks["session"])
    metadata.pop("schema_version", None)
    renderboard_enabled = metadata.pop("renderboard_enabled", False)
    renderboard = dict(blocks["renderboard"])
    renderboard["enabled"] = renderboard.get("enabled", renderboard_enabled)
    return StatusSnapshot.model_validate(
        {
            "session": {**metadata, "renderboard_enabled": renderboard_enabled},
            "requests": blocks["requests"],
            "plan_items": blocks["planItem"],
            "configuration": blocks["configuration"],
            "items": blocks["items"],
            "actions": blocks["actions"],
            "renderboard": renderboard,
        }
    )


def _legacy_sections(text: str) -> dict[str, Any]:
    """Compatibility name retained for older host-side imports."""
    return _sections(text)


def _legacy_blocks_roundtrip(blocks: dict[str, Any]) -> str:
    """Render one legacy-shaped document for migration tests and diagnostics."""
    metadata = dict(blocks["session"])
    metadata["renderboard_enabled"] = blocks.get("mode", "single") == "multi" and False
    blocks = {
        **blocks,
        "session": metadata,
    }
    return _render_blocks(blocks)


def _render_blocks(blocks: dict[str, Any]) -> str:
    headings = {
        "session": "## session",
        "requests": "## requests",
        "planItem": "## planItem",
        "configuration": "## configuration",
        "items": "## items",
        "actions": "## actions",
        "renderboard": "## renderboard",
        "mode": "## Renderboard\n\n### mode",
        "pages": "### pages",
        "Items": "### Items",
    }

    def encode(value: Any) -> str:
        if isinstance(value, list):
            return (
                "[\n"
                + ",\n".join(
                    json.dumps(record, ensure_ascii=False, separators=(",", ": "))
                    for record in value
                )
                + "\n]"
            )
        return json.dumps(value, ensure_ascii=False, separators=(",", ": "))

    return "\n".join(
        f"<!-- interax:{key}:begin -->\n{headings[key]}\n```json\n"
        f"{encode(value)}\n```\n<!-- interax:{key}:end -->\n"
        for key, value in blocks.items()
    )


def _sections(text: str) -> dict[str, Any]:
    blocks: dict[str, Any] = {}
    pattern = r"^#{2,3} ([^\n]+)\n```json\n(.*?)\n```"
    for match in re.finditer(pattern, text, re.MULTILINE | re.DOTALL):
        heading, payload = match.groups()
        if heading in blocks:
            raise ValueError(f"Duplicate STATUS section: {heading}")
        blocks[heading] = json.loads(payload)
    return blocks


def _legacy_document(blocks: dict[str, Any]) -> StatusDocument:
    if not {"session", "planItem", "projectTree"} <= blocks.keys():
        raise ValueError("Legacy STATUS requires session, planItem and projectTree")
    metadata = dict(blocks["session"])
    metadata.pop("schema_version", None)
    if {"mode", "pages", "Items"} <= blocks.keys():
        metadata["renderboard"] = {
            "mode": blocks["mode"],
            "pages": blocks["pages"],
            "items": blocks["Items"],
        }
    return StatusDocument.model_validate(
        {**metadata, "plan_items": blocks["planItem"], "project_tree": blocks["projectTree"]}
    )


class StatusStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.path = root / "STATUS.md"
        self.state_path = root / ".interax" / "state.json"

    def read(self) -> StatusDocument:
        if (
            self.path.is_symlink()
            or self.state_path.is_symlink()
            or self.state_path.parent.is_symlink()
        ):
            raise ValueError("Session state paths require regular filesystem entries")
        has_private_state = self.state_path.exists()
        path = self.state_path if has_private_state else self.path
        text = read_text(path)
        if has_private_state:
            return StatusDocument.model_validate_json(text)
        return _legacy_document(_sections(text))

    def _persist(self, document: StatusDocument) -> None:
        atomic_write(self.state_path, document.model_dump_json(), mode=0o600)

    def _publish(self, document: StatusDocument) -> None:
        atomic_write(self.path, render_status(document, root=self.root))

    def recover_projection(self) -> None:
        with file_lock(self.root / ".interax" / "status.lock"):
            document = self.read()
            self._persist(document)
            atomic_write(self.path, render_status(document, root=self.root))

    def initialize(self, document: StatusDocument) -> None:
        with file_lock(self.root / ".interax" / "status.lock"):
            if (
                self.path.exists()
                or self.path.is_symlink()
                or self.state_path.exists()
                or self.state_path.is_symlink()
            ):
                raise FileExistsError("Open the existing CodingSession instead of overwriting it")
            atomic_write(
                self.root / ".interax" / "README.md",
                "# Private session state\n\n"
                "- state.json: private plans, model progress, results and file index.\n"
                "- status.lock: serializes state commits and STATUS publication.\n"
                "- run.lock: owns the scheduler lease.\n"
                "- service.lock: owns the active Session service runtime.\n"
                "- tree.lock: serializes workspace file and README updates.\n",
            )
            self._persist(document)
            self._publish(document)

    def update(self, change: Callable[[StatusDocument], dict[str, Any]]) -> StatusDocument:
        with file_lock(self.root / ".interax" / "status.lock"):
            previous = self.read()
            payload = previous.model_dump(mode="python")
            changes = change(previous)
            payload.update(changes)
            publishable = _publishable(previous, changes)
            if publishable:
                payload.update(status_seq=previous.status_seq + 1, updated_at=utc_now())
                appended = _actions_from_change(previous, changes)
                payload["actions"] = (*previous.actions, *appended)
            current = StatusDocument.model_validate(payload)
            self._persist(current)
            if publishable:
                self._publish(current)
            return current


def _publishable(previous: StatusDocument, changes: dict[str, Any]) -> bool:
    """Publish only when a frontend-visible value actually changes."""
    if set(changes).issubset({"progress", "updated_at", "plan_items"}) and _only_private_progress(
        previous, changes
    ):
        return False
    for key, value in changes.items():
        if key in {"progress", "updated_at"}:
            continue
        if key == "plan_items":
            if not _only_private_progress(previous, changes):
                return True
            continue
        current = getattr(previous, key)
        candidate = _public_value(value)
        if _public_value(current) != candidate:
            return True
    return False


def _public_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return tuple(_public_value(item) for item in value)
    if isinstance(value, list):
        return tuple(_public_value(item) for item in value)
    if isinstance(value, dict):
        return {key: _public_value(item) for key, item in value.items()}
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _public_value(dump(mode="python"))
    return value


def _only_private_progress(previous: StatusDocument, changes: dict[str, Any]) -> bool:
    plans = changes.get("plan_items")
    if plans is not None:
        old = {item.id: item for item in previous.plan_items}
        for item in plans:
            before = old.get(item.id)
            if before is None:
                return False
            private = {"progress", "last_event", "updated_at"}
            if item.model_dump(exclude=private) != before.model_dump(exclude=private):
                return False
    if "progress" in changes:
        return changes["progress"] == previous.progress or plans is not None
    return plans is not None


def _action_from_change(previous: StatusDocument, changes: dict[str, Any]) -> Any:
    return _actions_from_change(previous, changes)[0]


def _actions_from_change(previous: StatusDocument, changes: dict[str, Any]) -> tuple[Any, ...]:
    """Expand one persisted transaction into all frontend-visible operations it changed."""
    from .plans import ActionRecord

    base = len(previous.actions)
    next_seq = base + 1
    actions: list[ActionRecord] = []

    def append(
        kind: str,
        abstract: str,
        **details: Any,
    ) -> None:
        nonlocal next_seq
        actions.append(ActionRecord(seq=next_seq, kind=kind, abstract=abstract[:2000], **details))
        next_seq += 1

    if "plan_items" in changes:
        plans = {item.id: item for item in changes["plan_items"]}
        old = {item.id: item for item in previous.plan_items}
        for identity, plan in plans.items():
            before = old.get(identity)
            if before is None:
                append(
                    "plan.added",
                    plan.abstract,
                    request_id=plan.request_id,
                    plan_item_id=plan.id,
                )
            elif before.status != plan.status:
                append(
                    f"plan.{plan.status}",
                    plan.abstract,
                    request_id=plan.request_id,
                    plan_item_id=plan.id,
                )
    if "request_history" in changes:
        previous_requests = {record.request_id: record for record in previous.request_history}
        for record in changes["request_history"]:
            if record.request_id not in previous_requests:
                append(
                    "request.received",
                    record.abstract,
                    request_id=record.request_id,
                )
            elif previous_requests[record.request_id].state != record.state:
                append(
                    f"request.{record.state}",
                    record.abstract,
                    request_id=record.request_id,
                )
    if "items" in changes:
        old_items = {entry.id: entry for entry in previous.items}
        for item in changes["items"]:
            before = old_items.get(item.id)
            if before is not None and item.active_revision == before.active_revision:
                continue
            revision = next(
                (entry for entry in item.revisions if entry.revision == item.active_revision),
                None,
            )
            append(
                f"item.{revision.operation if revision else 'updated'}",
                revision.abstract if revision else item.abstract,
                request_id=revision.request_id if revision else None,
                plan_item_id=revision.plan_item_id if revision else None,
                item_id=item.id,
                item_revision=item.active_revision,
            )
    if "renderboard" in changes:
        append(
            "renderboard.updated",
            changes["renderboard"].last_operation or "Renderboard updated",
        )
    if "configuration" in changes:
        old_configuration = {entry.id: entry for entry in previous.configuration}
        for entry in changes["configuration"]:
            before = old_configuration.get(entry.id)
            if (
                before is not None
                and before.value == entry.value
                and before.abstract == entry.abstract
            ):
                continue
            append(
                "configuration.updated",
                entry.abstract,
                item_id=entry.item_id,
            )
    if "errors" in changes:
        error = changes["errors"][-1] if changes["errors"] else None
        labels = {
            "planning": "Planning failed",
            "generation_validation": "Generation validation failed; retrying",
            "execution": "Execution failed",
            "delegation": "Delegation failed",
        }
        abstract = (
            f"{labels.get(error.phase, f'Backend failure: {error.phase}')} ({error.error_code})"
            if error
            else "Error recorded"
        )
        append(
            "error",
            abstract,
            request_id=error.request_id if error else None,
            plan_item_id=error.plan_item_id if error else None,
            item_id=error.item_id if error else None,
            data=(
                {"phase": error.phase, "errorCode": error.error_code} if error is not None else {}
            ),
        )
    if not actions:
        append("session.updated", "Session state updated")
    return tuple(actions)


def delivery_snapshot(document: StatusDocument, root: Path | None = None) -> StatusSnapshot:
    """Keep generated revisions private until their producing operation succeeds.

    Directly supplied content needs no generation step. An update in progress does
    not hide content produced by a different, already completed operation.
    """
    snapshot = StatusSnapshot.from_document(
        document, renderboard_content=renderboard_content(document, root)
    )
    generating = {
        plan.id for plan in document.plan_items if plan.generate_content and plan.status != "done"
    }
    items = tuple(
        item.model_copy(update={"hidden": True})
        if any(
            revision.revision == item.active_revision and revision.plan_item_id in generating
            for revision in item.revisions
        )
        else item
        for item in snapshot.items
    )
    answers = {
        plan.request_id: plan.abstract
        for plan in document.plan_items
        if plan.kind == "answer" and plan.status == "done"
    }
    return snapshot.model_copy(
        update={
            "items": items,
            "requests": tuple(
                request.model_copy(update={"answer": answers.get(request.request_id)})
                for request in snapshot.requests
            ),
        }
    )
