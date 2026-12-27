"""Durable per-project sessions with explicit restart and retry semantics."""

from __future__ import annotations

import json
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .plans import (
    ConfigRecord,
    FileChange,
    ItemRecord,
    ItemRevision,
    StatusDocument,
    _PlanItem,
    utc_now,
)
from .project import sync_project_tree
from .status import StatusStore, file_lock


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


class CodingSession:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        if (self.root / ".interax").is_symlink():
            raise ValueError(
                "Session metadata directory path is a symlink; use a regular filesystem path"
            )
        self.store = StatusStore(self.root)

    @classmethod
    def create(
        cls,
        root: str | Path,
        *,
        session_id: str | None = None,
    ) -> CodingSession:
        return cls._create(root, session_id=session_id)

    @classmethod
    def _create(
        cls,
        root: str | Path,
        *,
        session_id: str | None = None,
        plan_items: Sequence[_PlanItem] = (),
    ) -> CodingSession:
        session = cls(Path(root))
        session.root.mkdir(parents=True, exist_ok=True)
        session._validate_new_items(plan_items)
        session.store.initialize(
            StatusDocument(session_id=session_id or uuid.uuid4().hex, plan_items=tuple(plan_items))
        )
        session.refresh_index()
        return session

    @classmethod
    def open(cls, root: str | Path) -> CodingSession:
        session = cls(Path(root))
        session.store.recover_projection()
        return session

    @contextmanager
    def run_lease(self) -> Generator[None]:
        with file_lock(self.root / ".interax" / "run.lock", blocking=False):
            yield

    def snapshot(self) -> StatusDocument:
        return self.store.read()

    @staticmethod
    def _validate_new_items(items: Sequence[_PlanItem]) -> None:
        if any(
            item.status != "pending"
            or item.attempts
            or item.changes
            or item.last_error
            or item.started_at
            or item.finished_at
            or item.result is not None
            or item.requires_retry
            or item.progress is not None
            or item.last_event is not None
            for item in items
        ):
            raise ValueError("Submit fresh pending items; execution metadata is scheduler-owned")

    def _add_plan(self, items: Sequence[_PlanItem]) -> StatusDocument:
        """Persist the planner's validated DAG batch."""
        return self._revise_plan(items, ())

    def _revise_plan(self, items: Sequence[_PlanItem], supersede: Sequence[str]) -> StatusDocument:
        self._validate_new_items(items)

        def change(document: StatusDocument) -> dict[str, Any]:
            # Independent planners share the workspace, so validate against each request's state.
            ended_requests = {
                request.request_id
                for request in document.request_history
                if request.state in {"completed", "failed", "cancelled", "superseded"}
            }
            if not ended_requests.isdisjoint(item.request_id for item in items):
                raise ValueError("Cannot admit plan items for a terminal request")
            by_id = {item.id: item for item in document.plan_items}
            selected = set(supersede)
            if any(
                identity not in by_id or by_id[identity].status != "pending"
                for identity in selected
            ):
                raise ValueError("Plan revision can supersede existing pending items")
            remaining = [
                item
                for item in document.plan_items
                if item.id not in selected and item.status != "superseded"
            ]
            if any(selected.intersection(item.depends_on) for item in [*remaining, *items]):
                raise ValueError("Plan revision must replace every dependent of superseded work")
            return {
                "plan_items": (
                    *(
                        item.model_copy(
                            update={
                                "status": "superseded",
                                "finished_at": utc_now(),
                                "last_event": "plan_superseded",
                            }
                        )
                        if item.id in selected
                        else item
                        for item in document.plan_items
                    ),
                    *items,
                )
            }

        return self.store.update(change)

    def update_item(
        self, item_id: str, *, expected: str | None = None, **changes: Any
    ) -> StatusDocument:
        def change(document: StatusDocument) -> dict[str, Any]:
            updated: list[_PlanItem] = []
            found = False
            for item in document.plan_items:
                if item.id != item_id:
                    updated.append(item)
                    continue
                found = True
                if expected is not None and item.status != expected:
                    raise ValueError(f"Item {item_id} is {item.status}, expected {expected}")
                updated.append(
                    _PlanItem.model_validate(
                        {**item.model_dump(), **changes, "updated_at": utc_now()}
                    )
                )
            if not found:
                raise KeyError(item_id)
            return {
                "plan_items": tuple(updated),
                **({"progress": changes["progress"] or ""} if "progress" in changes else {}),
            }

        return self.store.update(change)

    def start_item(self, item_id: str) -> StatusDocument:
        def change(document: StatusDocument) -> dict[str, Any]:
            by_id = {item.id: item for item in document.plan_items}
            item = by_id[item_id]
            if (
                item.status != "pending"
                or item.attempts >= item.max_attempts
                or item.requires_retry
            ):
                raise ValueError(f"Item {item_id} has state that disallows another attempt")
            if any(by_id[dependency].status != "done" for dependency in item.depends_on):
                raise ValueError("Run requires completed dependencies")
            replacement = _PlanItem.model_validate(
                {
                    **item.model_dump(),
                    "status": "processing",
                    "attempts": item.attempts + 1,
                    "started_at": utc_now(),
                    "finished_at": None,
                    "last_error": None,
                    "progress": None,
                    "last_event": "plan_started",
                    "updated_at": utc_now(),
                }
            )
            return {
                "plan_items": tuple(
                    replacement if previous.id == item_id else previous
                    for previous in document.plan_items
                )
            }

        return self.store.update(change)

    def record_changes(self, item_id: str, changes: Sequence[FileChange]) -> StatusDocument:
        def change(document: StatusDocument) -> dict[str, Any]:
            item = next(item for item in document.plan_items if item.id == item_id)
            replacement = _PlanItem.model_validate(
                {**item.model_dump(), "changes": (*item.changes, *changes), "updated_at": utc_now()}
            )
            return {
                "plan_items": tuple(
                    replacement if previous.id == item_id else previous
                    for previous in document.plan_items
                )
            }

        return self.store.update(change)

    def record_file_revision(
        self,
        *,
        path: str,
        content: str | None,
        deleted: bool,
        plan_item_id: str,
        abstract: str,
        operation: str,
    ) -> StatusDocument:
        """Append one immutable revision for a file-backed Item.

        ``content=None`` records deletion.  File Items use a ``file:`` identity so that
        Renderboard component IDs and workspace paths cannot collide.
        """
        return self.record_item_revision(
            item_id=f"file:{path}",
            kind="file",
            title=path,
            abstract=abstract,
            content=content,
            operation=operation,
            path=path,
            deleted=deleted,
            plan_item_id=plan_item_id,
            metadata={"path": path},
        )

    def record_item_revision(
        self,
        *,
        item_id: str,
        kind: str,
        title: str,
        abstract: str,
        content: str | None,
        operation: str,
        path: str | None = None,
        deleted: bool = False,
        plan_item_id: str = "host",
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> StatusDocument:
        """Append one immutable revision to one Item and preserve its local history."""

        def change(document: StatusDocument) -> dict[str, Any]:
            previous = next((item for item in document.items if item.id == item_id), None)
            revisions = previous.revisions if previous is not None else ()
            number = max((revision.revision for revision in revisions), default=-1) + 1
            revision = ItemRevision(
                revision=number,
                abstract=abstract,
                plan_item_id=plan_item_id,
                request_id=request_id or document.active_request_id,
                operation=operation,
                content=content,
                path=path,
                deleted=deleted,
                metadata=metadata or {},
            )
            created = ItemRecord(
                id=item_id,
                kind=kind,
                title=title,
                abstract=abstract,
                revisions=(*revisions, revision),
                active_revision=number,
                metadata=metadata or {},
            )
            return {
                "items": tuple(
                    created if item.id == item_id else item for item in document.items
                )
                if previous is not None
                else (*document.items, created)
            }

        return self.store.update(change)

    def restore_config_item(self, item_id: str, revision: int) -> StatusDocument:
        """Restore one config Item while preserving sibling configuration values."""

        def change(document: StatusDocument) -> dict[str, Any]:
            item = next((entry for entry in document.items if entry.id == item_id), None)
            if item is None or item.kind != "config":
                raise KeyError(f"Configuration Item does not exist: {item_id}")
            source = next(
                (entry for entry in item.revisions if entry.revision == revision), None
            )
            if source is None:
                raise KeyError(f"Item revision does not exist: {revision}")
            if source.deleted or source.content is None:
                raise ValueError("Configuration restore requires a value revision")
            configuration_id = source.metadata.get("configuration_id") or item.metadata.get(
                "configuration_id"
            )
            if not isinstance(configuration_id, str):
                raise ValueError("Configuration Item requires configuration_id metadata")
            try:
                value = json.loads(source.content)
            except json.JSONDecodeError as error:
                raise ValueError("Configuration revision must contain a JSON object") from error
            if not isinstance(value, dict):
                raise ValueError("Configuration revision must contain a JSON object")
            replacement = next(
                (entry for entry in document.configuration if entry.id == configuration_id),
                None,
            )
            if replacement is None:
                raise KeyError(f"Configuration record does not exist: {configuration_id}")
            number = max(entry.revision for entry in item.revisions) + 1
            created = ItemRecord(
                id=item.id,
                kind=item.kind,
                title=item.title,
                abstract=source.abstract,
                revisions=(
                    *item.revisions,
                    ItemRevision(
                        revision=number,
                        abstract=source.abstract,
                        plan_item_id="restore",
                        operation="restore",
                        content=source.content,
                        metadata=source.metadata,
                    ),
                ),
                active_revision=number,
                metadata=item.metadata,
            )
            return {
                "items": tuple(
                    created if entry.id == item.id else entry for entry in document.items
                ),
                "configuration": tuple(
                    replacement.model_copy(
                        update={
                            "abstract": source.abstract,
                            "value": value,
                            "updated_at": utc_now(),
                        }
                    )
                    if entry.id == configuration_id
                    else entry
                    for entry in document.configuration
                ),
            }

        return self.store.update(change)

    def set_configuration(self, entries: Sequence[ConfigRecord]) -> StatusDocument:
        """Append configuration revisions and preserve entries not in this update."""

        def change(document: StatusDocument) -> dict[str, Any]:
            items = {item.id: item for item in document.items}
            configuration = {entry.id: entry for entry in document.configuration}
            for entry in entries:
                existing = configuration.get(entry.id)
                if (
                    existing is not None
                    and existing.title == (entry.title or entry.id)
                    and existing.abstract == entry.abstract
                    and existing.value == entry.value
                ):
                    continue
                previous = items.get(entry.item_id)
                revisions = previous.revisions if previous is not None else ()
                number = max((revision.revision for revision in revisions), default=-1) + 1
                encoded = json_dumps(entry.value)
                items[entry.item_id] = ItemRecord(
                    id=entry.item_id,
                    kind="config",
                    title=entry.title or entry.id,
                    abstract=entry.abstract,
                    revisions=(
                        *revisions,
                        ItemRevision(
                            revision=number,
                            abstract=entry.abstract,
                            operation="configure",
                            content=encoded,
                            metadata={"configuration_id": entry.id},
                        ),
                    ),
                    active_revision=number,
                    metadata={"configuration_id": entry.id},
                )
                configuration[entry.id] = entry
            return {
                "configuration": tuple(configuration.values()),
                "items": tuple(items.values()),
            }

        return self.store.update(change)

    def refresh_index(self, *, item_id: str | None = None) -> StatusDocument:
        with file_lock(self.root / ".interax" / "tree.lock"):
            tree, changes = sync_project_tree(self.root)

            def change(document: StatusDocument) -> dict[str, Any]:
                items = document.plan_items
                if item_id is not None and changes:
                    items = tuple(
                        _PlanItem.model_validate(
                            {
                                **item.model_dump(),
                                "changes": (*item.changes, *changes),
                                "updated_at": utc_now(),
                            }
                        )
                        if item.id == item_id
                        else item
                        for item in items
                    )
                return {"project_tree": tree, "plan_items": items}

            return self.store.update(change)

    def request_stop(self) -> StatusDocument:
        """Stop accepting new work; already-running atomic items finish first."""
        return self.store.update(lambda _: {"stop_requested": True})

    def recover_interrupted(self, *, cancel_pending: bool = False) -> StatusDocument:
        """Require explicit retry for interrupted items and, on cancellation, queued items."""
        reason = "Work cancelled" if cancel_pending else "Interrupted execution"

        def change(document: StatusDocument) -> dict[str, Any]:
            items = tuple(
                _PlanItem.model_validate(
                    {
                        **item.model_dump(),
                        "status": "pending",
                        "last_error": item.last_error
                        or f"{reason}; inspect changes before explicit retry",
                        "requires_retry": True,
                        "finished_at": utc_now(),
                        "updated_at": utc_now(),
                    }
                )
                if item.status == "processing"
                or (cancel_pending and item.status == "pending" and not item.requires_retry)
                else item
                for item in document.plan_items
            )
            return {
                "plan_items": items,
                "run_state": "idle",
                "process_state": "idle",
                "run_error": None,
                "stop_requested": False,
                "active_request_id": None,
                "request_history": tuple(
                    record.model_copy(update={"state": "cancelled", "finished_at": utc_now()})
                    if record.state in {"received", "planning", "processing"}
                    else record
                    for record in document.request_history
                ),
                "delegation_history": tuple(
                    record.model_copy(update={"state": "cancelled", "finished_at": utc_now()})
                    if record.state in {"received", "running"}
                    else record
                    for record in document.delegation_history
                ),
            }

        with self.run_lease():
            return self.store.update(change)

    def retry(self, item_id: str) -> StatusDocument:
        with self.run_lease():
            document = self.snapshot()
            item = next(item for item in document.plan_items if item.id == item_id)
            if item.status != "pending" or item.last_error is None:
                raise ValueError("Only an inspected failed/interrupted pending item can be retried")
            return self.update_item(
                item_id,
                expected="pending",
                last_error=None,
                requires_retry=False,
                max_attempts=max(item.max_attempts, item.attempts + 1),
            )
