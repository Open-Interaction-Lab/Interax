"""Frontend STATUS contracts.

The STATUS document is the complete public data plane for an Interax Session.  A browser
never needs workspace files to reconstruct requests, plans, configuration, Item history or
the current Renderboard.  Item revisions are local to one Item and form the only rollback
coordinate.
"""

from __future__ import annotations

from typing import Any, Literal

from .plans import (
    ActionRecord,
    CanvasSpec,
    ChildAgentStatus,
    ComponentBounds,
    Contract,
    ItemRecord,
    StatusDocument,
)


class PlanStatus(Contract):
    id: str
    title: str
    abstract: str
    status: Literal["pending", "processing", "done", "superseded"]
    kind: str = ""
    depends_on: tuple[str, ...] = ()
    request_id: str | None = None
    pageid: int | None = None
    item_ids: tuple[str, ...] = ()
    files: tuple[str, ...] = ()
    resources: tuple[str, ...] = ()
    worker_tools: tuple[str, ...] = ()
    acceptance: tuple[str, ...] = ()
    error: str | None = None
    requires_retry: bool = False
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None

    @property
    def needs_attention(self) -> bool:
        return bool(self.error or self.requires_retry)


class RequestStatus(Contract):
    request_id: str
    input: str
    abstract: str
    answer: str | None = None
    state: str
    created_at: str
    finished_at: str | None = None
    error: str | None = None


class RevisionStatus(Contract):
    item_id: str
    pageid: int | None = None
    revision: int
    abstract: str
    created_at: str = ""
    operation: str = "write"
    content: str | None = None
    path: str | None = None
    html_path: str | None = None
    deleted: bool = False
    plan_item_id: str | None = None
    request_id: str | None = None
    metadata: dict[str, Any] = {}


class ItemStatus(Contract):
    id: str
    kind: str
    contract_kind: str | None = None
    title: str
    abstract: str
    active_revision: int
    deleted: bool = False
    revisions: tuple[RevisionStatus, ...] = ()
    metadata: dict[str, Any] = {}
    pageid: int | None = None
    hidden: bool = False
    z_index: int = 0
    bounds: ComponentBounds | None = None


class PageStatus(Contract):
    pageid: int
    title: str
    abstract: str
    status: Literal["active", "deleted"]
    index: int
    html_path: str
    item_ids: tuple[str, ...] = ()
    html: str | None = None
    role: Literal["shell", "content"] = "content"
    state_version: int = 0
    selected_items: tuple[tuple[str, int], ...] = ()
    canvas: CanvasSpec | None = None


class BoardStatus(Contract):
    enabled: bool = True
    mode: Literal["single", "multi"]
    current_pageid: int = 0
    pages: tuple[PageStatus, ...] = ()
    item_ids: tuple[str, ...] = ()


class ConfigurationStatus(Contract):
    id: str
    title: str
    abstract: str
    item_id: str
    active_revision: int
    value: dict[str, Any] = {}
    updated_at: str = ""


class SessionStatus(Contract):
    schema_version: Literal[3] = 3
    session_id: str
    agent_type: str = "streaming"
    application: str | None = None
    title: str = ""
    abstract: str = ""
    status_seq: int = 0
    created_at: str = ""
    updated_at: str = ""
    process_state: str = "idle"
    run_state: str = "idle"
    run_error: str | None = None
    active_request_id: str | None = None
    renderboard_enabled: bool = False
    child_agents: tuple[ChildAgentStatus, ...] = ()


class StatusSnapshot(Contract):
    schema_version: Literal[3] = 3
    session: SessionStatus
    requests: tuple[RequestStatus, ...] = ()
    plan_items: tuple[PlanStatus, ...] = ()
    configuration: tuple[ConfigurationStatus, ...] = ()
    items: tuple[ItemStatus, ...] = ()
    actions: tuple[ActionRecord, ...] = ()
    renderboard: BoardStatus

    @property
    def session_id(self) -> str:
        return self.session.session_id

    @property
    def agent_type(self) -> str:
        return self.session.agent_type

    @property
    def child_agents(self) -> tuple[ChildAgentStatus, ...]:
        return self.session.child_agents

    @property
    def status_seq(self) -> int:
        return self.session.status_seq

    @property
    def revision(self) -> int:
        """Legacy name for the STATUS sequence, not an Item revision."""
        return self.session.status_seq

    @property
    def process_state(self) -> str:
        return self.session.process_state

    @property
    def run_state(self) -> str:
        return self.session.run_state

    @property
    def active_request_id(self) -> str | None:
        return self.session.active_request_id

    @classmethod
    def from_document(
        cls,
        document: StatusDocument,
        *,
        renderboard_content: dict[str, str] | None = None,
    ) -> StatusSnapshot:
        task = document.task
        content = renderboard_content or {}
        item_statuses = _item_statuses(document, content)
        return cls(
            session=SessionStatus(
                session_id=document.session_id,
                agent_type=document.agent_type,
                application=document.application_name,
                title=task.name
                if task and task.name
                else (document.skill.name if document.skill else document.session_id),
                abstract=task.abstract
                if task
                else (document.skill.description if document.skill else ""),
                status_seq=document.status_seq,
                created_at=document.created_at,
                updated_at=document.updated_at,
                process_state=document.process_state,
                run_state=document.run_state,
                run_error=document.run_error,
                active_request_id=document.active_request_id,
                renderboard_enabled=bool(document.renderboard.items),
                child_agents=document.child_agents,
            ),
            requests=tuple(
                RequestStatus(
                    request_id=record.request_id,
                    input=record.input,
                    abstract=record.abstract,
                    answer=record.answer,
                    state=record.state,
                    created_at=record.created_at,
                    finished_at=record.finished_at,
                    error=record.error,
                )
                for record in document.request_history
            ),
            plan_items=tuple(
                PlanStatus(
                    id=plan.id,
                    title=plan.title,
                    abstract=plan.abstract,
                    status=plan.status,
                    kind=plan.kind,
                    depends_on=plan.depends_on,
                    request_id=plan.request_id,
                    pageid=plan.pageid,
                    item_ids=tuple(
                        item.id
                        for item in item_statuses
                        if any(revision.plan_item_id == plan.id for revision in item.revisions)
                    ),
                    files=tuple(reference.path for reference in plan.files),
                    resources=plan.resources,
                    worker_tools=plan.worker_tools,
                    acceptance=plan.acceptance,
                    error=plan.last_error,
                    requires_retry=plan.requires_retry,
                    created_at=plan.created_at,
                    started_at=plan.started_at,
                    finished_at=plan.finished_at,
                )
                for plan in document.plan_items
            ),
            configuration=tuple(
                ConfigurationStatus(
                    id=entry.id,
                    title=entry.title,
                    abstract=entry.abstract,
                    item_id=entry.item_id,
                    active_revision=next(
                        (
                            item.active_revision
                            for item in document.items
                            if item.id == entry.item_id
                        ),
                        0,
                    ),
                    value=entry.value,
                    updated_at=entry.updated_at,
                )
                for entry in document.configuration
            ),
            items=tuple(item_statuses),
            actions=document.actions,
            renderboard=BoardStatus(
                enabled=document.renderboard.enabled,
                mode=document.renderboard.mode,
                current_pageid=document.renderboard.current_pageid,
                pages=tuple(
                    PageStatus(
                        pageid=page.pageid,
                        title=page.title,
                        abstract=page.abstract,
                        status=page.status,
                        index=page.index,
                        html_path=page.html_path,
                        item_ids=tuple(
                            item.id
                            for item in item_statuses
                            if item.kind == "renderboard/item" and item.pageid == page.pageid
                        ),
                        html=content.get(page.html_path),
                        role=page.role,
                        state_version=page.state_version,
                        selected_items=page.selected_items,
                        canvas=page.canvas,
                    )
                    for page in document.renderboard.pages
                ),
                item_ids=tuple(
                    item.id for item in item_statuses if item.kind.startswith("renderboard/")
                ),
            ),
        )


def _item_statuses(
    document: StatusDocument, renderboard_content: dict[str, str]
) -> list[ItemStatus]:
    projected: list[ItemStatus] = []
    for item in document.items:
        projected.append(_generic_item(item))
    for board_item in document.renderboard.items:
        identity = f"renderboard:{board_item.pageid}:{board_item.item_id}"
        revisions = tuple(
            RevisionStatus(
                item_id=board_item.item_id,
                pageid=board_item.pageid,
                revision=revision.revision,
                abstract=revision.abstract,
                created_at=revision.created_at,
                operation="delete" if revision.deleted else "write",
                content=(
                    revision.content
                    if revision.content is not None
                    else renderboard_content.get(revision.html_path)
                ),
                path=revision.html_path,
                html_path=revision.html_path,
                deleted=revision.deleted,
                plan_item_id=revision.plan_item_id,
            )
            for revision in board_item.revisions
        )
        projected.append(
            ItemStatus(
                id=identity,
                kind="renderboard/item",
                contract_kind=_active_plan_kind(document, board_item),
                title=board_item.title or board_item.item_id,
                abstract=board_item.abstract,
                active_revision=board_item.active_revision,
                deleted=board_item.deleted,
                revisions=revisions,
                metadata={"pageid": board_item.pageid, "item_id": board_item.item_id},
                pageid=board_item.pageid,
                hidden=board_item.hidden,
                z_index=board_item.z_index,
                bounds=board_item.bounds,
            )
        )
    return projected


def _active_plan_kind(document: StatusDocument, item: Any) -> str | None:
    active = next(
        (revision for revision in item.revisions if revision.revision == item.active_revision),
        None,
    )
    if active is None or active.plan_item_id is None:
        return None
    return next(
        (plan.kind for plan in document.plan_items if plan.id == active.plan_item_id),
        None,
    )


def _generic_item(item: ItemRecord) -> ItemStatus:
    return ItemStatus(
        id=item.id,
        kind=item.kind,
        title=item.title or item.id,
        abstract=item.abstract,
        active_revision=item.active_revision,
        deleted=bool(item.revisions and item.revisions[-1].deleted),
        revisions=tuple(
            RevisionStatus(
                item_id=item.id,
                pageid=(
                    item.metadata.get("pageid")
                    if isinstance(item.metadata.get("pageid"), int)
                    else None
                ),
                revision=revision.revision,
                abstract=revision.abstract,
                created_at=revision.created_at,
                operation=revision.operation,
                content=revision.content,
                path=revision.path,
                html_path=revision.path,
                deleted=revision.deleted,
                plan_item_id=revision.plan_item_id,
                request_id=revision.request_id,
                metadata=revision.metadata,
            )
            for revision in item.revisions
        ),
        metadata=item.metadata,
        pageid=item.metadata.get("pageid")
        if isinstance(item.metadata.get("pageid"), int)
        else None,
        hidden=bool(item.metadata.get("hidden", False)),
        z_index=int(item.metadata.get("z_index", 0)),
    )
