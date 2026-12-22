"""Validated, serializable contracts for atomic Coding Agent work."""

from __future__ import annotations

import json
from collections import deque
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def project_path(value: str) -> str:
    path = PurePosixPath(value)
    if (
        not value
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or ":" in value
        or str(path) != value
        or value == "."
        or any(ord(character) < 32 for character in value)
    ):
        raise ValueError("Use a normalized, project-relative POSIX file path")
    return value


def status_abstract(value: str) -> str:
    normalized = " ".join(value.split())
    if not normalized:
        raise ValueError("STATUS abstracts require non-empty single-line text")
    return normalized


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TaskMetadata(Contract):
    task_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")
    name: str = ""
    abstract: str
    created_at: str = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)

    _abstract = field_validator("abstract")(status_abstract)


class SkillPageTemplate(Contract):
    name: str
    material_source: str
    path: str

    _material_source = field_validator("material_source")(project_path)
    _path = field_validator("path")(project_path)


class SkillMetadata(Contract):
    name: str = ""
    description: str = ""
    version: str = "1"
    page_mode: Literal["single", "multi"] = "single"
    item_unit: Literal["page", "component"] = "component"
    public_tools: tuple[str, ...] = ()
    private_tools: tuple[str, ...] = ()
    material_sources: tuple[str, ...] = ()
    page_templates: tuple[SkillPageTemplate, ...] = ()
    item_contract: dict[str, Any] = Field(default_factory=dict)


class ItemRevision(Contract):
    """One immutable version of a frontend-visible Item.

    Revision numbers are local to the owning Item.  They never identify a Session or Page
    snapshot.  ``content`` is the authoritative value published through STATUS.md; ``path``
    is an optional workspace cache used by host-side tooling.
    """

    revision: int = Field(ge=0)
    abstract: str = Field(min_length=1, max_length=2000)
    created_at: str = Field(default_factory=utc_now)
    plan_item_id: str | None = None
    request_id: str | None = None
    operation: str = "write"
    content: str | None = None
    path: str | None = None
    deleted: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    _abstract = field_validator("abstract")(status_abstract)

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str | None) -> str | None:
        return project_path(value) if value is not None else None

    @model_validator(mode="after")
    def has_value(self) -> ItemRevision:
        if self.content is None and self.path is None and not self.deleted:
            raise ValueError("An Item revision requires content, a path, or a deletion marker")
        return self


class ItemRecord(Contract):
    """A durable Item with its complete local revision history."""

    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9:._/-]{0,127}$")
    kind: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,95}$")
    title: str = ""
    abstract: str = Field(min_length=1, max_length=2000)
    revisions: tuple[ItemRevision, ...] = ()
    active_revision: int = Field(default=0, ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    _abstract = field_validator("abstract")(status_abstract)

    @model_validator(mode="after")
    def valid_revisions(self) -> ItemRecord:
        if not self.revisions:
            return self
        identities = [revision.revision for revision in self.revisions]
        if len(identities) != len(set(identities)):
            raise ValueError("Item revisions require unique local revision numbers")
        if self.active_revision not in identities:
            raise ValueError("Item active_revision must reference one of its revisions")
        return self


class ConfigRecord(Contract):
    """A frontend-visible configuration value backed by a ``config`` Item revision."""

    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$")
    title: str = ""
    abstract: str = Field(min_length=1, max_length=2000)
    value: dict[str, Any] = Field(default_factory=dict)
    item_id: str = Field(default="config:agent", pattern=r"^[A-Za-z0-9][A-Za-z0-9:._/-]{0,127}$")
    updated_at: str = Field(default_factory=utc_now)

    _abstract = field_validator("abstract")(status_abstract)


class RequestRecord(Contract):
    request_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")
    input: str
    conversation_language: str | None = None
    state: Literal[
        "received", "planning", "processing", "completed", "failed", "cancelled", "superseded"
    ] = "received"
    abstract: str = Field(default="Request received", min_length=1, max_length=2000)
    answer: str | None = Field(default=None, max_length=2000)
    created_at: str = Field(default_factory=utc_now)
    finished_at: str | None = None
    error: str | None = None

    _abstract = field_validator("abstract")(status_abstract)

    @field_validator("answer")
    @classmethod
    def normalize_answer(cls, value: str | None) -> str | None:
        return status_abstract(value) if value is not None else None


class DelegationRecord(Contract):
    request_id: str
    kind: Literal["instant", "simple", "complex"] = "simple"
    state: Literal["received", "running", "completed", "failed", "cancelled", "superseded"] = (
        "received"
    )
    input: str = ""
    created_at: str = Field(default_factory=utc_now)
    finished_at: str | None = None


class StatusError(Contract):
    phase: str
    error_code: str
    message: str
    request_id: str | None = None
    plan_item_id: str | None = None
    pageid: int | None = None
    item_id: str | None = None
    created_at: str = Field(default_factory=utc_now)


class ActionRecord(Contract):
    """One ordered, frontend-readable account of a backend mutation."""

    seq: int = Field(ge=1)
    kind: str = Field(min_length=1, max_length=80)
    abstract: str = Field(min_length=1, max_length=2000)
    created_at: str = Field(default_factory=utc_now)
    request_id: str | None = None
    plan_item_id: str | None = None
    item_id: str | None = None
    item_revision: int | None = Field(default=None, ge=0)
    data: dict[str, Any] = Field(default_factory=dict)

    _abstract = field_validator("abstract")(status_abstract)


class FileRef(Contract):
    """Declared access with one-based context line numbers; file locks cover whole files."""

    path: str
    access: Literal["read", "write", "delete"] = "read"
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    symbol: str | None = None
    abstract: str = ""
    purpose: str = ""
    current_path: str | None = None

    _path = field_validator("path")(project_path)

    @field_validator("current_path")
    @classmethod
    def validate_current_path(cls, value: str | None) -> str | None:
        return project_path(value) if value is not None else None

    @model_validator(mode="after")
    def valid_range(self) -> FileRef:
        if self.end_line is not None and (
            self.start_line is None or self.end_line < self.start_line
        ):
            raise ValueError("end_line requires start_line and must be greater than or equal to it")
        return self


class FileChange(Contract):
    """Observed change, with both old and new line coordinates."""

    path: str
    operation: Literal["write", "delete", "index"]
    start_line: int | None = Field(default=None, ge=1)
    end_line: int | None = Field(default=None, ge=1)
    before_start_line: int | None = Field(default=None, ge=1)
    before_end_line: int | None = Field(default=None, ge=1)
    abstract: str = ""
    summary: str = ""

    _path = field_validator("path")(project_path)


class RenderboardRevision(Contract):
    deleted: bool = False
    revision: int = Field(ge=0)
    html_path: str
    created_at: str = Field(default_factory=utc_now)
    plan_item_id: str | None = None
    abstract: str = Field(min_length=1, max_length=2000)
    material_source: str | None = None
    content: str | None = None

    _path = field_validator("html_path")(project_path)
    _material_source = field_validator("material_source")(
        lambda value: project_path(value) if value is not None else None
    )
    _abstract = field_validator("abstract")(status_abstract)


class CanvasSpec(Contract):
    allow_overlap: bool = False
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    padding: int = Field(default=0, ge=0)
    gap: int = Field(default=0, ge=0)
    max_items: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def usable_area(self) -> CanvasSpec:
        if self.padding * 2 >= min(self.width, self.height):
            raise ValueError("Canvas padding requires positive usable width and height")
        return self


class RenderboardPage(Contract):
    pageid: int = Field(ge=0)
    html_path: str
    page_key: str = "default"
    language: Literal["zh", "en"] | None = None
    title: str = ""
    abstract: str = Field(min_length=1, max_length=2000)
    status: Literal["active", "deleted"] = "active"
    index: int = Field(default=0, ge=0)
    # The page this one was asked for on: it stands right after it, not at the end.
    after_pageid: int | None = Field(default=None, ge=0)
    role: Literal["shell", "content"] = "content"
    state_version: int = Field(
        default=0,
        ge=0,
        validation_alias=AliasChoices("state_version", "revision"),
    )
    selected_items: tuple[tuple[str, int], ...] = ()
    canvas: CanvasSpec | None = None
    material_source: str | None = None

    _path = field_validator("html_path")(project_path)
    _material_source = field_validator("material_source")(
        lambda value: project_path(value) if value is not None else None
    )
    _abstract = field_validator("abstract")(status_abstract)


class ComponentBounds(Contract):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    def overlaps(self, other: ComponentBounds) -> bool:
        return (
            self.x < other.x + other.width
            and other.x < self.x + self.width
            and self.y < other.y + other.height
            and other.y < self.y + self.height
        )


class RenderboardItem(Contract):
    pageid: int = Field(ge=0)
    item_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    title: str = ""
    abstract: str = Field(min_length=1, max_length=2000)
    html_path: str
    delivery_path: str | None = None
    revisions: tuple[RenderboardRevision, ...] = ()
    active_revision: int = Field(ge=0)
    deleted: bool = False
    hidden: bool = False
    z_index: int = 0
    unit: Literal["page", "component"] = "component"
    bounds: ComponentBounds | None = None
    material_source: str | None = None

    _path = field_validator("html_path")(project_path)
    _abstract = field_validator("abstract")(status_abstract)

    @field_validator("delivery_path")
    @classmethod
    def validate_delivery_path(cls, value: str | None) -> str | None:
        return project_path(value) if value is not None else None

    @field_validator("material_source")
    @classmethod
    def validate_material_source(cls, value: str | None) -> str | None:
        return project_path(value) if value is not None else None

    @model_validator(mode="after")
    def active_revision_exists(self) -> RenderboardItem:
        if not self.revisions:
            raise ValueError("Renderboard items require at least one revision")
        revision_ids = {revision.revision for revision in self.revisions}
        if self.active_revision not in revision_ids:
            raise ValueError("Renderboard active_revision must reference a stored revision")
        return self


class RenderboardState(Contract):
    enabled: bool = True
    mode: Literal["single", "multi"] = "single"
    pages: tuple[RenderboardPage, ...] = (
        RenderboardPage(
            pageid=0,
            html_path="renderboard/pages/page-0.html",
            abstract="Root Renderboard page for generated visual content",
            role="shell",
        ),
    )
    items: tuple[RenderboardItem, ...] = ()
    current_pageid: int = Field(default=0, ge=0)
    current_item_id: str | None = None
    current_revision: int = Field(default=0, ge=0)
    last_operation: str | None = None

    @model_validator(mode="after")
    def valid_pages_and_items(self) -> RenderboardState:
        if not self.enabled:
            if self.pages or self.items:
                raise ValueError("Disabled Renderboard has empty pages and items")
            return self
        page_ids = [page.pageid for page in self.pages]
        if len(page_ids) != len(set(page_ids)) or 0 not in page_ids:
            raise ValueError("Renderboard pages require unique IDs and page 0")
        if self.mode == "single" and any(page.pageid != 0 for page in self.pages):
            raise ValueError("Single-page Renderboard mode supports page 0")
        item_keys = [(item.pageid, item.item_id) for item in self.items]
        if len(item_keys) != len(set(item_keys)):
            raise ValueError("Renderboard item IDs must be unique within each page")
        known_pages = set(page_ids)
        if any(item.pageid not in known_pages for item in self.items):
            raise ValueError("Renderboard items require an existing page")
        if self.current_pageid not in known_pages:
            raise ValueError("Renderboard current_pageid requires an existing page")
        if self.current_item_id is not None and not any(
            item.pageid == self.current_pageid and item.item_id == self.current_item_id
            for item in self.items
        ):
            raise ValueError("Renderboard current_item_id requires an existing item")
        return self


class RenderboardOperation(Contract):
    action: Literal[
        "create_item",
        "update_item",
        "delete_item",
        "hide_item",
        "show_item",
        "create_page",
        "delete_page",
        "select_page_template",
    ]
    pageid: int | None = Field(default=None, ge=0)
    item_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    template_name: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    content: str | None = None
    title: str | None = None
    abstract: str | None = None
    unit: Literal["page", "component"] = "component"
    plan_item_id: str | None = None
    expected_revision: int | None = Field(default=None, ge=0)
    bounds: ComponentBounds | None = None
    page_title: str | None = None
    page_language: Literal["zh", "en"] | None = None
    # With create_item for a new Page: the Page it is placed after instead of at the end.
    after_pageid: int | None = Field(default=None, ge=0)
    hidden: bool | None = None
    z_index: int | None = None
    replaces: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def supply_display_abstract(cls, value: Any) -> Any:
        if not isinstance(value, dict) or value.get("abstract") is not None:
            return value
        action = value.get("action")
        if action == "create_page":
            identity = value.get("pageid")
            title = value.get("title") or (
                f"Page {identity}" if identity is not None else "New page"
            )
            return {**value, "abstract": title}
        if action == "create_item":
            return {**value, "abstract": value.get("title") or value.get("item_id") or "New Item"}
        return value

    @field_validator("abstract")
    @classmethod
    def normalize_display_abstract(cls, value: str | None) -> str | None:
        return status_abstract(value) if value is not None else None

    @model_validator(mode="after")
    def validate_action_payload(self) -> RenderboardOperation:
        item_actions = {"create_item", "update_item", "delete_item", "hide_item", "show_item"}
        page_actions = {"create_page", "delete_page"}
        if self.action in item_actions:
            if self.pageid is None or self.item_id is None:
                raise ValueError("Item Renderboard operations require pageid and item_id")
            if self.action in {"create_item", "update_item"} and self.content is None:
                raise ValueError("Item creation and updates require content")
            if (
                self.action in {"delete_item", "hide_item", "show_item"}
                and self.content is not None
            ):
                raise ValueError("Item visibility and deletion accept item identity only")
        if self.replaces and self.action not in {"create_item", "update_item"}:
            raise ValueError("Replacement belongs to Item creation or update")
        if self.item_id in self.replaces or len(set(self.replaces)) != len(self.replaces):
            raise ValueError("Replacement targets require unique sibling IDs")
        if self.action in page_actions:
            if self.item_id is not None or self.content is not None:
                raise ValueError("Page Renderboard operations accept page identity only")
            if self.action == "delete_page" and self.pageid is None:
                raise ValueError("Page deletion requires pageid")
        if self.action == "select_page_template":
            if self.pageid is None or self.template_name is None:
                raise ValueError("Page template selection requires pageid and template_name")
            if self.item_id is not None or self.content is not None:
                raise ValueError(
                    "Page template selection accepts page and template identities only"
                )
        elif self.template_name is not None:
            raise ValueError("template_name is reserved for page template selection")
        return self


class _PlanItem(Contract):
    """One bounded operation representing a focused unit of work."""

    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    title: str = Field(min_length=1, max_length=200)
    instruction: str = Field(min_length=1)
    abstract: str = Field(min_length=1, max_length=2000)
    target: str | None = None
    content_item_id: str | None = None
    pageid: int | None = Field(default=None, ge=0)
    page_key: str | None = None
    renderboard_item_id: str | None = None
    renderboard_revision: int | None = Field(default=None, ge=0)
    request_id: str | None = None
    operation: str | None = None
    revision: int = Field(default=0, ge=0)
    source_revision: int | None = Field(default=None, ge=0)
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)
    kind: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,95}$")
    acceptance: tuple[str, ...] = Field(min_length=1)
    depends_on: tuple[str, ...] = ()
    files: tuple[FileRef, ...] = ()
    resources: tuple[str, ...] = ()
    priority: int = 0
    max_attempts: int = Field(default=1, ge=1, le=100)
    timeout_seconds: float = Field(default=300, gt=0, allow_inf_nan=False)
    status: Literal["pending", "processing", "done", "superseded"] = "pending"
    attempts: int = Field(default=0, ge=0)
    last_error: str | None = None
    requires_retry: bool = False
    started_at: str | None = None
    finished_at: str | None = None
    result: str | None = None
    progress: str | None = None
    last_event: str | None = None
    changes: tuple[FileChange, ...] = ()
    renderboard_operation: RenderboardOperation | None = None
    generate_content: bool = False
    generation_tools: tuple[str, ...] = ()
    worker_tools: tuple[str, ...] = ()

    _abstract = field_validator("abstract")(status_abstract)

    @model_validator(mode="before")
    @classmethod
    def normalize_renderboard_input(cls, value: Any) -> Any:
        if isinstance(value, dict) and "renderboard" in value:
            if "renderboard_operation" in value:
                raise ValueError("Declare one Renderboard operation field")
            value = {**value, "renderboard_operation": value["renderboard"]}
            value.pop("renderboard", None)
        operation = value.get("renderboard_operation") if isinstance(value, dict) else None
        if isinstance(operation, dict):
            value = {
                **value,
                "target": value.get("target") or operation.get("item_id"),
                "pageid": value.get("pageid", operation.get("pageid")),
                "operation": value.get("operation") or operation.get("action"),
            }
        if (
            isinstance(value, dict)
            and value.get("renderboard_operation")
            and not value.get("resources")
        ):
            value = {**value, "resources": ("renderboard",)}
        return value

    @model_validator(mode="after")
    def atomic_contract(self) -> _PlanItem:
        if self.kind == "answer" and (
            self.renderboard_operation
            or self.generate_content
            or self.generation_tools
            or self.worker_tools
            or self.files
            or self.resources
        ):
            raise ValueError(
                "Direct answers contain the final abstract and require zero operations"
            )
        if self.generation_tools and not self.generate_content:
            raise ValueError("Generation tools belong to generated Item content")
        if self.worker_tools and any(not name.strip() for name in self.worker_tools):
            raise ValueError("Worker tool requirements require non-empty names")
        if len(set(self.worker_tools)) != len(self.worker_tools):
            raise ValueError("Declare each required worker tool once")
        if self.generate_content and (
            self.renderboard_operation is None
            or self.renderboard_operation.action not in {"create_item", "update_item"}
        ):
            raise ValueError("Content generation targets Item creation or update")
        if self.id in self.depends_on or len(set(self.depends_on)) != len(self.depends_on):
            raise ValueError("Dependencies must be unique and exclude the current item")
        if self.renderboard_operation is not None and any(
            reference.access != "read" for reference in self.files
        ):
            raise ValueError(
                "Renderboard PlanItems allow read-only source files alongside one visual operation"
            )
        if any(not criterion.strip() for criterion in self.acceptance):
            raise ValueError("Acceptance criteria require non-empty text")
        if any(not resource.strip() for resource in self.resources):
            raise ValueError("Resource names require non-empty text")
        if len({reference.path for reference in self.files}) != len(self.files):
            raise ValueError("Declare each file once with its strongest required access")
        return self


class ProposalPlanItem(Contract):
    """One validated planning record before the host assigns a Session identity."""

    id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    title: str = Field(min_length=1, max_length=200)
    instruction: str = Field(min_length=1)
    abstract: str = Field(min_length=1, max_length=2000)
    kind: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,95}$")
    acceptance: tuple[str, ...] = Field(min_length=1)
    depends_on: tuple[str, ...] = ()
    pageid: int | None = Field(default=None, ge=0)
    renderboard_operation: RenderboardOperation | None = None
    files: tuple[FileRef, ...] = ()
    resources: tuple[str, ...] = ()
    generate_content: bool = False
    worker_tools: tuple[str, ...] = ()

    _abstract = field_validator("abstract")(status_abstract)


class PlanProposal(Contract):
    """Application-visible batch under workflow validation before persistence."""

    items: tuple[ProposalPlanItem, ...]


def proposal_plan_item(item: _PlanItem) -> ProposalPlanItem:
    """Expose one normalized planning record to a trusted workflow validator."""
    return ProposalPlanItem(
        id=item.id,
        title=item.title,
        instruction=item.instruction,
        abstract=item.abstract,
        kind=item.kind,
        acceptance=item.acceptance,
        depends_on=item.depends_on,
        pageid=item.pageid,
        renderboard_operation=item.renderboard_operation,
        files=item.files,
        resources=item.resources,
        generate_content=item.generate_content,
        worker_tools=item.worker_tools,
    )


class TreeEntry(Contract):
    path: str
    kind: Literal["directory", "file", "symlink"]

    _path = field_validator("path")(project_path)


class ChildAgentStatus(Contract):
    session_id: str
    name: str
    plan_item_id: str
    status_path: str
    state: Literal["running", "completed", "failed", "cancelled"] = "running"
    abstract: str


class StatusDocument(Contract):
    schema_version: Literal[3] = 3
    session_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    agent_type: str = "streaming"
    application_name: str | None = None
    child_agents: tuple[ChildAgentStatus, ...] = ()
    task: TaskMetadata | None = None
    skill: SkillMetadata | None = None
    status_seq: int = Field(default=0, ge=0)
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)
    run_state: Literal["idle", "running", "completed", "failed", "cancelled"] = "idle"
    process_state: Literal[
        "idle", "planning", "processing", "completed", "failed", "paused", "cancelled"
    ] = "idle"
    run_error: str | None = None
    progress: str = ""
    stop_requested: bool = False
    active_request_id: str | None = None
    request_history: tuple[RequestRecord, ...] = ()
    delegation_history: tuple[DelegationRecord, ...] = ()
    errors: tuple[StatusError, ...] = ()
    actions: tuple[ActionRecord, ...] = ()
    plan_items: tuple[_PlanItem, ...] = ()
    items: tuple[ItemRecord, ...] = ()
    configuration: tuple[ConfigRecord, ...] = ()
    project_tree: tuple[TreeEntry, ...] = ()
    renderboard: RenderboardState = Field(default_factory=RenderboardState)

    @model_validator(mode="before")
    @classmethod
    def migrate_task_abstract(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        if normalized.get("schema_version") != 3:
            normalized.pop("schema_version", None)
        if "status_seq" not in normalized and "revision" in normalized:
            normalized["status_seq"] = normalized.pop("revision")
        configuration = normalized.get("configuration")
        if isinstance(configuration, list):
            migrated_configuration: list[Any] = []
            items = list(normalized.get("items") or ())
            item_ids = {entry.get("id") for entry in items if isinstance(entry, dict)}
            for record in configuration:
                if not isinstance(record, dict):
                    migrated_configuration.append(record)
                    continue
                identity = record.get("id", "agent")
                item_id = record.get("item_id") or f"config:{identity}"
                entry = {key: value for key, value in record.items() if key != "revision"} | {
                    "item_id": item_id
                }
                migrated_configuration.append(entry)
                if item_id in item_ids:
                    continue
                abstract = record.get("abstract") or f"Configuration {identity}"
                title = record.get("title") or identity
                items.append(
                    {
                        "id": item_id,
                        "kind": "config",
                        "title": title,
                        "abstract": abstract,
                        "active_revision": 0,
                        "metadata": {"configuration_id": identity},
                        "revisions": (
                            {
                                "revision": 0,
                                "abstract": abstract,
                                "operation": "configure",
                                "content": json.dumps(
                                    record.get("value") or {},
                                    ensure_ascii=False,
                                    separators=(",", ":"),
                                ),
                                "metadata": {"configuration_id": identity},
                            },
                        ),
                    }
                )
                item_ids.add(item_id)
            normalized["configuration"] = migrated_configuration
            normalized["items"] = items
        legacy_abstract = normalized.pop("task_abstract", "")
        task = normalized.get("task")
        if isinstance(task, dict) and not task.get("abstract"):
            normalized["task"] = {
                **task,
                "abstract": legacy_abstract or task.get("name") or task.get("task_id", "Task"),
            }
        return normalized

    @model_validator(mode="after")
    def valid_item_ids(self) -> StatusDocument:
        identities = [item.id for item in self.items]
        if len(identities) != len(set(identities)):
            raise ValueError("Item IDs must be unique across this session")
        config_ids = [config.id for config in self.configuration]
        if len(config_ids) != len(set(config_ids)):
            raise ValueError("Configuration IDs must be unique across this session")
        for config in self.configuration:
            if not config.abstract.strip():
                raise ValueError("Every configuration entry requires an abstract")
            item = next((entry for entry in self.items if entry.id == config.item_id), None)
            if item is None or item.kind != "config":
                raise ValueError("Every configuration value requires a config Item")
        return self

    @model_validator(mode="after")
    def valid_dag(self) -> StatusDocument:
        by_id = {item.id: item for item in self.plan_items}
        if len(by_id) != len(self.plan_items):
            raise ValueError("Plan item IDs must be unique across this session")
        successors: dict[str, list[str]] = {identity: [] for identity in by_id}
        remaining = {item.id: len(item.depends_on) for item in self.plan_items}
        for item in self.plan_items:
            for dependency in item.depends_on:
                if dependency not in by_id:
                    raise ValueError(f"Unknown dependency: {dependency}")
                successors[dependency].append(item.id)
            if item.status in {"processing", "done"} and any(
                by_id[dependency].status != "done" for dependency in item.depends_on
            ):
                raise ValueError("Active or completed items require completed dependencies")
        ready = deque(identity for identity, count in remaining.items() if not count)
        visited = 0
        while ready:
            visited += 1
            for successor in successors[ready.popleft()]:
                remaining[successor] -= 1
                if remaining[successor] == 0:
                    ready.append(successor)
        if visited != len(by_id):
            raise ValueError("Plan dependencies contain a cycle")
        return self


def conflicts(first: _PlanItem, second: _PlanItem) -> bool:
    left_operation = first.renderboard_operation
    right_operation = second.renderboard_operation
    if left_operation is not None and right_operation is not None:
        if left_operation.pageid == right_operation.pageid and (
            left_operation.item_id is None
            or right_operation.item_id is None
            or bool(
                {left_operation.item_id, *left_operation.replaces}
                & {right_operation.item_id, *right_operation.replaces}
            )
        ):
            return True
        shared = set(first.resources).intersection(second.resources) - {"renderboard"}
        return bool(shared)
    if set(first.resources).intersection(second.resources):
        return True
    return any(
        left.path == right.path and (left.access != "read" or right.access != "read")
        for left in first.files
        for right in second.files
    )
