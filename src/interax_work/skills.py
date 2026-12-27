"""Validated Skill contracts and read-only material loading."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .plans import CanvasSpec, ComponentBounds


class VisualContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    initialize: str
    templates: dict[str, str] = Field(default_factory=dict)
    item_unit: Literal["page", "component"] = "component"
    page_key: str = "default"
    page_title: str = ""
    page_abstract: str = ""
    initial_items: tuple[VisualItemContract, ...] = ()
    canvas: CanvasSpec | None = None
    component_guidance: str = ""
    layout: dict[str, ComponentBounds] = Field(default_factory=dict)
    presentation_guidance: str = ""

    @model_validator(mode="after")
    def validate_layout(self) -> VisualContract:
        canvas = self.canvas
        if canvas is not None and any(
            bounds.x < canvas.padding
            or bounds.y < canvas.padding
            or bounds.x + bounds.width > canvas.width - canvas.padding
            or bounds.y + bounds.height > canvas.height - canvas.padding
            for bounds in self.layout.values()
        ):
            raise ValueError("Skill layout slots must fit the configured canvas padding")
        return self

    @field_validator("templates")
    @classmethod
    def validate_template_names(cls, value: dict[str, str]) -> dict[str, str]:
        if any(re.fullmatch(r"[A-Za-z0-9_-]+", name) is None for name in value):
            raise ValueError("Page template names use letters, numbers, hyphens, and underscores")
        return value


class VisualItemContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    item_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
    title: str = ""
    abstract: str = ""
    material: str | None = None
    unit: Literal["page", "component"] = "component"


class ItemKindContract(BaseModel):
    """One Skill-declared Item granularity and its public STATUS abstract policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,95}$")
    unit: str = Field(min_length=1, max_length=80)
    identity: str = Field(min_length=1, max_length=500)
    abstract: str = Field(min_length=1, max_length=1000)
    revision: str = Field(min_length=1, max_length=1000)
    max_generated_chars: int | None = Field(default=None, gt=0)
    required_source_tokens: tuple[str, ...] = ()
    forbidden_source_tokens: tuple[str, ...] = ()
    auto_focus: bool = False

    @field_validator("required_source_tokens", "forbidden_source_tokens")
    @classmethod
    def source_tokens_are_exact(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not token or token.strip() != token for token in value):
            raise ValueError("Source validation tokens require non-empty exact text")
        if len(value) != len(set(value)):
            raise ValueError("Declare each source validation token once")
        return value


class ItemContract(BaseModel):
    """Item granularity shared by visual, file, configuration and domain work."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    default_unit: str = "one independently reviewable result"
    plan_abstract: str = "State the completed user-visible outcome in one short sentence."
    kinds: tuple[ItemKindContract, ...] = ()

    @field_validator("default_unit", "plan_abstract")
    @classmethod
    def non_empty_policy(cls, value: str) -> str:
        normalized = " ".join(value.split())
        if not normalized:
            raise ValueError("Item contract policy text requires non-empty content")
        return normalized

    @model_validator(mode="after")
    def unique_kinds(self) -> ItemContract:
        identities = [entry.kind for entry in self.kinds]
        if len(identities) != len(set(identities)):
            raise ValueError("Item contracts require unique kind names")
        return self

    def for_kind(self, kind: str) -> ItemKindContract | None:
        return next((entry for entry in self.kinds if entry.kind == kind), None)

    def public_summary(self) -> dict[str, object]:
        return self.model_dump(mode="json")

    def require_kind(self, kind: str) -> ItemKindContract:
        if kind == "answer":
            raise ValueError(
                "Direct answers are owned by the runtime and have no Item kind contract"
            )
        entry = self.for_kind(kind)
        if entry is None:
            available = ", ".join(item.kind for item in self.kinds) or "none"
            raise ValueError(
                f"Plan item kind {kind!r} is outside the Skill Item contract: {available}"
            )
        return entry


class ToolContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    page_mode: Literal["single", "multi"] = "single"
    public_tools: tuple[str, ...] = ()
    private_tools: tuple[str, ...] = ()


class Skill:
    """Read one skill directory and expose validated contracts and material."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"Skill directory is absent: {root}")
        self.name = self.root.name
        self._skill_text = self.read("SKILL.md")
        self.metadata = self._frontmatter()
        self.description = self.metadata.get("description", "")
        self.visual = VisualContract.model_validate_json(self.read("visual.json"))
        self.tools = ToolContract.model_validate_json(self.read("tools.json"))
        item_path = self.root / "items.json"
        self.items = (
            ItemContract.model_validate_json(item_path.read_text(encoding="utf-8"))
            if item_path.is_file() and not item_path.is_symlink()
            else ItemContract()
        )
        self.default_template = self.material(self.visual.initialize)
        self.templates = {name: self.material(path) for name, path in self.visual.templates.items()}

    def _frontmatter(self) -> dict[str, str]:
        lines = self._skill_text.splitlines()
        if not lines or lines[0].strip() != "---":
            return {}
        values: dict[str, str] = {}
        for line in lines[1:]:
            if line.strip() == "---":
                return values
            if ":" in line:
                key, value = line.split(":", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
        raise ValueError("SKILL.md frontmatter requires a closing delimiter")

    def _resolve(self, relative_path: str) -> Path:
        normalized = Path(relative_path)
        if normalized.is_absolute() or ".." in normalized.parts or str(normalized) == ".":
            raise ValueError("Skill material uses a normalized relative path")
        return (self.root / normalized).resolve()

    def read(self, relative_path: str) -> str:
        path = self._resolve(relative_path)
        if self.root not in path.parents or path.is_symlink() or not path.is_file():
            raise ValueError(f"Skill material is absent or outside the directory: {relative_path}")
        if path.stat().st_size > 100_000:
            raise ValueError("Skill material exceeds the 100000-byte limit")
        return path.read_text(encoding="utf-8")

    def material(self, relative_path: str) -> str:
        return self.read(relative_path)

    def catalog(self) -> dict[str, object]:
        return {
            "name": self.name,
            "description": self.description,
            "metadata": dict(self.metadata),
            "item_unit": self.visual.item_unit,
            "page_mode": self.tools.page_mode,
            "public_tools": list(self.tools.public_tools),
            "templates": list(self.templates),
            "page_key": self.visual.page_key,
            "page_title": self.visual.page_title,
            "canvas": self.visual.canvas.model_dump(mode="json") if self.visual.canvas else None,
            "initial_items": [item.model_dump(mode="json") for item in self.visual.initial_items],
            "material_sources": [self.visual.initialize, *self.visual.templates.values()],
            "item_contract": self.items.public_summary(),
        }


def skill_catalog(root: str | Path) -> list[dict[str, object]]:
    directory = Path(root)
    if directory.is_symlink() or not directory.is_dir():
        raise FileNotFoundError(f"Skill root is absent: {root}")
    catalog = []
    for path in sorted(directory.iterdir()):
        if not path.is_dir():
            continue
        # A removed Skill may leave only Python's untracked bytecode directory.
        cache = path / "__pycache__"
        if not path.is_symlink() and cache.is_dir() and list(path.iterdir()) == [cache]:
            continue
        catalog.append(Skill(path).catalog())
    return catalog


def load_skill(root: str | Path) -> Skill:
    return Skill(Path(root))
