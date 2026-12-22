"""Project public STATUS into display artifacts and separate model-facing summaries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5

from a2a.types import Artifact, Part
from google.protobuf.json_format import ParseDict

from interax_work.status_view import ItemStatus, RevisionStatus, StatusSnapshot

HTML_EXTENSION = "urn:interax:a2a:renderable-html:v1"
PROFILE_EXTENSION = "urn:interax:a2a:interaction-profile:v1"


@dataclass(frozen=True)
class ElementDescription:
    title: str
    abstract: str


@dataclass(frozen=True)
class PagePublication:
    """Public descriptions and readiness compared independently by the publisher."""

    artifact_id: str
    page_id: str
    title: str
    abstract: str
    index: int | None
    elements: dict[str, ElementDescription]
    ready_content: str | None
    english: bool = False

    @property
    def overview(self) -> str:
        # The board uses the page title when no separate abstract was supplied.
        return "" if self.abstract.strip() == self.title.strip() else self.abstract

    @property
    def location(self) -> str:
        if self.english:
            return f"Page {self.index + 1}" if self.index is not None else f"Page “{self.title}”"
        return f"第{self.index + 1}页" if self.index is not None else f"页面「{self.title}」"

    @property
    def label(self) -> str:
        if self.english and self.index is not None:
            return f"{self.location} “{self.title}”"
        return f"{self.location}「{self.title}」" if self.index is not None else self.location


@dataclass
class ContentProjection:
    artifacts: dict[str, Artifact] = field(default_factory=dict[str, Artifact])
    pages: dict[tuple[str, str], PagePublication] = field(
        default_factory=dict[tuple[str, str], PagePublication]
    )


def active_revision(item: ItemStatus) -> RevisionStatus | None:
    return next((r for r in item.revisions if r.revision == item.active_revision), None)


def generated_visible(item: ItemStatus) -> bool:
    revision = active_revision(item)
    return bool(
        not item.hidden
        and not item.deleted
        and revision is not None
        and not revision.deleted
        and revision.content
        and revision.content.strip()
    )


def html_artifact(
    session_id: str, identity: str, pages: list[dict[str, Any]], *, english: bool = False
) -> Artifact:
    """Version is assigned durably by the publisher before this artifact is delivered."""
    part = Part(media_type="application/json")
    ParseDict(
        {
            "htmlId": uuid5(NAMESPACE_URL, f"interax:html:{session_id}:{identity}").urn,
            "pages": pages,
        },
        part.data,
    )
    return Artifact(
        artifact_id=identity,
        name="HTML pages" if english else "HTML 页面集合",
        extensions=[HTML_EXTENSION],
        parts=[part],
    )


def content_key(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def content_projection(
    snapshot: StatusSnapshot, base_url: str, *, english: bool = False
) -> ContentProjection:
    """Full display collections plus page summaries; no private execution metadata.

    Board shells/hidden/deleted items cannot establish readiness. An empty collection
    remains representable so removals can be published after an earlier delivery.
    """
    result = ContentProjection()
    pages: list[dict[str, Any]] = []
    for page in sorted(snapshot.renderboard.pages, key=lambda p: (p.index, p.pageid)):
        if page.status == "deleted":
            continue
        visible = [
            item
            for item in snapshot.items
            if item.pageid == page.pageid and generated_visible(item)
        ]
        if page.role == "shell" and not visible:
            continue
        ready = bool(snapshot.renderboard.enabled and page.html and page.html.strip() and visible)
        payload: dict[str, Any] = {
            "id": str(page.pageid),
            "title": page.title or (f"Page {page.pageid}" if english else f"页面 {page.pageid}"),
            "html": page.html,
            "baseUri": f"{base_url}/{quote(page.html_path, safe='/')}",
        }
        if page.canvas:
            payload["viewport"] = {"width": page.canvas.width, "height": page.canvas.height}
        if ready:
            pages.append(payload)
        # Titles, abstracts and reordering alone do not constitute newly generated content.
        ready_key = (
            content_key(
                [
                    page.html,
                    [
                        (item.id, revision.content)
                        for item in visible
                        if (revision := active_revision(item)) is not None
                    ],
                ]
            )
            if ready
            else None
        )
        result.pages[("presentation", str(page.pageid))] = PagePublication(
            english=english,
            artifact_id="presentation",
            page_id=str(page.pageid),
            title=payload["title"],
            abstract=page.abstract,
            index=page.index,
            elements={
                item.id: ElementDescription(
                    item.title or ("Untitled element" if english else "未命名元素"), item.abstract
                )
                for item in visible
            },
            ready_content=ready_key,
        )
    result.artifacts["presentation"] = html_artifact(
        snapshot.session_id, "presentation", pages, english=english
    )
    for item in snapshot.items:
        if item.pageid is not None or item.kind == "config":
            continue
        revision = active_revision(item)
        identity = f"content:{item.id}"
        html_file = item.id.startswith("file:") and PurePosixPath(item.id).suffix.lower() in {
            ".html",
            ".htm",
        }
        if html_file:
            ready = generated_visible(item)
            payload = {
                "id": item.id,
                "title": item.title or item.id,
                "html": revision.content if revision else None,
                "baseUri": f"{base_url}/{quote(item.id.removeprefix('file:'), safe='/')}",
            }
            result.artifacts[identity] = html_artifact(
                snapshot.session_id, identity, [payload] if ready else [], english=english
            )
            if not item.deleted:
                result.pages[(identity, item.id)] = PagePublication(
                    english=english,
                    artifact_id=identity,
                    page_id=item.id,
                    title=item.title or ("Untitled page" if english else "未命名页面"),
                    abstract=item.abstract,
                    index=None,
                    elements={},
                    ready_content=content_key(payload["html"]) if ready else None,
                )
    return result


def plan_projection(snapshot: StatusSnapshot, requests: set[str]) -> dict[str, str]:
    """Plan intentions keyed by stable ID; execution progress is not a notification."""
    return {
        item.id: item.title
        for item in snapshot.plan_items
        if item.request_id in requests and item.status != "superseded"
    }


def plan_changes(
    previous: dict[str, str], current: dict[str, str], *, english: bool = False
) -> str:
    changes: list[str] = []
    for identity, title in current.items():
        if identity not in previous:
            changes.append(f"New plan: {title}" if english else f"新增计划：{title}")
        elif title != previous[identity]:
            changes.append(
                f"Plan changed from “{previous[identity]}” to “{title}”."
                if english
                else f"计划「{previous[identity]}」调整为：{title}"
            )
    changes.extend(
        f"Plan withdrawn: {title}" if english else f"已撤回计划：{title}"
        for identity, title in previous.items()
        if identity not in current
    )
    return "\n".join(changes)


def page_changes(previous: PagePublication | None, current: PagePublication | None) -> str:
    """Describe observed public changes, without diffing HTML or interpreting prose."""
    if current is None or current.ready_content is None:
        if not previous or not previous.ready_content:
            return ""
        if current is None:
            return (
                f"{previous.label} was removed."
                if previous.english
                else f"{previous.label}已移除。"
            )
        return (
            f"{previous.label} has no visible content."
            if previous.english
            else f"{previous.label}当前无可展示内容。"
        )
    english = current.english
    # First display (including restoration) introduces the currently visible content.
    if previous is not None and previous.ready_content is None:
        previous = None
    changes: list[str] = []
    if previous is None:
        changes.append(
            f"{current.label} is ready." if english else f"{current.label}已有可见内容。"
        )
    elif (current.index, current.title) != (previous.index, previous.title):
        changes.append(
            f"{previous.label} is now {current.label}."
            if english
            else f"{previous.label}现为{current.label}。"
        )
    if previous is None or current.overview != previous.overview:
        if current.overview:
            changes.append(
                f"{current.location} overview: {current.overview}"
                if english
                else f"{current.location}的概览：{current.overview}"
            )
        elif previous and previous.overview:
            changes.append(
                f"{current.location} overview removed."
                if english
                else f"{current.location}的概览已移除。"
            )
    old_elements = previous.elements if previous else {}
    for identity, element in current.elements.items():
        old = old_elements.get(identity)
        if element == old:
            continue
        name = element.title
        if old is None:
            action = "created" if english else "已生成"
        else:
            action = "updated" if english else "已更新"
            if old.title != element.title:
                name = (
                    f"{old.title} (now {element.title})"
                    if english
                    else f"{old.title}（现名 {element.title}）"
                )
        if english:
            detail = f": {element.abstract}" if element.abstract else "."
            changes.append(f"{current.location}: {name} {action}{detail}")
            continue
        detail = f"：{element.abstract}" if element.abstract else ""
        changes.append(f"{current.location}的 {name} {action}{detail}")
    changes.extend(
        f"{current.location}: {element.title} removed."
        if english
        else f"{current.location}的 {element.title} 已移除。"
        for identity, element in old_elements.items()
        if identity not in current.elements
    )
    if not changes and previous is not None and current.ready_content != previous.ready_content:
        changes.append(
            f"{current.label} content updated." if english else f"{current.label}的展示内容已更新。"
        )
    return "\n".join(changes)
