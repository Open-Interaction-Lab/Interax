"""Copy-on-write HTML rendering boards owned by individual StreamingAgent instances."""

from __future__ import annotations

import html
import json
import re
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Literal

from .components import (
    CANVAS_STYLE,
    component_bounds,
    component_document,
    component_frame,
    component_language,
    page_runtime,
    text_language,
)
from .plans import (
    CanvasSpec,
    ComponentBounds,
    RenderboardItem,
    RenderboardOperation,
    RenderboardPage,
    RenderboardRevision,
    RenderboardState,
    project_path,
)
from .session import CodingSession
from .status import atomic_write, file_lock

RenderboardMode = Literal["single", "multi"]
RenderboardRenderer = Callable[
    [RenderboardPage, tuple[RenderboardItem, ...], Mapping[str, str], Mapping[str, str]], str
]


class Renderboard:
    """Render a single-page or multi-page HTML board with immutable Item revisions."""

    def __init__(
        self,
        session: CodingSession,
        *,
        mode: RenderboardMode = "single",
        page_template: str | None = None,
        assets: Mapping[str, str] | None = None,
        renderer: RenderboardRenderer | None = None,
        auto_focus_kinds: frozenset[str] = frozenset(),
    ) -> None:
        self.session = session
        self.mode = mode
        self.page_template = page_template or self.default_page_template()
        self.assets = dict(assets or {})
        self.renderer = renderer
        self.auto_focus_kinds = auto_focus_kinds
        self.root = session.root / "renderboard"
        self.pages_root = self.root / "pages"
        self.items_root = self.root / "items"
        self.assets_root = self.root / "assets"
        self.templates_root = self.root / "templates"
        self.page_templates: dict[str, tuple[str, str]] = {}
        self._templates_by_source: dict[str, str] = {}
        self._default_material_source: str | None = None
        self._default_canvas: CanvasSpec | None = None
        with file_lock(self.session.root / ".interax" / "renderboard.lock"):
            self._initialize_files()
            self._initialize_status()

    @staticmethod
    def default_page_template() -> str:
        return """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Renderboard page {{pageid}}</title>
  <style>
    :root { background: #ffffff; }
    html, body { width: 100%; height: 100%; margin: 0; background: #ffffff; }
    body { display: grid; place-items: center; overflow: hidden; }
    #renderboard-page {
      position: relative;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #ffffff;
    }
  </style>
</head>
<body>
  <main id="renderboard-page" data-pageid="{{pageid}}">
{{items}}
  </main>
</body>
</html>
"""

    @property
    def state(self) -> RenderboardState:
        return self.session.snapshot().renderboard

    def _initialize_files(self) -> None:
        for directory in (
            self.pages_root,
            self.items_root,
            self.assets_root,
            self.templates_root,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        template = self.templates_root / "page.html"
        if template.exists():
            self.page_template = template.read_text(encoding="utf-8")
        else:
            atomic_write(template, self.page_template)
        assets_path = self.root / "assets.json"
        if assets_path.exists():
            self.assets = json.loads(assets_path.read_text(encoding="utf-8"))
        else:
            atomic_write(assets_path, json.dumps(self.assets, ensure_ascii=False, indent=2) + "\n")
        page_path = self.session.root / "renderboard/pages/page-0.html"
        if not page_path.exists():
            atomic_write(
                page_path,
                self._render_html(
                    RenderboardPage(
                        pageid=0,
                        html_path=page_path.relative_to(self.session.root).as_posix(),
                        abstract="Root Renderboard page for generated visual content",
                        role="shell",
                        page_key="default",
                    ),
                    (),
                ),
            )

    def _initialize_status(self) -> None:
        current = self.session.snapshot().renderboard
        if current.mode not in {"single", self.mode}:
            raise ValueError("Renderboard mode is fixed for a session")
        if not current.enabled:
            self.session.store.update(lambda _: {"renderboard": RenderboardState(mode=self.mode)})
            return
        if current.mode == self.mode:
            return
        state = RenderboardState.model_validate(
            {**current.model_dump(mode="python"), "mode": self.mode}
        )
        self.session.store.update(lambda _: {"renderboard": state})

    def _render_html(
        self,
        page: RenderboardPage,
        items: tuple[RenderboardItem, ...],
        contents: Mapping[str, str] | None = None,
    ) -> str:
        content_by_id = contents or {}
        active = [item for item in items if not item.deleted]
        page_template = self._templates_by_source.get(page.material_source, self.page_template)
        languages = {
            item.item_id: component_language(content_by_id.get(item.item_id, "")) for item in active
        }
        language = page.language or next(
            (
                languages[item.item_id]
                for item in active
                if not item.hidden and languages[item.item_id]
            ),
            None,
        )
        if not language:
            for item in active:
                if not item.hidden and (
                    language := text_language(content_by_id.get(item.item_id, ""))
                ):
                    break
        language = language or "zh"
        page_template = re.sub(
            r"""(<html\b[^>]*?\slang\s*=\s*["'])(?:en|zh)(?:-[\w-]+)?(["'])""",
            rf"\g<1>{language}\2",
            page_template,
            count=1,
            flags=re.I,
        )
        descriptors: list[dict[str, object]] = [
            {
                "item_id": item.item_id,
                "title": item.title,
                "revision": item.active_revision,
                "bounds": bounds.model_dump()
                if (bounds := component_bounds(item, index, len(active), page.canvas))
                else None,
                "hidden": item.hidden,
                "z_index": item.z_index,
                "auto_focus": self._auto_focus(item),
                "html": component_document(
                    content_by_id.get(item.item_id, ""),
                    language=languages[item.item_id] or language,
                ),
            }
            for index, item in enumerate(active)
        ]
        item_html = "\n".join(component_frame(entry) for entry in descriptors)
        if self.renderer is not None:
            rendered = self.renderer(page, items, content_by_id, self.assets)
            if not isinstance(rendered, str) or not rendered.strip():
                raise ValueError("Renderboard renderer must return non-empty HTML")
            return rendered
        rendered = (
            page_template.replace("{{language}}", language)
            .replace("{{pageid}}", html.escape(str(page.pageid), quote=True))
            .replace("{{items}}", item_html)
            .replace(
                "{{assets}}",
                html.escape(json.dumps(self.assets, ensure_ascii=False), quote=True),
            )
        )
        canvas_style = CANVAS_STYLE
        if page.canvas is not None:
            canvas_style += (
                f"<style>:root{{--canvas-width:{page.canvas.width}px;"
                f"--canvas-height:{page.canvas.height}px}}</style>"
            )
        if "</head>" in rendered:
            rendered = rendered.replace("</head>", canvas_style + "</head>", 1)
        else:
            rendered = canvas_style + rendered
        return rendered + page_runtime(page.pageid, descriptors, page.canvas)

    def _auto_focus(self, item: RenderboardItem) -> bool:
        active = next(
            revision for revision in item.revisions if revision.revision == item.active_revision
        )
        if active.plan_item_id is None:
            return False
        plan = next(
            (
                entry
                for entry in self.session.snapshot().plan_items
                if entry.id == active.plan_item_id
            ),
            None,
        )
        return plan is not None and plan.kind in self.auto_focus_kinds

    def _revision_path(self, pageid: int, item_id: str, revision: int) -> Path:
        project_path(item_id)
        relative = f"renderboard/items/page-{pageid}/{item_id}/revision-{revision}.html"
        project_path(relative)
        return self.session.root / relative

    def _page_path(self, pageid: int) -> Path:
        relative = f"renderboard/pages/page-{pageid}.html"
        project_path(relative)
        return self.session.root / relative

    def _item(self, state: RenderboardState, pageid: int, item_id: str) -> RenderboardItem:
        try:
            return next(
                item for item in state.items if item.pageid == pageid and item.item_id == item_id
            )
        except StopIteration as error:
            raise KeyError(f"Renderboard Item does not exist: page {pageid}, {item_id}") from error

    def _page(self, state: RenderboardState, pageid: int) -> RenderboardPage:
        try:
            return next(page for page in state.pages if page.pageid == pageid)
        except StopIteration as error:
            raise KeyError(f"Renderboard page does not exist: {pageid}") from error

    def _active_contents(self, state: RenderboardState, pageid: int) -> dict[str, str]:
        contents: dict[str, str] = {}
        for item in state.items:
            if item.pageid != pageid or item.deleted:
                continue
            revision = next(
                revision for revision in item.revisions if revision.revision == item.active_revision
            )
            contents[item.item_id] = (self.session.root / revision.html_path).read_text(
                encoding="utf-8"
            )
        return contents

    def _write_page(self, state: RenderboardState, pageid: int) -> None:
        page = self._page(state, pageid)
        contents = self._active_contents(state, pageid)
        items = tuple(item for item in state.items if item.pageid == pageid)
        atomic_write(self.session.root / page.html_path, self._render_html(page, items, contents))

    def _commit(self, state: RenderboardState) -> None:
        previous = self.state
        previous_pages = {page.pageid: page for page in previous.pages}
        pages: list[RenderboardPage] = []
        for page in state.pages:
            selected = tuple(
                (item.item_id, item.active_revision)
                for item in state.items
                if page.status == "active"
                and item.pageid == page.pageid
                and not item.deleted
                and not item.hidden
            )
            old_page = previous_pages.get(page.pageid)
            page_revision = page.state_version
            if old_page is not None and (
                old_page.selected_items != selected
                or old_page.status != page.status
                or old_page.language != page.language
                or old_page.title != page.title
                or old_page.abstract != page.abstract
                or old_page.material_source != page.material_source
                or old_page.canvas != page.canvas
                or tuple(item for item in previous.items if item.pageid == page.pageid)
                != tuple(item for item in state.items if item.pageid == page.pageid)
            ):
                page_revision = old_page.state_version + 1
            pages.append(
                page.model_copy(update={"selected_items": selected, "state_version": page_revision})
            )
        projected = state.model_copy(update={"pages": tuple(pages)})
        self.session.store.update(lambda _: {"renderboard": projected})
        self.session.refresh_index()

    def restore_materials(self) -> None:
        """Load persisted template settings while preserving every Page and Item revision."""
        document = self.session.snapshot()
        if document.skill is not None:
            self.page_templates = {
                template.name: (
                    (self.session.root / template.path).read_text(encoding="utf-8"),
                    template.path,
                )
                for template in document.skill.page_templates
            }
        self._templates_by_source = {
            source: content for content, source in self.page_templates.values()
        }
        if document.renderboard.pages:
            page = document.renderboard.pages[0]
            self._default_material_source = page.material_source
            self._default_canvas = page.canvas

    def initialize_materials(
        self,
        *,
        page_key: str,
        title: str,
        abstract: str,
        items: tuple[tuple[str, str, str, str], ...],
        page_material_source: str | None = None,
        item_materials: Mapping[str, tuple[str, str | None]] | None = None,
        page_templates: Mapping[str, tuple[str, str]] | None = None,
        canvas: CanvasSpec | None = None,
    ) -> None:
        """Create the initial page and stable Item identities from a Skill contract."""
        with file_lock(self.session.root / ".interax" / "renderboard.lock"):
            self.page_templates = dict(page_templates or {})
            self._default_material_source = page_material_source
            self._default_canvas = canvas
            self._templates_by_source = {
                source: content for content, source in self.page_templates.values()
            }
            state = self.state
            page = self._page(state, 0)
            next_page = page.model_copy(
                update={
                    "page_key": page_key,
                    "title": title,
                    "abstract": abstract,
                    "material_source": page_material_source,
                    "canvas": canvas,
                }
            )
            current_items = list(state.items)
            materials = item_materials or {}
            for item_id, item_title, item_abstract, unit in items:
                if any(item.pageid == 0 and item.item_id == item_id for item in current_items):
                    continue
                revision_path = self._revision_path(0, item_id, 0)
                content, material_source = materials.get(item_id, ("", None))
                atomic_write(revision_path, content)
                revision = RenderboardRevision(
                    revision=0,
                    html_path=revision_path.relative_to(self.session.root).as_posix(),
                    abstract=item_abstract,
                    material_source=material_source,
                )
                current_items.append(
                    RenderboardItem(
                        pageid=0,
                        item_id=item_id,
                        title=item_title,
                        abstract=item_abstract,
                        html_path=revision.html_path,
                        delivery_path=revision.html_path,
                        revisions=(revision,),
                        active_revision=0,
                        unit=unit,
                        material_source=material_source,
                    )
                )
            next_state = state.model_copy(
                update={
                    "pages": (next_page,),
                    "items": tuple(current_items),
                    "current_pageid": 0,
                    "last_operation": "skill_initialize",
                }
            )
            self._write_page(next_state, 0)
            self._commit(next_state)

    def _replace_item(
        self,
        state: RenderboardState,
        previous: RenderboardItem,
        content: str,
        *,
        deleted: bool,
        title: str | None = None,
        abstract: str | None = None,
        plan_item_id: str | None = None,
        bounds: ComponentBounds | None = None,
        hidden: bool | None = None,
        z_index: int | None = None,
    ) -> RenderboardState:
        revision_number = max(revision.revision for revision in previous.revisions) + 1
        revision_path = self._revision_path(previous.pageid, previous.item_id, revision_number)
        atomic_write(revision_path, content)
        revision = RenderboardRevision(
            revision=revision_number,
            html_path=revision_path.relative_to(self.session.root).as_posix(),
            plan_item_id=plan_item_id,
            abstract=abstract or previous.abstract,
            deleted=deleted,
        )
        replacement = RenderboardItem(
            pageid=previous.pageid,
            item_id=previous.item_id,
            title=previous.title if title is None else title,
            abstract=previous.abstract if abstract is None else abstract,
            html_path=revision.html_path,
            delivery_path=revision.html_path,
            bounds=previous.bounds if bounds is None else bounds,
            revisions=(*previous.revisions, revision),
            active_revision=revision_number,
            deleted=deleted,
            hidden=previous.hidden if hidden is None else hidden,
            z_index=previous.z_index if z_index is None else z_index,
            unit=previous.unit,
        )
        return state.model_copy(
            update={
                "items": tuple(replacement if item == previous else item for item in state.items)
            }
        )

    def _validate_component_layout(
        self,
        state: RenderboardState,
        page: RenderboardPage,
        item_id: str,
        bounds: ComponentBounds | None,
        hidden: bool = False,
    ) -> None:
        siblings = [
            item
            for item in state.items
            if item.pageid == page.pageid
            and item.item_id != item_id
            and not item.deleted
            and not item.hidden
        ]
        if page.status == "deleted":
            raise ValueError(f"Renderboard page is deleted: {page.pageid}")
        if (
            bounds is not None
            and page.canvas is not None
            and (
                bounds.x < page.canvas.padding
                or bounds.y < page.canvas.padding
                or bounds.x + bounds.width > page.canvas.width - page.canvas.padding
                or bounds.y + bounds.height > page.canvas.height - page.canvas.padding
            )
        ):
            raise ValueError("Component bounds must fit the Skill canvas padding")
        if hidden:
            return
        if (
            bounds is not None
            and not (page.canvas and page.canvas.allow_overlap)
            and any(
                sibling.bounds is not None and bounds.overlaps(sibling.bounds)
                for sibling in siblings
            )
        ):
            raise ValueError("Component bounds overlap an existing Item")
        if (
            page.canvas
            and page.canvas.max_items is not None
            and len(siblings) >= page.canvas.max_items
        ):
            raise ValueError(
                f"Page supports at most {page.canvas.max_items} active component Items"
            )

    @staticmethod
    def _validate_peer_states(
        state: RenderboardState,
        expected_peer_states: Mapping[tuple[int, str], tuple[int | None, bool | None]],
    ) -> None:
        for (peer_pageid, peer_item_id), (expected_revision, expected_hidden) in (
            expected_peer_states.items()
        ):
            peer = next(
                (
                    item
                    for item in state.items
                    if item.pageid == peer_pageid
                    and item.item_id == peer_item_id
                    and not item.deleted
                ),
                None,
            )
            if peer is None:
                raise ValueError(
                    f"Edit conflict: peer Item ({peer_pageid}, {peer_item_id}) is missing or deleted"
                )
            if expected_revision is not None and peer.active_revision != expected_revision:
                raise ValueError(
                    f"Edit conflict: peer Item ({peer_pageid}, {peer_item_id}) revision changed"
                )
            if expected_hidden is not None and peer.hidden != expected_hidden:
                raise ValueError(
                    f"Edit conflict: peer Item ({peer_pageid}, {peer_item_id}) visibility changed"
                )

    def apply(
        self,
        operation: RenderboardOperation,
        *,
        expected_peer_states: Mapping[tuple[int, str], tuple[int | None, bool | None]] | None = None,
    ) -> str:
        """Apply one validated operation and return its active HTML path or summary."""
        with file_lock(self.session.root / ".interax" / "renderboard.lock"):
            state = self.state
            if expected_peer_states:
                self._validate_peer_states(state, expected_peer_states)
            if operation.action == "create_page":
                if self.mode == "single":
                    raise ValueError("Single-page Renderboard mode cannot create pages")
                pageid = operation.pageid
                if pageid is None:
                    pageid = max(page.pageid for page in state.pages) + 1
                if any(page.pageid == pageid for page in state.pages):
                    raise ValueError(f"Renderboard page already exists: {pageid}")
                page = RenderboardPage(
                    pageid=pageid,
                    html_path=f"renderboard/pages/page-{pageid}.html",
                    title=operation.title or operation.abstract or f"Page {pageid}",
                    abstract=operation.abstract or operation.title or f"Page {pageid}",
                    language=operation.page_language,
                    index=len(state.pages),
                    role="content",
                    material_source=self._default_material_source,
                    canvas=self._default_canvas,
                )
                next_state = state.model_copy(update={"pages": (*state.pages, page)})
                next_state = next_state.model_copy(
                    update={
                        "current_pageid": pageid,
                        "current_item_id": None,
                        "current_revision": 0,
                        "last_operation": operation.action,
                    }
                )
                template_source = (
                    self.session.root / page.material_source
                    if page.material_source
                    else self.templates_root / "page.html"
                )
                shutil.copyfile(template_source, self._page_path(pageid))
                atomic_write(self._page_path(pageid), self._render_html(page, ()))
                self._commit(next_state)
                return page.html_path
            if operation.action == "delete_page":
                if self.mode == "single":
                    raise ValueError("Single-page Renderboard mode cannot delete pages")
                if operation.pageid is None:
                    raise ValueError("Renderboard page deletion requires pageid")
                page = self._page(state, operation.pageid)
                if page.status == "deleted":
                    raise ValueError(f"Renderboard page is already deleted: {operation.pageid}")
                remaining_pages = [
                    entry
                    for entry in state.pages
                    if entry.status == "active" and entry.pageid != page.pageid
                ]
                if not remaining_pages:
                    raise ValueError("Renderboard requires one active page")
                replacement = page.model_copy(update={"status": "deleted"})
                next_state = state.model_copy(
                    update={
                        "pages": tuple(
                            replacement if entry == page else entry for entry in state.pages
                        )
                    }
                )
                current_pageid = state.current_pageid
                current_item_id = state.current_item_id
                current_revision = state.current_revision
                if current_pageid == page.pageid:
                    selected = remaining_pages[0]
                    current_pageid = selected.pageid
                    current_item_id = None
                    current_revision = 0
                next_state = next_state.model_copy(
                    update={
                        "current_pageid": current_pageid,
                        "current_item_id": current_item_id,
                        "current_revision": current_revision,
                        "last_operation": operation.action,
                    }
                )
                self._commit(next_state)
                return page.html_path

            if operation.action == "select_page_template":
                if operation.pageid is None or operation.template_name is None:
                    raise ValueError("Page template selection requires pageid and template_name")
                page = self._page(state, operation.pageid)
                if page.status == "deleted":
                    raise ValueError(f"Renderboard page is deleted: {operation.pageid}")
                template = self.page_templates.get(operation.template_name)
                if template is None:
                    raise KeyError(
                        f"Renderboard page template does not exist: {operation.template_name}"
                    )
                _, material_source = template
                replacement = page.model_copy(update={"material_source": material_source})
                next_state = state.model_copy(
                    update={
                        "pages": tuple(
                            replacement if entry == page else entry for entry in state.pages
                        ),
                        "current_pageid": page.pageid,
                        "current_item_id": None,
                        "last_operation": operation.action,
                    }
                )
                self._write_page(next_state, page.pageid)
                self._commit(next_state)
                return page.html_path

            if operation.pageid is None or operation.item_id is None:
                raise ValueError("Item operations require pageid and item_id")
            if operation.action == "create_item" and not any(
                entry.pageid == operation.pageid for entry in state.pages
            ):
                if self.mode == "single":
                    raise ValueError("Additional subjects require multi-page Renderboard mode")
                # A page is numbered when its work is planned and made when that work is done.
                # Work done side by side finishes in any order, so the page takes its place by
                # its number, before the pages numbered after it that happened to come first.
                anchor = next(
                    (entry for entry in state.pages if entry.pageid == operation.after_pageid),
                    None,
                )
                if anchor is None:
                    index = min(
                        (entry.index for entry in state.pages if entry.pageid > operation.pageid),
                        default=len(state.pages),
                    )
                else:
                    # A page asked for while another was shown belongs right
                    # after that one. Several asked for there keep the order of their numbers,
                    # whichever of them is made first.
                    index = 1 + max(
                        entry.index
                        for entry in state.pages
                        if entry is anchor
                        or (entry.after_pageid == anchor.pageid and entry.pageid < operation.pageid)
                    )
                page = RenderboardPage(
                    pageid=operation.pageid,
                    html_path=f"renderboard/pages/page-{operation.pageid}.html",
                    title=operation.page_title or f"Page {operation.pageid}",
                    abstract=operation.page_title or f"Page {operation.pageid}",
                    index=index,
                    after_pageid=None if anchor is None else anchor.pageid,
                    material_source=self._default_material_source,
                    canvas=self._default_canvas,
                )
                moved = (
                    entry.model_copy(update={"index": entry.index + 1})
                    if entry.index >= index
                    else entry
                    for entry in state.pages
                )
                state = state.model_copy(
                    update={"pages": tuple(sorted((*moved, page), key=lambda entry: entry.index))}
                )
            page = self._page(state, operation.pageid)
            if page.status == "deleted":
                raise ValueError(f"Renderboard page is deleted: {operation.pageid}")
            page_updates: dict[str, str] = {}
            if operation.page_language:
                page_updates["language"] = operation.page_language
            if (
                operation.action == "create_item"
                and operation.page_title
                and not any(
                    entry.pageid == page.pageid and not entry.deleted for entry in state.items
                )
            ):
                page_updates.update(title=operation.page_title, abstract=operation.page_title)
            if page_updates:
                replacement_page = page.model_copy(update=page_updates)
                state = state.model_copy(
                    update={
                        "pages": tuple(
                            replacement_page if entry == page else entry for entry in state.pages
                        )
                    }
                )
                page = replacement_page
            existing = next(
                (
                    item
                    for item in state.items
                    if item.pageid == operation.pageid and item.item_id == operation.item_id
                ),
                None,
            )
            if operation.replaces:
                for identity in operation.replaces:
                    replaced = self._item(state, operation.pageid, identity)
                    if replaced.deleted:
                        raise ValueError("Replacement requires an existing sibling Item")
                state = state.model_copy(
                    update={
                        "items": tuple(
                            item.model_copy(update={"hidden": True})
                            if item.pageid == operation.pageid
                            and item.item_id in operation.replaces
                            else item
                            for item in state.items
                        )
                    }
                )
            if operation.action in {"create_item", "update_item"}:
                self._validate_component_layout(
                    state,
                    page,
                    operation.item_id,
                    operation.bounds or (existing.bounds if existing else None),
                    operation.hidden
                    if operation.hidden is not None
                    else existing.hidden
                    if existing
                    else False,
                )
            if operation.action == "create_item":
                if existing is not None:
                    raise ValueError(f"Renderboard Item already exists: {operation.item_id}")
                revision_path = self._revision_path(operation.pageid, operation.item_id, 0)
                atomic_write(revision_path, operation.content or "")
                revision = RenderboardRevision(
                    revision=0,
                    html_path=revision_path.relative_to(self.session.root).as_posix(),
                    plan_item_id=operation.plan_item_id,
                    abstract=operation.abstract or operation.title or operation.item_id,
                )
                created = RenderboardItem(
                    pageid=operation.pageid,
                    item_id=operation.item_id,
                    title=operation.title or operation.item_id,
                    abstract=operation.abstract or operation.title or operation.item_id,
                    html_path=revision.html_path,
                    delivery_path=revision.html_path,
                    revisions=(revision,),
                    active_revision=0,
                    unit=operation.unit,
                    bounds=operation.bounds,
                    hidden=bool(operation.hidden),
                    z_index=operation.z_index or 0,
                )
                next_state = state.model_copy(
                    update={
                        "items": (*state.items, created),
                        "current_pageid": operation.pageid,
                        "current_item_id": operation.item_id,
                        "current_revision": 0,
                        "last_operation": operation.action,
                    }
                )
            elif existing is None:
                raise KeyError(f"Renderboard Item does not exist: {operation.item_id}")
            elif operation.action == "update_item":
                if (
                    operation.expected_revision is not None
                    and existing.active_revision != operation.expected_revision
                ):
                    raise ValueError("Edit conflict: Item revision changed during generation")
                current_content = (
                    (self.session.root / existing.html_path).read_bytes().decode("utf-8")
                )
                if not existing.deleted and current_content == operation.content:
                    replacement = existing.model_copy(
                        update={
                            name: getattr(operation, name)
                            for name in ("title", "abstract", "bounds", "hidden", "z_index")
                            if getattr(operation, name) is not None
                        }
                    )
                    next_state = state.model_copy(
                        update={
                            "items": tuple(
                                replacement if item == existing else item for item in state.items
                            )
                        }
                    )
                else:
                    next_state = self._replace_item(
                        state,
                        existing,
                        operation.content or "",
                        deleted=False,
                        title=operation.title,
                        abstract=operation.abstract,
                        plan_item_id=operation.plan_item_id,
                        bounds=operation.bounds,
                        hidden=operation.hidden,
                        z_index=operation.z_index,
                    )
            elif operation.action in {"hide_item", "show_item"}:
                if existing.deleted:
                    raise ValueError("Visibility changes require an existing Item")
                if (
                    operation.expected_revision is not None
                    and existing.active_revision != operation.expected_revision
                ):
                    raise ValueError("Edit conflict: Item revision changed during visibility update")
                if operation.action == "show_item":
                    self._validate_component_layout(state, page, existing.item_id, existing.bounds)
                replacement = existing.model_copy(
                    update={"hidden": operation.action == "hide_item"}
                )
                next_state = state.model_copy(
                    update={
                        "items": tuple(
                            replacement if item == existing else item for item in state.items
                        )
                    }
                )
            else:
                next_state = self._replace_item(
                    state,
                    existing,
                    "",
                    deleted=True,
                    plan_item_id=operation.plan_item_id,
                )
            next_item = next(
                item
                for item in next_state.items
                if item.pageid == operation.pageid and item.item_id == operation.item_id
            )
            next_state = next_state.model_copy(
                update={
                    "current_pageid": operation.pageid,
                    "current_item_id": operation.item_id,
                    "current_revision": next_item.active_revision,
                    "last_operation": operation.action,
                }
            )
            self._write_page(next_state, operation.pageid)
            self._commit(next_state)
            return page.html_path

    def create_item(self, pageid: int, item_id: str, content: str) -> str:
        return self.apply(
            RenderboardOperation(
                action="create_item", pageid=pageid, item_id=item_id, content=content
            )
        )

    def update_item(self, pageid: int, item_id: str, content: str) -> str:
        return self.apply(
            RenderboardOperation(
                action="update_item", pageid=pageid, item_id=item_id, content=content
            )
        )

    def delete_item(self, pageid: int, item_id: str) -> str:
        return self.apply(
            RenderboardOperation(action="delete_item", pageid=pageid, item_id=item_id)
        )

    def create_page(self, pageid: int | None = None) -> str:
        return self.apply(RenderboardOperation(action="create_page", pageid=pageid))

    def delete_page(self, pageid: int) -> str:
        return self.apply(RenderboardOperation(action="delete_page", pageid=pageid))

    def rollback_item(self, pageid: int, item_id: str, revision: int) -> str:
        """Create a new active revision from an older immutable Item revision."""
        with file_lock(self.session.root / ".interax" / "renderboard.lock"):
            state = self.state
            item = self._item(state, pageid, item_id)
            source = next((entry for entry in item.revisions if entry.revision == revision), None)
            if source is None:
                raise KeyError(f"Renderboard revision does not exist: {revision}")
            if source.deleted:
                raise ValueError("Restore requires a content revision")
            hidden = item.hidden or item.deleted
            self._validate_component_layout(
                state, self._page(state, pageid), item_id, item.bounds, hidden=hidden
            )
            content = (self.session.root / source.html_path).read_text(encoding="utf-8")
            next_state = self._replace_item(
                state, item, content, deleted=False, hidden=hidden, abstract=source.abstract
            )
            restored = self._item(next_state, pageid, item_id)
            next_state = next_state.model_copy(
                update={
                    "current_pageid": pageid,
                    "current_item_id": item_id,
                    "current_revision": restored.active_revision,
                    "last_operation": "restore_item",
                }
            )
            self._write_page(next_state, pageid)
            self._commit(next_state)
            return next_state.items[
                next(
                    index
                    for index, entry in enumerate(next_state.items)
                    if entry.item_id == item_id and entry.pageid == pageid
                )
            ].html_path
