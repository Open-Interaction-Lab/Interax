"""Project the narration that lecture pages carry into one ordered Artifact.

A page Item may embed what a voice should say while the page is shown, split into steps:
``<script type="application/json" id="lecture-script">{"steps":[{"say": ...}, ...]}</script>``.
The narration Artifact lists those steps in page order so that a frontend can speak them itself
and show each page, and each step on it, at the moment it is spoken.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

from a2a.types import Artifact, Part
from google.protobuf.json_format import ParseDict

from a2a_adapters.artifacts import active_revision, generated_visible
from interax_live_lecture.page_titles import plain_page_title
from interax_live_lecture.themes import (
    ArtDirection,
    ThemeName,
    normalize_theme,
    parse_art_direction,
    resolve_theme,
)
from interax_work.status_view import PlanStatus, StatusSnapshot

EXTENSION = "urn:interax:a2a:narration:v1"
ARTIFACT_ID = "narration"
PRESENTATION = "presentation"
_SCRIPT = re.compile(
    r'<script type="application/json" id="lecture-script">(.*?)</script>', re.DOTALL
)

_SOURCE = re.compile(
    r'<script type="application/json" id="lecture-source">(.*?)</script>', re.DOTALL
)

Steps = list[dict[str, Any]]


def _steps(page_id: str, title: str, content: str, request_id: str | None) -> Steps | None:
    """The spoken steps one Item carries, or None when it carries no usable script.

    Each step remembers the request that wrote it under ``requestId``; a publisher turns that
    into the step's ``turn`` and does not publish the identifier itself.
    """
    match = _SCRIPT.search(content)
    if match is None:
        return None
    try:
        script = json.loads(match.group(1))
        written = script["steps"]
    except (ValueError, KeyError, TypeError):
        return None
    if not isinstance(written, list):
        return None
    steps: Steps = []
    for index, entry in enumerate(cast(list[Any], written)):
        if not isinstance(entry, dict):
            continue
        record = cast(dict[str, Any], entry)
        text = record.get("say")
        if not isinstance(text, str) or not text.strip():
            continue
        step: dict[str, Any] = {"pageId": page_id, "pageTitle": title, "step": index, "text": text}
        choice = record.get("choice")
        if isinstance(choice, list) and choice:
            options = [
                cast(dict[str, Any], option)
                for option in cast(list[Any], choice)
                if isinstance(option, dict)
            ]
            step["choice"] = [
                {
                    "text": str(option.get("text", "")),
                    "right": bool(option.get("right")),
                    "say": str(option.get("say", "")),
                }
                for option in options
            ]
        digest = hashlib.sha256(json.dumps(step, ensure_ascii=False, sort_keys=True).encode())
        step["id"] = f"{page_id}:{index}:{digest.hexdigest()[:8]}"
        step["requestId"] = request_id
        steps.append(step)
    return steps


def _pending_slide_plans(snapshot: StatusSnapshot) -> dict[int, PlanStatus]:
    """Map pageid -> active pending/processing slide PlanStatus, excluding deleted pages."""
    deleted_pageids = {
        page.pageid for page in snapshot.renderboard.pages if page.status == "deleted"
    }
    pending: dict[int, PlanStatus] = {}
    for plan in snapshot.plan_items:
        if (
            plan.kind == "slide"
            and plan.pageid is not None
            and plan.pageid not in deleted_pageids
            and plan.status in {"pending", "processing"}
        ):
            pending[plan.pageid] = plan
    return pending


def _ordered_course_pages(
    snapshot: StatusSnapshot, pending_slides: dict[int, PlanStatus]
) -> list[tuple[int, str]]:
    """Return active renderboard pages and pending unmaterialized slides in display order."""
    entries: list[tuple[int, str]] = [
        (page.pageid, plain_page_title(page.title) or f"页面 {page.pageid}")
        for page in sorted(snapshot.renderboard.pages, key=lambda p: (p.index, p.pageid))
        if page.status != "deleted"
    ]
    existing_ids = {pageid for pageid, _ in entries}
    for pageid in sorted(pending_slides):
        if pageid in existing_ids:
            continue
        title = plain_page_title(pending_slides[pageid].title) or f"页面 {pageid}"
        insert_at = next(
            (idx for idx, (existing_id, _) in enumerate(entries) if existing_id > pageid),
            len(entries),
        )
        entries.insert(insert_at, (pageid, title))
    return entries


def page_narration(snapshot: StatusSnapshot) -> list[tuple[str, Steps | None]]:
    """Every page that has Items or an active planned slide, in display order, with its steps.

    ``None`` marks a page whose slide is planned or whose Items exist without a script yet: its
    narration may still be on the way, so a publisher holds later pages back while the request is
    running.
    """
    pending_slides = _pending_slide_plans(snapshot)
    pages: list[tuple[str, Steps | None]] = []
    for pageid, title in _ordered_course_pages(snapshot, pending_slides):
        items = [item for item in snapshot.items if item.pageid == pageid and not item.deleted]
        if not items:
            if pageid in pending_slides:
                pages.append((str(pageid), None))
            continue
        steps: Steps | None = None
        for item in items:
            revision = active_revision(item)
            if generated_visible(item) and revision is not None and revision.content:
                steps = _steps(
                    str(pageid),
                    title,
                    revision.content,
                    revision.request_id,
                )
                if steps is not None:
                    break
        pages.append((str(pageid), steps))
    return pages


def waiting_requests(snapshot: StatusSnapshot) -> dict[str, str | None]:
    """For every page that has Items or a pending slide, the request that owns its pending script.

    A page still waiting for its script holds back only the pages of its own request: a page a
    follow-up puts in the middle of the lecture must not take back the pages after it.
    """
    written: dict[str, str | None] = {}
    for item in snapshot.items:
        revision = active_revision(item)
        if item.pageid is not None and not item.deleted and revision is not None:
            written[str(item.pageid)] = revision.request_id
    for pageid, plan in _pending_slide_plans(snapshot).items():
        if plan.request_id is not None or str(pageid) not in written:
            written[str(pageid)] = plan.request_id
    return written


def page_views(snapshot: StatusSnapshot) -> list[dict[str, str]]:
    """What every page shows: the abstracts of its Items, and the records they were drawn from.

    A frontend whose model speaks with the learner cannot look at the pages. With this it can
    say what is on any of them and knows what the learner is looking at.
    """
    pending_slides = _pending_slide_plans(snapshot)
    views: list[dict[str, str]] = []
    for pageid, title in _ordered_course_pages(snapshot, pending_slides):
        shown = sorted(
            (item for item in snapshot.items if item.pageid == pageid and generated_visible(item)),
            key=lambda item: item.z_index,
        )
        abstracts = [item.abstract for item in shown if item.abstract]
        if abstracts:
            view = {
                "pageId": str(pageid),
                "title": title,
                "shows": " ".join(abstracts),
            }
            revisions = [active_revision(item) for item in shown]
            sources = [
                carried.group(1)
                for revision in revisions
                if revision is not None
                and revision.content
                and (carried := _SOURCE.search(revision.content)) is not None
            ]
            if sources:
                # An Item escapes every opening angle bracket of its record so
                # that the record cannot end its own script element; read back, it is plain.
                view["source"] = "\n".join(
                    json.dumps(json.loads(source), ensure_ascii=False) for source in sources
                )
            views.append(view)
        elif pageid in pending_slides:
            views.append({"pageId": str(pageid), "title": title, "shows": ""})
    return views


def page_keys(pages: list[tuple[str, Steps | None]]) -> dict[str, tuple[str, ...]]:
    """What each page says, as comparable step identities."""
    return {page: tuple(step["id"] for step in steps) for page, steps in pages if steps}


def narration_steps(
    pages: Sequence[tuple[str, Steps | None]],
    heard: dict[str, tuple[str, ...]],
    *,
    complete: bool,
    requests: Sequence[str] = (),
    waiting: dict[str, str | None] | None = None,
) -> Steps:
    """The steps this Task adds: the lecture's in page order, then each later request's.

    ``heard`` holds what each page said when the Task began; a page saying the same thing adds
    nothing. Until the request is ``complete`` a page still waiting for its script holds back
    the pages after it that its own request wrote, so steps are only ever appended.
    ``waiting`` names the request of each page; a page it does not name counts as the lecture's.

    ``requests`` lists the Task's requests in the order they were accepted. A step written for a
    later request carries that request's position as ``turn``: the learner asked for it after
    the lecture had begun, and a speaker says it before going on with the rest.
    """
    steps: Steps = []
    held: set[int] = set()
    for page, written in pages:
        if written is None:
            if not complete:
                request = (waiting or {}).get(page)
                held.add(requests.index(request) if request in requests else 0)
            continue
        if heard.get(page) == tuple(step["id"] for step in written):
            continue
        for step in written:
            published = {key: value for key, value in step.items() if key != "requestId"}
            request = step.get("requestId")
            turn = requests.index(request) if request in requests else 0
            if turn in held:
                continue
            if turn:
                published["turn"] = turn
            steps.append(published)
    # A follow-up's page may stand in the middle of the board; its steps still come after
    # those already published.
    return sorted(steps, key=lambda step: step.get("turn", 0))


def _latest_course_visual(snapshot: StatusSnapshot) -> tuple[ThemeName | None, ArtDirection | None]:
    """Resolve the chronologically latest active course theme or custom art direction."""
    active_pages = {page.pageid for page in snapshot.renderboard.pages if page.status == "active"}
    request_order = {record.request_id: index for index, record in enumerate(snapshot.requests)}
    plan_order = {plan.id: index for index, plan in enumerate(snapshot.plan_items)}
    plan_request = {plan.id: plan.request_id for plan in snapshot.plan_items}

    slides: list[tuple[tuple[int, int, str, int, int], str]] = []
    for item in snapshot.items:
        if item.deleted or item.pageid is None:
            continue
        if active_pages and item.pageid not in active_pages:
            continue
        if not (item.id == "slide" or item.id.endswith(":slide")):
            continue
        revision = active_revision(item)
        if revision is None or not revision.content:
            continue
        plan_id = revision.plan_item_id
        req_id = revision.request_id or (plan_request.get(plan_id) if plan_id is not None else None)
        key = (
            request_order.get(req_id, -1) if req_id is not None else -1,
            plan_order.get(plan_id, -1) if plan_id is not None else -1,
            revision.created_at,
            item.active_revision,
            item.pageid,
        )
        slides.append((key, revision.content))

    for _, content in sorted(slides, key=lambda pair: pair[0], reverse=True):
        source_match = _SOURCE.search(content)
        if source_match is not None:
            try:
                carried = json.loads(source_match.group(1))
            except ValueError:
                carried = None
            if isinstance(carried, dict):
                raw_art = (
                    carried.get("art_direction")
                    if "art_direction" in carried
                    else carried.get("design")
                )
                art = parse_art_direction(raw_art)
                if art is not None:
                    return (None, art)
                matched = normalize_theme(carried.get("theme"))
                if matched is not None:
                    return (matched, None)

    for _, content in sorted(slides, key=lambda pair: pair[0][-1]):
        script_match = _SCRIPT.search(content)
        if script_match is not None:
            try:
                script = json.loads(script_match.group(1))
            except ValueError:
                script = None
            if isinstance(script, dict) and isinstance(script.get("learner"), dict):
                learner = cast(dict[str, Any], script["learner"])
                raw_art = (
                    learner.get("art_direction")
                    if "art_direction" in learner
                    else learner.get("design")
                )
                art = parse_art_direction(raw_art)
                if art is not None:
                    return (None, art)
                return (resolve_theme(learner.get("theme"), style=learner.get("style")), None)
    return (None, None)


def course_theme(snapshot: StatusSnapshot) -> ThemeName | None:
    """Resolve the chronologically latest active preset course theme from lecture slides."""
    return _latest_course_visual(snapshot)[0]


def course_art_direction(snapshot: StatusSnapshot) -> ArtDirection | None:
    """Resolve the chronologically latest active custom art direction from lecture slides."""
    return _latest_course_visual(snapshot)[1]


def narration_artifact(
    session_id: str,
    steps: Steps,
    *,
    complete: bool,
    pages: Sequence[dict[str, str]] = (),
    deleted_pages: Sequence[str] = (),
    page_digests: dict[str, str] | None = None,
    heard_pages: Sequence[str] = (),
    theme: ThemeName | None = None,
    art_direction: ArtDirection | None = None,
) -> Artifact:
    part = Part(media_type="application/json")
    ParseDict(
        {
            "narrationId": uuid5(NAMESPACE_URL, f"interax:narration:{session_id}").urn,
            "htmlId": uuid5(NAMESPACE_URL, f"interax:html:{session_id}:{PRESENTATION}").urn,
            "steps": steps,
            "complete": complete,
            "pages": list(pages),
            **({"pageDigests": page_digests} if page_digests else {}),
            **({"deletedPageIds": list(deleted_pages)} if deleted_pages else {}),
            **({"heardPageIds": list(heard_pages)} if heard_pages else {}),
            **({"courseTheme": theme} if theme is not None else {}),
            **(
                {"courseArtDirection": art_direction.model_dump(mode="json")}
                if art_direction is not None
                else {}
            ),
        },
        part.data,
    )
    return Artifact(artifact_id=ARTIFACT_ID, name="讲述", extensions=[EXTENSION], parts=[part])
