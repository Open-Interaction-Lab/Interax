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
from interax_work.status_view import StatusSnapshot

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


def page_narration(snapshot: StatusSnapshot) -> list[tuple[str, Steps | None]]:
    """Every page that has Items, in display order, with its steps.

    ``None`` marks a page whose Items exist but none carries a script yet: its narration may
    still be on the way, so a publisher holds later pages back while the request is running.
    """
    pages: list[tuple[str, Steps | None]] = []
    for page in sorted(snapshot.renderboard.pages, key=lambda p: (p.index, p.pageid)):
        if page.status == "deleted":
            continue
        items = [item for item in snapshot.items if item.pageid == page.pageid and not item.deleted]
        if not items:
            continue
        steps: Steps | None = None
        for item in items:
            revision = active_revision(item)
            if generated_visible(item) and revision is not None and revision.content:
                steps = _steps(
                    str(page.pageid),
                    plain_page_title(page.title) or f"页面 {page.pageid}",
                    revision.content,
                    revision.request_id,
                )
                if steps is not None:
                    break
        pages.append((str(page.pageid), steps))
    return pages


def waiting_requests(snapshot: StatusSnapshot) -> dict[str, str | None]:
    """For every page that has Items, the request that last wrote one of them.

    A page still waiting for its script holds back only the pages of its own request: a page a
    follow-up puts in the middle of the lecture must not take back the pages after it.
    """
    written: dict[str, str | None] = {}
    for item in snapshot.items:
        revision = active_revision(item)
        if item.pageid is not None and not item.deleted and revision is not None:
            written[str(item.pageid)] = revision.request_id
    return written


def page_views(snapshot: StatusSnapshot) -> list[dict[str, str]]:
    """What every page shows: the abstracts of its Items, and the records they were drawn from.

    A frontend whose model speaks with the learner cannot look at the pages. With this it can
    say what is on any of them and knows what the learner is looking at.
    """
    views: list[dict[str, str]] = []
    for page in sorted(snapshot.renderboard.pages, key=lambda p: (p.index, p.pageid)):
        if page.status == "deleted":
            continue
        shown = sorted(
            (
                item
                for item in snapshot.items
                if item.pageid == page.pageid and generated_visible(item)
            ),
            key=lambda item: item.z_index,
        )
        abstracts = [item.abstract for item in shown if item.abstract]
        if abstracts:
            view = {
                "pageId": str(page.pageid),
                "title": plain_page_title(page.title) or f"页面 {page.pageid}",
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


def narration_artifact(
    session_id: str,
    steps: Steps,
    *,
    complete: bool,
    pages: Sequence[dict[str, str]] = (),
    deleted_pages: Sequence[str] = (),
) -> Artifact:
    part = Part(media_type="application/json")
    ParseDict(
        {
            "narrationId": uuid5(NAMESPACE_URL, f"interax:narration:{session_id}").urn,
            "htmlId": uuid5(NAMESPACE_URL, f"interax:html:{session_id}:{PRESENTATION}").urn,
            "steps": steps,
            "complete": complete,
            "pages": list(pages),
            **({"deletedPageIds": list(deleted_pages)} if deleted_pages else {}),
        },
        part.data,
    )
    return Artifact(artifact_id=ARTIFACT_ID, name="讲述", extensions=[EXTENSION], parts=[part])
