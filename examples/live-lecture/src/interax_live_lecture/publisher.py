"""Publish lecture scripts after their corresponding HTML page artifacts."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from typing import cast

from a2a.types import Artifact

from a2a_adapters.artifacts import active_revision, content_projection
from a2a_adapters.extensions import PublicationContext
from interax_live_lecture.artifacts import (
    ARTIFACT_ID,
    EXTENSION,
    PRESENTATION,
    Steps,
    course_art_direction,
    course_theme,
    narration_artifact,
    narration_steps,
    page_keys,
    page_narration,
    page_views,
    waiting_requests,
)
from interax_live_lecture.opening import OPENING_EXAMPLES, starts_with_marker
from interax_work.status_view import StatusSnapshot


@dataclass
class NarrationBaseline:
    heard: dict[str, tuple[str, ...]]
    deleted: set[str]
    awaiting_revision: bool = False
    prior_pages: dict[str, tuple[str, ...]] = field(default_factory=dict)


class NarrationPublisher:
    uri = EXTENSION
    description = "Ordered narration steps for pages, each tied to a page step"
    media_type = "application/json"

    def initialize(
        self, snapshot: StatusSnapshot, context: PublicationContext | None = None
    ) -> NarrationBaseline:
        deleted = self.deleted_pages(snapshot)
        if context is not None and self._includes_existing_pages(context):
            awaiting_revision = context.metadata.get("preparation") is not True and any(
                page.artifact_id == PRESENTATION and page.ready_content is not None
                for page in content_projection(snapshot, "").pages.values()
            )
            prior_pages = page_keys(page_narration(snapshot)) if awaiting_revision else {}
            return NarrationBaseline({}, deleted, awaiting_revision, prior_pages)
        return NarrationBaseline(page_keys(page_narration(snapshot)), deleted)

    def followup_baseline(
        self, snapshot: StatusSnapshot, context: PublicationContext
    ) -> NarrationBaseline | None:
        if not self._includes_existing_pages(context):
            return None
        return NarrationBaseline(
            {},
            self.deleted_pages(snapshot),
            awaiting_revision=True,
            prior_pages=page_keys(page_narration(snapshot)),
        )

    def existing_content(self, context: PublicationContext) -> frozenset[str]:
        return frozenset({PRESENTATION}) if self._includes_existing_pages(context) else frozenset()

    @staticmethod
    def _includes_existing_pages(context: PublicationContext) -> bool:
        return context.metadata.get("preparation") is True or (
            context.metadata.get("narration_incremental") is not True
            and not context.had_non_preparation
        )

    @staticmethod
    def deleted_pages(snapshot: StatusSnapshot) -> set[str]:
        return {str(page.pageid) for page in snapshot.renderboard.pages if page.status == "deleted"}

    @staticmethod
    def _ready_revision_prefix(
        snapshot: StatusSnapshot,
        pages: Sequence[tuple[str, Steps | None]],
        latest_request: str | None,
    ) -> list[tuple[str, Steps | None]]:
        """Return the contiguous prefix from page 1 already finalized by the active revision.

        Untouched pre-revision pages remain held until the revision either confirms/rewrites them
        or completes, preventing stale openings from speaking before an in-flight rewrite lands.
        """
        if latest_request is None:
            return []
        inflight_slide_pages = {
            str(plan.pageid)
            for plan in snapshot.plan_items
            if plan.request_id == latest_request
            and plan.kind == "slide"
            and plan.pageid is not None
            and plan.status in {"pending", "processing"}
        }
        done_plan_ids = {
            plan.id
            for plan in snapshot.plan_items
            if plan.request_id == latest_request and plan.kind == "slide" and plan.status == "done"
        }
        active_slide_plans: dict[str, str] = {}
        for item in snapshot.items:
            if item.deleted or item.pageid is None:
                continue
            if not (item.id == "slide" or item.id.endswith(":slide")):
                continue
            rev = active_revision(item)
            if (
                rev is not None
                and rev.plan_item_id is not None
                and (rev.request_id is None or rev.request_id == latest_request)
            ):
                active_slide_plans[str(item.pageid)] = rev.plan_item_id

        prefix: list[tuple[str, Steps | None]] = []
        for page_id, written in pages:
            if written is None or page_id in inflight_slide_pages:
                break
            confirmed = (
                any(step.get("requestId") == latest_request for step in written)
                or active_slide_plans.get(page_id) in done_plan_ids
            )
            if not confirmed:
                break
            prefix.append((page_id, written))
        return prefix

    @staticmethod
    def _confirmed_completed_pages(
        snapshot: StatusSnapshot,
        pages: Sequence[tuple[str, Steps | None]],
        initial: NarrationBaseline,
        latest_request: str | None,
    ) -> tuple[list[tuple[str, Steps | None]], bool]:
        """Return completed pages whose active revision belongs to the revision or prior baseline.

        Returns ``(filtered_pages, dropped_stale)`` so a foreign/pre-revision overwrite of a page
        targeted by ``latest_request`` (or mutated outside ``latest_request``) cannot leak as the
        formal page even after ``latest_request`` reaches ``completed``.
        """
        if latest_request is None:
            return list(pages), False
        latest_slide_pages = {
            str(plan.pageid)
            for plan in snapshot.plan_items
            if plan.request_id == latest_request
            and plan.kind == "slide"
            and plan.pageid is not None
        }
        done_plan_ids = {
            plan.id
            for plan in snapshot.plan_items
            if plan.request_id == latest_request and plan.kind == "slide" and plan.status == "done"
        }
        active_slide_plans: dict[str, str] = {}
        active_slide_requests: dict[str, str | None] = {}
        for item in snapshot.items:
            if item.deleted or item.pageid is None:
                continue
            if not (item.id == "slide" or item.id.endswith(":slide")):
                continue
            rev = active_revision(item)
            if rev is not None:
                active_slide_requests[str(item.pageid)] = rev.request_id
                if rev.plan_item_id is not None and (
                    rev.request_id is None or rev.request_id == latest_request
                ):
                    active_slide_plans[str(item.pageid)] = rev.plan_item_id

        filtered: list[tuple[str, Steps | None]] = []
        dropped_stale = False
        for page_id, written in pages:
            if written is None:
                filtered.append((page_id, None))
                continue
            step_req_ids = {
                req_id
                for step in written
                if isinstance((req_id := step.get("requestId")), str) and req_id
            }
            owned_by_latest = (
                latest_request in step_req_ids or active_slide_plans.get(page_id) in done_plan_ids
            )
            untouched_baseline = (
                page_id not in latest_slide_pages
                and page_id in initial.prior_pages
                and tuple(step["id"] for step in written) == initial.prior_pages[page_id]
            )
            active_req = active_slide_requests.get(page_id)
            explicit_foreign = (active_req is not None and active_req != latest_request) or (
                bool(step_req_ids) and latest_request not in step_req_ids
            )
            if (
                not owned_by_latest
                and not untouched_baseline
                and (explicit_foreign or page_id in latest_slide_pages)
            ):
                filtered.append((page_id, None))
                dropped_stale = True
            else:
                filtered.append((page_id, written))
        return filtered, dropped_stale

    def project(
        self,
        snapshot: StatusSnapshot,
        baseline: object,
        *,
        session_id: str,
        requests: Sequence[str],
        complete: bool,
        published: frozenset[str],
    ) -> Sequence[Artifact]:
        if PRESENTATION not in published:
            return ()
        initial = cast(NarrationBaseline, baseline)
        deleted = self.deleted_pages(snapshot)
        private = {
            request.request_id
            for request in snapshot.requests
            if starts_with_marker(request.input, OPENING_EXAMPLES)
        }
        if requests and requests[-1] in private:
            return ()
        all_pages = [
            (page, written)
            for page, written in page_narration(snapshot)
            if not written or written[0]["requestId"] not in private
        ]
        latest_request = requests[-1] if requests else None
        latest_completed = bool(
            complete
            and latest_request is not None
            and any(
                request.request_id == latest_request and request.state == "completed"
                for request in snapshot.requests
            )
        )
        publish_pages = all_pages
        effective_complete = complete
        restrict_views = False
        if initial.awaiting_revision and not latest_completed:
            publish_pages = self._ready_revision_prefix(snapshot, all_pages, latest_request)
            if not publish_pages:
                return (
                    (narration_artifact(session_id, [], complete=False),)
                    if ARTIFACT_ID in published
                    else ()
                )
            effective_complete = False
            restrict_views = True
        elif initial.awaiting_revision:
            publish_pages, dropped_stale = self._confirmed_completed_pages(
                snapshot, all_pages, initial, latest_request
            )
            if dropped_stale:
                effective_complete = False
                restrict_views = True
        steps = narration_steps(
            publish_pages,
            initial.heard,
            complete=complete,
            requests=requests,
            waiting=waiting_requests(snapshot),
        )
        if initial.awaiting_revision:
            # The prepared turns have never been heard. Hand them over in board order.
            order = {page: index for index, (page, _) in enumerate(publish_pages)}
            steps.sort(key=lambda step: order[step["pageId"]])
        if not steps and ARTIFACT_ID not in published and deleted <= initial.deleted:
            return ()
        spoken_pages = {step["pageId"] for step in steps}
        digests = {
            str(page.pageid): sha256(page.html.encode()).hexdigest()
            for page in snapshot.renderboard.pages
            if str(page.pageid) in spoken_pages and page.html
        }
        skipped_heard = sorted(
            page_id
            for page_id, written in publish_pages
            if written is not None
            and initial.heard.get(page_id) == tuple(step["id"] for step in written)
        )
        views = page_views(snapshot)
        if restrict_views or private:
            valid_ids = {page_id for page_id, written in publish_pages if written is not None}
            views = [view for view in views if view["pageId"] in valid_ids]
        return (
            narration_artifact(
                session_id,
                steps,
                complete=effective_complete,
                pages=views,
                page_digests=digests,
                deleted_pages=sorted(deleted),
                heard_pages=skipped_heard,
                theme=course_theme(snapshot),
                art_direction=course_art_direction(snapshot),
            ),
        )
