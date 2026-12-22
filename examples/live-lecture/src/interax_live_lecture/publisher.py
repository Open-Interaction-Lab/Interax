"""Publish lecture scripts after their corresponding HTML page artifacts."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import cast

from a2a.types import Artifact

from a2a_adapters.artifacts import content_projection
from a2a_adapters.extensions import PublicationContext
from interax_live_lecture.artifacts import (
    ARTIFACT_ID,
    EXTENSION,
    PRESENTATION,
    narration_artifact,
    narration_steps,
    page_keys,
    page_narration,
    page_views,
    waiting_requests,
)
from interax_work.status_view import StatusSnapshot


@dataclass
class NarrationBaseline:
    heard: dict[str, tuple[str, ...]]
    deleted: set[str]
    awaiting_revision: bool = False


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
            return NarrationBaseline({}, deleted, awaiting_revision)
        return NarrationBaseline(page_keys(page_narration(snapshot)), deleted)

    def followup_baseline(
        self, snapshot: StatusSnapshot, context: PublicationContext
    ) -> NarrationBaseline | None:
        if not self._includes_existing_pages(context):
            return None
        return NarrationBaseline({}, self.deleted_pages(snapshot), awaiting_revision=True)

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
        if initial.awaiting_revision and not (
            complete
            and requests
            and any(
                request.request_id == requests[-1] and request.state == "completed"
                for request in snapshot.requests
            )
        ):
            # A follow-up can revise pages whose scripts were already visible to subscribers.
            return (
                (narration_artifact(session_id, [], complete=False, pages=[], deleted_pages=[]),)
                if ARTIFACT_ID in published
                else ()
            )
        steps = narration_steps(
            page_narration(snapshot),
            initial.heard,
            complete=complete,
            requests=requests,
            waiting=waiting_requests(snapshot),
        )
        if not steps and ARTIFACT_ID not in published and deleted <= initial.deleted:
            return ()
        return (
            narration_artifact(
                session_id,
                steps,
                complete=complete,
                pages=page_views(snapshot),
                deleted_pages=sorted(deleted),
            ),
        )
