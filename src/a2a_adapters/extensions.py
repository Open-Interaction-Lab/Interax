"""Application-defined artifact projections for the A2A adapter."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from inspect import signature
from typing import Any, Protocol, cast, runtime_checkable

from a2a.types import Artifact

from interax_work.status_view import StatusSnapshot


@dataclass(frozen=True)
class PublicationContext:
    metadata: Mapping[str, Any] = field(default_factory=dict[str, Any])
    had_non_preparation: bool = False


class ArtifactPublisher(Protocol):
    uri: str
    description: str
    media_type: str

    def initialize(self, snapshot: StatusSnapshot) -> object: ...

    def project(
        self,
        snapshot: StatusSnapshot,
        baseline: object,
        *,
        session_id: str,
        requests: Sequence[str],
        complete: bool,
        published: frozenset[str],
    ) -> Sequence[Artifact]: ...


class ContextualArtifactPublisher(ArtifactPublisher, Protocol):
    def initialize(
        self, snapshot: StatusSnapshot, context: PublicationContext | None = None
    ) -> object: ...


@runtime_checkable
class ExistingContentPublisher(Protocol):
    def existing_content(self, context: PublicationContext) -> frozenset[str]:
        """Return content artifact IDs the new Task needs from its starting snapshot."""
        ...


@runtime_checkable
class FollowupArtifactPublisher(Protocol):
    def followup_baseline(
        self, snapshot: StatusSnapshot, context: PublicationContext
    ) -> object | None:
        """Return a new baseline to project immediately after an accepted follow-up."""
        ...


def initialize_publication(
    publisher: ArtifactPublisher, snapshot: StatusSnapshot, context: PublicationContext
) -> object:
    """Support publishers implementing the original snapshot-only signature."""
    try:
        signature(publisher.initialize).bind(snapshot, context=context)
    except (TypeError, ValueError):
        return publisher.initialize(snapshot)
    return cast(ContextualArtifactPublisher, publisher).initialize(snapshot, context=context)
