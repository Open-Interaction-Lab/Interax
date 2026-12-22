"""Local reference data and notices consumed by the voice turn scheduler."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ModelNotice:
    """One local handling request with a stable identity for acknowledgment."""

    identity: str
    data: dict[str, Any]


@dataclass(frozen=True)
class LocalWork:
    """A replaceable reference block and the currently actionable notices."""

    reference: str = ""
    notices: list[ModelNotice] = field(default_factory=list)
