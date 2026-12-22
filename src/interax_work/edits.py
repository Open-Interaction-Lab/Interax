"""Exact text edits shared by workspace tools and immutable Renderboard revisions."""

from __future__ import annotations

import hashlib

from pydantic import Field

from .plans import Contract


class TextEdit(Contract):
    old: str = Field(min_length=1)
    new: str


class TextPatch(Contract):
    edits: tuple[TextEdit, ...] = Field(min_length=1)

    def apply(self, source: str, *, expected_sha256: str | None = None) -> str:
        if expected_sha256 is not None:
            actual = hashlib.sha256(source.encode("utf-8")).hexdigest()
            if actual != expected_sha256:
                raise ValueError("Edit conflict: source changed since inspection")
        result = source
        for edit in self.edits:
            occurrences = result.count(edit.old)
            if occurrences != 1:
                raise ValueError(f"Exact edit requires one matching span; found {occurrences}")
            result = result.replace(edit.old, edit.new, 1)
        return result
