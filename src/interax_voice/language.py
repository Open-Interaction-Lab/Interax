"""Conversation language is fixed when the browser connects."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LanguagePreferences:
    language: Literal["en", "zh"] = "en"

    @property
    def instruction(self) -> str:
        name = {"en": "English", "zh": "Chinese"}[self.language]
        return (
            f"The conversation is locked to {name} for this session. "
            "Use it for every reply, clarification, error and progress report. "
            "An explicit request for another artifact language applies only to that artifact."
        )
