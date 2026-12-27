"""Reviewed lecture materials, selected per request without shared language state."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter

MaterialLanguage = Literal["en", "zh"]


class CatalogueClip(BaseModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$")
    title: str
    course: str = ""
    steps: list[dict[str, str]]


class CourseCatalogue:
    def __init__(self, folder: Path | None) -> None:
        self.folder = folder
        self.catalogues: dict[str, list[CatalogueClip]] = {}
        self.course_titles: dict[str, dict[str, str]] = {}
        if folder is None:
            return
        for language, directory in (("zh", folder), ("en", folder / "en")):
            index = directory / "index.json"
            if index.is_file():
                self.catalogues[language] = TypeAdapter(list[CatalogueClip]).validate_json(
                    index.read_bytes()
                )
            titles = directory / "courses.json"
            if titles.is_file():
                self.course_titles[language] = TypeAdapter(dict[str, str]).validate_json(
                    titles.read_bytes()
                )

    def directory(self, language: str) -> Path | None:
        if self.folder is None:
            return None
        # Existing deployments can supply their own monolingual material directories.
        return (
            self.folder / "en"
            if language.split("-")[0] == "en" and "en" in self.catalogues
            else self.folder
        )

    def clips(self, language: str) -> list[CatalogueClip]:
        return self.catalogues.get(language.split("-")[0], self.catalogues.get("zh", []))

    def title(self, course_id: str, original: str, language: str) -> str:
        return self.course_titles.get(language.split("-")[0], {}).get(course_id, original)
