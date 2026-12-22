"""Application configuration for narrated lessons and uploaded materials."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from interax_voice.config import VoiceConfig as FrameworkVoiceConfig


class Course(BaseModel):
    """A course the backend has ready-made animations for, as the page lists it."""

    model_config = ConfigDict(extra="forbid")
    # The id the lecture Skill's clips carry in their course field.
    id: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]*$")]
    title: Annotated[str, Field(min_length=1, max_length=60)]


class LectureConfig(BaseModel):
    """Narration a backend writes itself: spoken step by step, in time with its pages."""

    model_config = ConfigDict(extra="forbid")
    # With narration on, a backend that offers the narration extension is asked for it and the
    # model gets the lecture tools and instructions. Other backends are unaffected.
    narration: bool = True
    # While the system is speaking, turn its voice down as soon as the learner is heard, until
    # it is settled whether they are interrupting.
    duck: bool = True
    # A conversation that is continued finds its lecture paused until the learner asks for
    # it. A page whose line was cut reconnects with ?rejoin=playing
    # and the lecture goes on from the step that was being said.
    rejoin: Literal["held", "playing"] = "held"
    # The optional Unix socket that extracts text from uploaded PDFs.
    reader: str | None = None
    # How much of a material's text goes with a lecture request.
    material_chars: Annotated[int, Field(ge=1000, le=16000)] = 12000
    # The courses a learner can load: a lecture is then offered the animations of the loaded
    # courses first. With none loaded, or none listed here, no course comes first.
    courses: list[Course] = []
    # The folder of the lecture Skill's clips (index.json and one page per clip), when this
    # server can read it. The page then lists each course's animations and shows one on a click;
    # without it the courses can only be loaded, not looked into.
    clips: Path | None = None

    @field_validator("reader")
    @classmethod
    def normalize_reader(cls, value: str | None) -> str | None:
        return value if value and value.strip() else None


class VoiceConfig(FrameworkVoiceConfig):
    lecture: LectureConfig = LectureConfig()
