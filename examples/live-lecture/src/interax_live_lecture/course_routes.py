"""The courses a learner can load, and the ready-made animations each of them holds."""

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, TypeAdapter

from interax_live_lecture.config import LectureConfig


class CatalogueClip(BaseModel):
    """What this server reads of a clip in the lecture Skill's catalogue."""

    id: str
    title: str
    course: str = ""
    steps: list[dict[str, str]]


def course_router(config: LectureConfig) -> APIRouter:
    router = APIRouter()
    # The catalogue is read once. A clip is served by its id in the catalogue,
    # never by a path the page names, so nothing outside the folder can be asked for.
    clips_folder = config.clips
    catalogue = (
        TypeAdapter(list[CatalogueClip]).validate_json((clips_folder / "index.json").read_bytes())
        if clips_folder is not None
        else []
    )
    clip_ids = {clip.id for clip in catalogue}
    # A clip may come with a small picture of itself, <id>.jpg beside its page.
    pictured = {
        clip.id
        for clip in catalogue
        if clips_folder is not None and (clips_folder / f"{clip.id}.jpg").is_file()
    }

    @router.get("/lecture/courses")
    async def courses() -> JSONResponse:
        """The courses a learner can load for the lectures of a session, each with the
        animations it has when this server can show them."""
        return JSONResponse(
            {
                "courses": [
                    {
                        **course.model_dump(),
                        "clips": [
                            {
                                "id": clip.id,
                                "title": clip.title,
                                "steps": len(clip.steps),
                                "pictured": clip.id in pictured,
                            }
                            for clip in catalogue
                            if clip.course == course.id
                        ],
                    }
                    for course in config.courses
                ]
            }
        )

    @router.get("/lecture/clips/{clip_id}")
    async def clip(clip_id: str) -> Response:
        """One ready-made animation as a page of its own, with its own play controls."""
        if clips_folder is None or clip_id not in clip_ids:
            return Response(status_code=404)
        else:
            return FileResponse(clips_folder / f"{clip_id}.html", media_type="text/html")

    @router.get("/lecture/clips/{clip_id}/picture")
    async def clip_picture(clip_id: str) -> Response:
        """The small picture of an animation, for a list of them."""
        if clips_folder is None or clip_id not in pictured:
            return Response(status_code=404)
        else:
            # A list shows dozens of these at once, and a clip's picture does not change.
            return FileResponse(
                clips_folder / f"{clip_id}.jpg",
                media_type="image/jpeg",
                headers={"Cache-Control": "public, max-age=86400"},
            )

    return router
