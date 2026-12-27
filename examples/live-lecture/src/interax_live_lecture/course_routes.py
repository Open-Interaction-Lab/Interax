"""The courses and reviewed animations available in each lecture language."""

from fastapi import APIRouter
from fastapi.responses import FileResponse, JSONResponse, Response

from interax_live_lecture.config import LectureConfig
from interax_live_lecture.course_catalog import CourseCatalogue, MaterialLanguage


def course_router(config: LectureConfig) -> APIRouter:
    router = APIRouter()
    materials = CourseCatalogue(config.clips)

    @router.get("/lecture/courses")
    async def lecture_courses(language: MaterialLanguage = "en") -> JSONResponse:
        folder = materials.directory(language)
        return JSONResponse(
            {
                "courses": [
                    {
                        **course.model_dump(),
                        "title": materials.title(course.id, course.title, language),
                        "clips": [
                            {
                                "id": clip.id,
                                "title": clip.title,
                                "steps": len(clip.steps),
                                "pictured": folder is not None
                                and (folder / f"{clip.id}.jpg").is_file(),
                            }
                            for clip in materials.clips(language)
                            if clip.course == course.id
                        ],
                    }
                    for course in config.courses
                ]
            }
        )

    @router.get("/lecture/clips/{clip_id}")
    async def lecture_clip(clip_id: str, language: MaterialLanguage = "en") -> Response:
        folder = materials.directory(language)
        if folder is None or clip_id not in {clip.id for clip in materials.clips(language)}:
            return Response(status_code=404)
        path = folder / f"{clip_id}.html"
        if not path.is_file():
            return Response(status_code=404)
        return FileResponse(path, media_type="text/html")

    @router.get("/lecture/clips/{clip_id}/picture")
    async def lecture_clip_picture(clip_id: str, language: MaterialLanguage = "en") -> Response:
        folder = materials.directory(language)
        if folder is None or clip_id not in {clip.id for clip in materials.clips(language)}:
            return Response(status_code=404)
        path = folder / f"{clip_id}.jpg"
        if not path.is_file():
            return Response(status_code=404)
        return FileResponse(
            path,
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    return router
