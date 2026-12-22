"""Create the Live Lecture voice application."""

from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

from fastapi import FastAPI, Request, Response

from interax_live_lecture.application import lecture_application
from interax_live_lecture.config import VoiceConfig
from interax_live_lecture.course_routes import course_router
from interax_live_lecture.material_routes import material_router
from interax_voice.application import VoiceApplication
from interax_voice.config import VoiceConfig as FrameworkVoiceConfig
from interax_voice.server import create_app as create_voice_app


def create_app(config: FrameworkVoiceConfig) -> FastAPI:
    config = VoiceConfig.model_validate(config.model_dump())

    def application(query: Mapping[str, str]) -> VoiceApplication:
        lecture = type(config.lecture).model_validate(
            {**config.lecture.model_dump(), "rejoin": query.get("rejoin", config.lecture.rejoin)}
        )
        return lecture_application(lecture)

    app = create_voice_app(
        config,
        routers=[material_router(config.lecture), course_router(config.lecture)],
        application=application,
        web_dist=Path(__file__).parent / "web" / "dist",
        conversation_state_aliases={"lecture": "live-lecture"},
    )

    # The page's files keep their names from one build to the next. Without this
    # a CDN in front kept the old stylesheet for four hours beside the new page and script.
    @app.middleware("http")
    async def revalidated(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-cache")
        return response

    return app
