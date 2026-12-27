"""Course previews resolve titles and files from the requested lecture language."""

import asyncio
from pathlib import Path

import pytest

pytest.importorskip("pipecat")

import httpx
from fastapi import FastAPI
from interax_live_lecture.config import Course, LectureConfig
from interax_live_lecture.course_catalog import CourseCatalogue
from interax_live_lecture.course_routes import course_router

CLIPS = Path(__file__).resolve().parents[1] / "skills" / "live-lecture" / "clips"


def test_catalogue_selects_english_and_chinese_materials() -> None:
    catalogue = CourseCatalogue(CLIPS)
    assert len(catalogue.clips("en")) == len(catalogue.clips("zh")) == 63
    assert catalogue.title("cs1501", "cs1501", "en") == "C++ Programming"
    assert catalogue.title("cs1501", "C++ 程序设计", "zh") == "C++ 程序设计"
    assert catalogue.directory("en") == CLIPS / "en"
    assert catalogue.directory("zh") == CLIPS


async def test_course_routes_return_matching_language_and_clip() -> None:
    app = FastAPI()
    app.include_router(
        course_router(
            LectureConfig(
                clips=CLIPS,
                courses=[Course(id="cs1501", title="C++ 程序设计")],
            )
        )
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        english, chinese = await asyncio.gather(
            client.get("/lecture/courses?language=en"),
            client.get("/lecture/courses?language=zh"),
        )
        assert english.json()["courses"][0]["title"] == "C++ Programming"
        assert chinese.json()["courses"][0]["title"] == "C++ 程序设计"
        assert len(english.json()["courses"][0]["clips"]) == 63
        assert (
            "Compilation and Execution Pipeline"
            in (await client.get("/lecture/clips/01-1?language=en")).text
        )
        assert "编译与运行流程" in (await client.get("/lecture/clips/01-1?language=zh")).text
        assert (await client.get("/lecture/clips/01-1?language=../")).status_code == 422
