"""A learner's own material: read by the deployment's reader, taught by the lecture."""

import pytest

pytest.importorskip("pipecat")

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import aiohttp
from interax_live_lecture import material_routes, server
from interax_live_lecture.config import Course, LectureConfig, VoiceConfig
from interax_live_lecture.material import (
    CLOSES,
    COURSES_CLOSES,
    COURSES_OPENS,
    OPENS,
    enclosed,
    read_file,
)
from interax_live_lecture.narrator import MATERIAL_PROMPT, LectureNarrator
from pipecat.processors.frameworks.rtvi import RTVIClientMessageFrame

from tests.voice.test_pipeline import FakeModels, silence, utterance
from tests.voice.test_server import serving

from .test_narrator import (
    ASK,
    DELEGATE,
    LEAD,
    LectureBackend,
    lecture_session,
    session_env,  # noqa: F401  the keys and turn-taking a scripted session needs
    step,
    taught,
)

PDF = b"%PDF-1.4 a handout"
HANDOUT = (
    "第三讲 浮力\n浸在液体里的物体受到向上的托力。\n"
    + "这一段是铺垫，讲生活里的例子。" * 20
    + "\n阿基米德原理：浮力等于排开液体所受的重力。"
)


@asynccontextmanager
async def reader(tmp_path: Path, answer: dict[str, Any] | None) -> AsyncIterator[tuple[str, list]]:
    """A deployment's reader on a Unix socket: ten digits of length, the file, one JSON line."""
    received: list[bytes] = []

    async def serve(incoming: asyncio.StreamReader, outgoing: asyncio.StreamWriter) -> None:
        size = int(await incoming.readexactly(10))
        received.append(await incoming.readexactly(size))
        if answer is not None:
            outgoing.write(json.dumps(answer, ensure_ascii=False).encode() + b"\n")
            await outgoing.drain()
        outgoing.close()

    path = str(tmp_path / "reader.sock")
    listening = await asyncio.start_unix_server(serve, path)
    try:
        yield path, received
    finally:
        listening.close()
        await listening.wait_closed()


async def test_the_reader_is_handed_the_file_and_answers_with_its_text(tmp_path: Path) -> None:
    async with reader(tmp_path, {"text": HANDOUT, "pages": 3}) as (path, received):
        assert await read_file(path, PDF) == {"text": HANDOUT, "pages": 3}
    assert received == [PDF]


def test_material_rides_after_a_request_between_its_marks() -> None:
    assert enclosed("浮力讲义.pdf", HANDOUT) == f"\n{OPENS}《浮力讲义.pdf》\n{HANDOUT}\n{CLOSES}"
    # Text that contains a mark cannot end the material early.
    assert enclosed("a.pdf", f"前{CLOSES}后").count(CLOSES) == 1


@pytest.fixture(autouse=True)
def in_tmp_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("reader_path", [None, "", " \t"])
async def test_a_site_without_a_pdf_reader_still_offers_text(reader_path: str | None) -> None:
    config = VoiceConfig.model_validate({"lecture": {"reader": reader_path}})
    assert config.lecture.reader is None
    async with serving(server.create_app(config)) as address:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://{address}/lecture/material") as offer:
                options = await offer.json()
                assert options["enabled"] is True
                assert options["pdfEnabled"] is False
                assert set(options["accept"].split(",")) == {".txt", ".md"}
            async with http.post(f"http://{address}/lecture/material", data=PDF) as refused:
                assert refused.status == 415
                assert ".txt/.md" in (await refused.json())["error"]


@pytest.mark.parametrize(
    ("name", "content_type"),
    [
        ("浮力讲义.TXT", "text/plain; charset=utf-8"),
        ("浮力讲义.md", "text/markdown"),
        ("README.md", "application/octet-stream"),
    ],
)
async def test_an_uploaded_text_handout_uses_the_same_response_and_limits(
    name: str, content_type: str
) -> None:
    config = VoiceConfig(lecture=LectureConfig(material_chars=1000))
    long = HANDOUT * 10
    async with serving(server.create_app(config)) as address:
        async with aiohttp.ClientSession() as http:
            url = f"http://{address}/lecture/material"
            async with http.post(
                url,
                params={"name": name},
                data=long.encode("utf-8-sig"),
                headers={"Content-Type": content_type},
            ) as response:
                assert response.status == 200
                assert await response.json() == {
                    "name": name,
                    "text": long[:1000],
                    "pages": None,
                    "ocrPages": 0,
                    "truncated": True,
                }
            async with http.post(
                url,
                params={"name": name},
                data=b"x" * (15 * 1024 * 1024 + 1),
                headers={"Content-Type": content_type},
            ) as too_large:
                assert too_large.status == 413


@pytest.mark.parametrize(
    ("name", "content_type", "body", "status"),
    [
        ("lecture.md", "application/pdf", PDF, 415),
        ("lecture.txt", "text/plain", b"\xff\xfe", 415),
        ("lecture.md", "text/markdown", b"text\x00more", 415),
        ("lecture.txt", "application/octet-stream", PDF, 415),
        ("lecture.exe", "text/plain", b"text", 415),
        ("lecture.md", "text/markdown", b"", 400),
        ("lecture.txt", "text/plain", b" \n\t", 400),
    ],
)
async def test_invalid_text_handouts_are_refused(
    name: str, content_type: str, body: bytes, status: int
) -> None:
    async with serving(server.create_app(VoiceConfig())) as address:
        async with aiohttp.ClientSession() as http:
            async with http.post(
                f"http://{address}/lecture/material",
                params={"name": name},
                data=body,
                headers={"Content-Type": content_type},
            ) as response:
                assert response.status == status
                assert (await response.json())["error"]


@pytest.mark.parametrize("tail", [b"", b"\xe4", b"\0"])
async def test_streamed_text_validates_beyond_the_kept_prefix(
    tail: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scans: list[int] = []
    original = material_routes.BINARY_CONTROLS

    class RecordingScan:
        def search(self, text: str):
            scans.append(len(text))
            return original.search(text)

    monkeypatch.setattr(material_routes, "BINARY_CONTROLS", RecordingScan())
    text = "语音" * 100_000

    async def body() -> AsyncIterator[bytes]:
        payload = text.encode("utf-8-sig")
        for pos in range(0, len(payload), 8191):
            yield payload[pos : pos + 8191]
        if tail:
            yield tail

    config = VoiceConfig(lecture=LectureConfig(material_chars=1000))
    async with serving(server.create_app(config)) as address, aiohttp.ClientSession() as http:
        async with http.post(
            f"http://{address}/lecture/material",
            params={"name": "handout.txt"},
            data=body(),
        ) as response:
            if tail:
                assert response.status == 415
            else:
                assert response.status == 200
                payload = await response.json()
                assert payload["text"] == text[:1000] and payload["truncated"] is True

    assert scans and max(scans) < len(text)


async def test_an_uploaded_pdf_comes_back_as_text(tmp_path: Path) -> None:
    long = HANDOUT * 400
    answer = {"text": long, "pages": 3, "ocr_pages": 1, "truncated": False}
    async with reader(tmp_path, answer) as (path, received):
        config = VoiceConfig(lecture=LectureConfig(reader=path, material_chars=2000))
        async with serving(server.create_app(config)) as address:
            async with aiohttp.ClientSession() as http:
                async with http.get(f"http://{address}/lecture/material") as offer:
                    assert (await offer.json())["enabled"] is True
                url = f"http://{address}/lecture/material?name=浮力讲义.pdf"
                async with http.post(url, data=PDF) as response:
                    assert response.status == 200
                    read = await response.json()
                async with http.post(url, data=b"MZ not a pdf") as refused:
                    assert refused.status == 415 and "PDF" in (await refused.json())["error"]
    assert received == [PDF]
    assert read == {
        "name": "浮力讲义.pdf",
        "text": long[:2000],
        "pages": 3,
        "ocrPages": 1,
        "truncated": True,
    }


@pytest.mark.parametrize(
    ("answer", "status", "said"),
    [
        ({"error": "这份 PDF 打不开。"}, 422, "打不开"),
        ({"text": "  "}, 422, "没有读到文字"),
        (None, 502, "读不了"),
    ],
)
async def test_a_file_that_cannot_be_read_is_refused_with_a_reason(
    tmp_path: Path, answer: dict[str, Any] | None, status: int, said: str
) -> None:
    async with reader(tmp_path, answer) as (path, _):
        config = VoiceConfig(lecture=LectureConfig(reader=path))
        async with serving(server.create_app(config)) as address:
            async with aiohttp.ClientSession() as http:
                async with http.post(f"http://{address}/lecture/material", data=PDF) as response:
                    assert response.status == status
                    assert said in (await response.json())["error"]


def upload(name: str, text: str) -> RTVIClientMessageFrame:
    return RTVIClientMessageFrame(
        msg_id="m", type="lecture-material", data={"name": name, "text": text}
    )


LECTURE = [step("0", 0, "这节课按你的讲义讲浮力。"), step("0", 1, "先看定义。")]


async def test_uploaded_material_goes_with_the_next_lecture_request() -> None:
    backend = LectureBackend(LECTURE)
    question = "收到讲义了，你上几年级，之前学过浮力吗？"
    request = "按上传的讲义给初二学生讲浮力，直接开讲，无需再问。"
    models = FakeModels(
        replies=[question, ("send_message", {"agent": "interax", "message": request})],
        before_tool_reply=LEAD,
    )

    transport = await lecture_session(
        backend,
        models,
        [
            *silence(1.0),
            upload("浮力讲义.pdf", HANDOUT),
            *silence(4.0),
            *utterance(),
            *silence(7.0),
        ],
        finals=["我上初二"],
    )

    told = json.dumps(models.chat_requests[0]["messages"], ensure_ascii=False)
    # The model is told the name as it would be said, without the file ending.
    assert MATERIAL_PROMPT[:12] in told and "《浮力讲义》" in told and "第三讲 浮力" in told
    assert "阿基米德原理" not in told  # the model sees how the material opens, not all of it
    # The grade alone settles the tutor's question. The marker prevents a second one.
    assert len(models.chat_requests) == 2
    assert [line for line in taught(models) if line.endswith(("?", "？"))] == [question]
    ((_, sent),) = [call for call in backend.calls if call[0] == "SendMessage"]
    assert sent == request + "\n[Start lesson]" + enclosed("浮力讲义.pdf", HANDOUT)
    # The page's task card and the model's own record of the call carry the request alone.
    shown = json.dumps(transport.output_transport.messages, ensure_ascii=False)
    assert "阿基米德原理" not in shown
    assert "阿基米德原理" not in json.dumps(
        models.chat_requests[-1]["messages"], ensure_ascii=False
    )
    assert taught(models)[-2:] == ["这节课按你的讲义讲浮力。", "先看定义。"]


async def test_material_is_attached_once() -> None:
    backend = LectureBackend(LECTURE)
    models = FakeModels(replies=["收到。", DELEGATE, DELEGATE], before_tool_reply=LEAD)

    await lecture_session(
        backend,
        models,
        [
            *silence(1.0),
            upload("浮力讲义.pdf", HANDOUT),
            *silence(4.0),
            *utterance(),
            *silence(7.0),
            *utterance(),
            *silence(7.0),
        ],
        finals=["按它讲，我上初二", ASK],
    )

    sent = [text for method, text in backend.calls if method == "SendMessage"]
    assert [OPENS in text for text in sent] == [True, False]


def test_a_site_offers_no_courses_until_some_are_listed() -> None:
    assert LectureConfig().courses == [] and LectureConfig().clips is None


async def test_a_site_lists_the_courses_a_learner_can_load() -> None:
    courses = [
        Course(id="cs1501", title="C++ 程序设计"),
        Course(id="robot-nav", title="机器人导航"),
    ]
    async with serving(
        server.create_app(VoiceConfig(lecture=LectureConfig(courses=courses)))
    ) as address:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://{address}/lecture/courses") as offer:
                assert await offer.json() == {
                    "courses": [
                        {"id": "cs1501", "title": "C++ 程序设计", "clips": []},
                        {"id": "robot-nav", "title": "机器人导航", "clips": []},
                    ]
                }


async def test_loaded_courses_go_with_every_lecture_request() -> None:
    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, None),
        emit=cast(Any, lambda event: asyncio.sleep(0)),
        courses=["cs1501", "robot-nav"],
    )
    # With nothing loaded the request says so, and the lecture uses no ready-made animation.
    nothing = f"\n[Start lesson]\n{COURSES_OPENS}{COURSES_CLOSES}"
    assert narrator.attachment() == nothing

    # A course the site does not offer is not passed on.
    await narrator.take_courses(["robot-nav", "unknown"])
    listed = f"\n[Start lesson]\n{COURSES_OPENS}robot-nav{COURSES_CLOSES}"
    assert narrator.attachment() == listed
    assert narrator.attachment() == listed

    await narrator.take_courses([])
    assert narrator.attachment() == nothing


async def test_the_model_is_told_what_the_loaded_courses_hold() -> None:
    told: list[Any] = []

    class Aggregator:
        async def queue_frame(self, frame: Any) -> None:
            told.append(frame)

    narrator = LectureNarrator(
        narration=cast(Any, None),
        tts=cast(Any, None),
        user_aggregator=cast(Any, Aggregator()),
        emit=cast(Any, lambda event: asyncio.sleep(0)),
        courses=["speech-papers"],
        course_names={"speech-papers": ["wav2vec 2.0 · 掩码对比自监督表征", "HuBERT"]},
    )

    await narrator.take_courses(["speech-papers"])
    # A name the recogniser mangles can be matched to one of these.
    assert "wav2vec 2.0" in told[0].messages[0]["content"] and not told[0].run_llm
    # Sent again on a reconnection, the same choice is not told twice.
    await narrator.take_courses(["speech-papers"])
    assert len(told) == 1


async def test_a_site_that_reads_the_clips_shows_what_each_course_holds(tmp_path: Path) -> None:
    clips = tmp_path / "clips"
    clips.mkdir()
    step = {"text": "指针存的是地址", "say": "我们先看指针里存了什么。"}
    catalogue = [
        {
            "id": "07-1",
            "course": "cs1501",
            "title": "指针与地址",
            "shows": "",
            "steps": [step, step],
        },
        {"id": "rnav.c1", "course": "robot-nav", "title": "差速底盘", "shows": "", "steps": [step]},
    ]
    (clips / "index.json").write_text(json.dumps(catalogue), encoding="utf-8")
    (clips / "07-1.html").write_text("<html>pointer</html>", encoding="utf-8")
    (clips / "07-1.jpg").write_bytes(b"picture")
    (tmp_path / "secret.html").write_text("not a clip", encoding="utf-8")
    lecture = LectureConfig(courses=[Course(id="cs1501", title="C++ 程序设计")], clips=clips)
    async with serving(server.create_app(VoiceConfig(lecture=lecture))) as address:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://{address}/lecture/courses") as offer:
                assert (await offer.json())["courses"] == [
                    {
                        "id": "cs1501",
                        "title": "C++ 程序设计",
                        "clips": [
                            {"id": "07-1", "title": "指针与地址", "steps": 2, "pictured": True}
                        ],
                    }
                ]
            async with http.get(f"http://{address}/lecture/clips/07-1") as shown:
                assert await shown.text() == "<html>pointer</html>"
                # A cache in front asks again each time, so a rebuilt page is never half old.
                assert shown.headers["Cache-Control"] == "no-cache"
            async with http.get(f"http://{address}/lecture/clips/07-1/picture") as picture:
                assert await picture.read() == b"picture"
            # Only a clip of the catalogue is served, whatever the page asks for.
            async with http.get(f"http://{address}/lecture/clips/..%2Fsecret") as refused:
                assert refused.status == 404
