import json

import pytest
from interax_live_lecture.prepared import (
    PREPARATION_REPORT_PREFIX,
    format_prepared_note,
    format_prepared_offer,
    is_usable_prepared_report,
    parse_prepared_report,
    prepared_offer_response,
)


def message(text: str, **payload: str) -> dict[str, str]:
    return {
        "role": "user",
        "content": PREPARATION_REPORT_PREFIX
        + json.dumps(
            {
                "agent": "interax",
                "context_id": "ctx",
                "task_id": "task",
                "text": text,
                "report_id": "report",
                "requested_skill": "live-lecture",
                **payload,
            },
            ensure_ascii=False,
        ),
    }


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("补充课件《做多与做空》已完成，2 页可独立使用", "做多与做空"),
        ("杀猪盘插播补充课件已完成，2 页均可独立使用：①「杀猪盘：一场搭好的戏」", "杀猪盘"),
        (
            "【做多/做空 简短补充】Task d26f 状态 completed，7 页课件与逐字讲稿均已齐备",
            "做多和做空",
        ),
        ("【杀猪盘 简短补充】Task c62c 状态 completed，6 页课件与逐字讲稿均已齐备", "杀猪盘"),
        ("【简短补充】讲稿与图解均已就绪", ""),
        ("本次补充课件《做多与做空》已完成", "做多与做空"),
        ("第一张图解「借券卖出：用球鞋举例」已就绪", "借券卖出"),
        (
            "《这是一条超过十八个字而且还有很长一段描述的标题》已就绪",
            "这是一条超过十八个字而且还有很长一段",
        ),
        ("讲稿与图解均已就绪", ""),
    ],
)
def test_preparation_report_title_and_offer(text: str, title: str) -> None:
    report = parse_prepared_report(message(text))
    assert report is not None
    assert (report.report_id, report.agent, report.context_id, report.task_id) == (
        "report",
        "interax",
        "ctx",
        "task",
    )
    assert report.requested_skill == "live-lecture" and report.text == text
    assert report.title == title
    subject = title or "这部分"
    offer = f"刚才聊的{subject}我整理好板书了，要不要放黑板上讲一下？"
    assert format_prepared_offer(report) == offer


@pytest.mark.parametrize(
    "invalid",
    [
        None,
        {"role": "assistant", "content": PREPARATION_REPORT_PREFIX + "{}"},
        {"role": "user", "content": ["后台准备进展"]},
        {"role": "user", "content": PREPARATION_REPORT_PREFIX + "invalid"},
        {"role": "user", "content": PREPARATION_REPORT_PREFIX + "[]"},
        message(""),
        message("已完成", agent=" "),
        message("已完成", task_id=""),
        message("已完成", context_id=""),
        {"role": "user", "content": "已完成"},
    ],
)
def test_only_well_formed_preparation_messages_are_parsed(invalid: object) -> None:
    assert parse_prepared_report(invalid) is None


@pytest.mark.parametrize(
    ("text", "usable"),
    [
        ("任务 failed，课件制作失败", False),
        ("任务已取消（canceled）", False),
        ("课件不可用，讲稿尚未就绪", False),
        ("检索失败，但板书与讲稿已就绪", True),
        ("两页均可独立使用", True),
        ("讲稿已完成，但黑板生成失败，目前整份课件不可用", False),
        ("没有可用页面", False),
        ("not ready", False),
        ("Working. No pages are ready yet.", False),
        ("The first page isn't ready yet.", False),
        ("Working. Page 1 is ready. Page 2 is not ready yet.", True),
        ("Working. No slides are ready yet.", False),
        ("Page 1 is ready. Page 2 is unavailable.", True),
        ("The deck is not available. Page 1 is ready.", False),
        ("Slide 2 failed but slide 1 is available.", True),
        ("Page 1 is ready. The task was cancelled.", False),
        ("0 slides ready. Still working.", False),
        ("rejected", False),
        ("《失败重试》两页图解和配套讲稿均已交付", True),
        ("「失败重试」两页图解和配套讲稿均已交付", True),
        ("任务状态为“已取消”，没有生成任何页面。", False),
        ("封面图生成失败，但两页板书和配套讲稿已完成，均可独立使用。", True),
    ],
)
def test_only_usable_preparations_can_be_invited(text: str, usable: bool) -> None:
    report = parse_prepared_report(message(text))
    assert report is not None
    assert is_usable_prepared_report(report) is usable


@pytest.mark.parametrize(
    "text", ["任务状态为“已取消”，没有生成任何页面。", 'Task status: "cancelled".']
)
def test_quoted_status_word_is_not_extracted_as_a_title(text: str) -> None:
    report = parse_prepared_report(message(text))
    assert report is not None
    assert report.title == ""
    assert not is_usable_prepared_report(report)


def test_prepared_note_offers_recent_tasks_with_verbatim_identifiers() -> None:
    reports = []
    for context_id, task_id in [
        ("a", "task-a"),
        ("b", "task-b"),
        ("c", "task-c"),
        ("old", "task-old"),
    ]:
        report = parse_prepared_report(
            message(
                "《主题》已完成，" + "摘录" * 90,
                context_id=context_id,
                task_id=task_id,
            )
        )
        assert report is not None
        reports.append(report)
    note = format_prepared_note(reports, active_lecture=True, invited=reports[0])
    assert note is not None
    assert "task-old" not in note
    assert note.index("task-a") < note.index("task-b") < note.index("task-c")
    assert "[主题]" in note and "context_id=a" in note and "task_id=task-a" in note
    assert "lecture_board" in note and "原样" in note and "false" in note and "重画" in note
    assert "提议" in note and note.count("task-a") == 2
    assert "摘录" * 46 not in note
    opening = format_prepared_note([reports[0]], active_lecture=False)
    assert opening is not None
    assert all(
        value in opening
        for value in (
            "get_task",
            "agent=interax",
            "context_id=a",
            "task_id=task-a",
        )
    )
    assert format_prepared_note([], active_lecture=False) is None


@pytest.mark.parametrize(
    ("said", "response"),
    [
        ("好", "accept"),
        ("嗯，好的。", "accept"),
        ("好啊！", "accept"),
        ("要", "accept"),
        ("可以", "accept"),
        ("行吧", "accept"),
        ("嗯", "accept"),
        ("讲一下", "accept"),
        ("哎，可以，可以。", "accept"),
        ("哎，可以呀。", "accept"),
        ("好的好的", "accept"),
        ("讲讲", "accept"),
        ("放黑板上", "accept"),
        ("放上来", "accept"),
        ("上黑板", "accept"),
        ("看看", "accept"),
        ("好啊，放黑板上讲一下吧", "accept"),
        ("不用继续讲", None),
        ("不需要继续讲", None),
        ("不用接着讲", None),
        ("不用了，继续讲", "resume"),
        ("不用了继续讲", "resume"),
        ("不用，继续讲", "resume"),
        ("不用 继续讲", "resume"),
        ("算了，接着讲", "resume"),
        ("不用了，接着讲", "resume"),
        ("继续讲原来的课", "resume"),
        ("继续", "resume"),
        ("接着讲", "resume"),
        ("不用", "decline"),
        ("不用了", "decline"),
        ("算了", "decline"),
        ("先不用", "decline"),
        ("不要", "decline"),
        ("不需要", "decline"),
        ("先不放", "decline"),
        ("不用放", "decline"),
        ("可以吗？", None),
        ("看看?", None),
        ("好，但是用另一个例子", None),
        ("放黑板上，改一下第二页", None),
        ("接着讲杀猪盘", None),
        ("不用放黑板，我想先问个问题", None),
        ("你能画图吗", None),
        ("", None),
    ],
)
def test_prepared_offer_only_shortcuts_unambiguous_replies(said: str, response: str | None) -> None:
    assert prepared_offer_response(said) == response


def test_english_preparation_and_handoff() -> None:
    report = parse_prepared_report(message('Slides "Sound waves" are ready.'))
    assert report and report.title == "Sound waves" and is_usable_prepared_report(report)
    assert "Sound waves" in format_prepared_offer(report, language="en")
    assert "lecture_board" in (
        format_prepared_note([report], active_lecture=True, language="en") or ""
    )
    for text in ("Still generating slides", "No usable pages", "Not yet ready"):
        report = parse_prepared_report(message(text))
        assert report and not is_usable_prepared_report(report)
    assert prepared_offer_response("Yes, please!") == "accept"
    assert prepared_offer_response("Show me.") == "accept"
    assert prepared_offer_response("No thanks.") == "decline"
    assert prepared_offer_response("Continue the lecture.") == "resume"
    assert prepared_offer_response("Yes, but why?") is None
