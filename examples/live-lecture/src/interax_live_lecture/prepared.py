import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from interax_live_lecture.opening import OPENING_EXAMPLES, SHORT_SUPPLEMENTS, starts_with_marker
from voice_intent.prompt import PREPARATION_REPORT_PREFIX, PREPARATION_REPORT_PREFIX_EN

TITLE_CHARS = 18
EXCERPT_CHARS = 90
NOTE_REPORTS = 3

_SUBJECT = re.compile(r"^([^\n，。；：,:【《「]{1,18}?)(?:插播)?补充课件(?=已完成|已就绪)")
_BRACKET_SUBJECT = re.compile(r"^【([^】\n]{1,24}?)】")
_BRACKET_SUFFIX = re.compile(r"(?:[\s·:：-]*(?:简短补充|插播补充|补充课件|补充))+$")
_QUOTED_TITLE = re.compile(
    r"《([^》\n]+)》|「([^」\n]+)」"
    r'|\b(?:slides?|deck|lesson|page|supplement|title):?\s+[“"]([^”"\n]+)[”"]',
    re.IGNORECASE,
)
_PAGE = r"(?:first (?:page|slide)|(?:page|slide)\s+\d+)"
_READY_PAGE = re.compile(rf"\b{_PAGE}\s+(?:is\s+)?(?:ready|available|completed?)\b", re.I)
_ENGLISH_NEGATIVE = re.compile(
    r"\b(?:(?:not|isn['’]t|aren['’]t) (?:yet )?(?:ready|available|completed?)"
    r"|rejected|failed|cancelled|canceled|unavailable)\b",
    re.I,
)
_CLAUSE_SPLIT = re.compile(
    r"[，。；！？\n,;!?.]+|\s*(?:但是|但|不过|然而|\bbut\b|\bwhile\b)\s*",
    re.IGNORECASE,
)
_REMAINDER_SCOPE = re.compile(
    r"(?:其余|后续|剩下|后面|其他|余下)(?:的)?(?:页|页面|部分|内容)"
    r"|\b(?:remaining|other|later|rest\s+of(?:\s+the)?)\s+pages?\b",
    re.IGNORECASE,
)
_OPENING_OR_PREFIX_SUBJECT = re.compile(
    r"前\s*[\d一二三四五六七八九十两几]+\s*页"
    r"|第\s*[\d一二三四五六七八九十]+(?:\s*[-—~～至到]\s*[\d一二三四五六七八九十]+)?\s*页"
    r"|首页|封面|开场页|首屏|已(?:就绪|完成|生成)(?:的)?(?:页|页面)"
    r"|整份|全部|所有(?:的)?(?:页|页面)"
    r"|\b(?:first|opening|ready)\s+pages?\b"
    r"|\bpages?\s+\d+(?:\s*[-–—]\s*\d+)?\b",
    re.IGNORECASE,
)
_HARD_UNUSABLE = re.compile(
    r"整份[^，。；\n]*不可用|目前[^，。；\n]*不可用|暂(?:时)?不可用"
    r"|(?:尚无|暂无|没有|均无|并无)[^，。；\n]{0,6}?可用|无可用"
    r"|没有生成任何页面|全部未(?:完成|就绪)"
    r"|(?:整份|该)?(?:课件|任务|黑板)(?:不可用|(?:生成|制作)?失败|已?取消|已?拒绝)"
    r"|任务状态[^，。；\n]*(?:失败|取消|不可用|拒绝)"
    r"|(?<!未)已(?:取消|失败|拒绝)|取消"
    r"|\b(?:no|zero|0) (?:(?:usable|available|ready) (?:pages?|slides?)"
    r"|(?:pages?|slides?) (?:(?:is|are) )?(?:ready|available|completed?))\b",
    re.IGNORECASE,
)
_TERMINAL_UNUSABLE = re.compile(
    r"(?:整份|该)?(?:课件|任务|黑板)(?:(?:生成|制作)?失败|已?取消|已?拒绝)"
    r"|任务状态[^，。；\n]*(?:失败|取消|拒绝)"
    r"|(?<!未)已(?:取消|失败|拒绝)|取消"
    r"|\b(?:rejected|failed|cancelled|canceled)\b",
    re.IGNORECASE,
)
_WHOLE_INCOMPLETE = re.compile(
    r"(?:整份|整个|该|全部)?(?:课件|任务|黑板|讲稿|课程)尚?未(?:完成|就绪)"
    r"|\bnot\s+ready\b",
    re.IGNORECASE,
)
_PREFIX_SUBJECT = (
    r"(?:前\s*[\d一二三四五六七八九十两几]+\s*页"
    r"|第\s*[\d一二三四五六七八九十]+(?:\s*[-—~～至到]\s*[\d一二三四五六七八九十]+)?\s*页"
    r"|[\d一二三四五六七八九十两]+\s*页|首页|封面|部分页"
    r"|\bpages?\s*(?:\d+(?:\s*[-–—]\s*\d+)?)?)"
)
_CLAUSE_NEGATED_ACTION = re.compile(
    r"(?:不可|不能|无法|暂不可|暂不能|无可|尚未|还未|暂未|未)"
    r"(?:独立|立即|直接)?(?:开讲|开始|使用|播放|完成|就绪|交付|齐备|用)"
    r"|\b(?:not\s+ready|cannot\s+(?:start|use|play)|can't\s+(?:start|use|play)"
    r"|not\s+(?:usable|available)|unavailable)\b",
    re.IGNORECASE,
)
_PREFIX_NEGATED = re.compile(
    rf"{_PREFIX_SUBJECT}[^，。；\n]*"
    r"(?:(?:不|暂不|尚不|还不)(?:可|能)(?:独立|立即|直接)?(?:开讲|开始|使用|播放|用)"
    r"|无法(?:独立|立即|直接)?(?:开讲|开始|使用|播放)"
    r"|尚?未(?:完成|就绪|交付|齐备)"
    r"|\b(?:not\s+ready|cannot\s+(?:start|use|play)|can't\s+(?:start|use|play)|unavailable)\b)",
    re.IGNORECASE,
)
_PARTIAL_READY = re.compile(
    rf"{_PREFIX_SUBJECT}[^，。；\n]*"
    r"(?:(?<![不未尚暂])已(?:完成|就绪|交付|齐备)"
    r"|(?<![不未没无暂非])可(?:独立)?使用"
    r"|(?<![不未没无暂非])可(?:立即|直接)?(?:开讲|开始|播放))"
    r"|(?<![不未没无暂非])可独立使用"
    r"|(?<![不未没无暂非])可(?:立即|直接)(?:开讲|开始|使用|播放)"
    r"|(?<![不未尚暂])已就绪[^，。；\n]*(?<![不未没无暂非])可"
    r"(?:独立使用|立即开讲|直接开讲|开讲|开始|使用|播放)"
    r"|\bpages?\b[^,.;\n]*(?<!not\s)(?<!un)\bready\b",
    re.IGNORECASE,
)
_UNUSABLE = re.compile(
    r"失败|不可用|尚?未(?:完成|就绪)|(?:还|仍)在(?:生成|准备|制作)"
    r"|\b(?:not\s+ready|incomplete|still (?:generating|preparing)|in progress|pending)\b",
    re.IGNORECASE,
)
_READY = re.compile(
    r"(?<![不未尚暂])已(?:完成|就绪|交付|齐备)"
    r"|(?<![不未没无暂非])可独立使用"
    r"|(?<![不未没无暂非])可(?:立即|直接)?(?:开讲|开始|播放)"
    r"|(?<![不未没无暂非])可用"
    r"|\bcompleted\b|(?<!not\s)(?<!un)\bready\b",
    re.IGNORECASE,
)
_STRUCTURED_CAN_START = re.compile(
    r"\bcan_start_now\s*[:=]\s*(true|false)\b",
    re.IGNORECASE,
)
_STRUCTURED_PREFIX_COUNT = re.compile(
    r"\bready_prefix_count\s*[:=]\s*(\d+)\b",
    re.IGNORECASE,
)
_PUNCTUATION = re.compile(r"[\s，。！？、；：,.!;:~…]+")
_FILLER = r"[嗯额呃哦啊哎]*"
_ASSENT = r"好的?|可以|行|要"
_PARTICLE = r"[吧啊呀哈呢]*"
_ACCEPT = re.compile(
    rf"{_FILLER}(?:(?:(?:{_ASSENT}){_PARTICLE})?"
    rf"(?:讲一下|讲讲|放黑板上(?:讲一下)?|放上来|上黑板|看看)"
    rf"|(?:{_ASSENT})(?:{_PARTICLE}(?:{_ASSENT}))?|嗯+){_PARTICLE}"
)
_RESUME = re.compile(
    rf"{_FILLER}(?:{_ASSENT})?(?:继续|接着|往下)"
    r"(?:讲|说)?(?:原来(?:的课)?|主课)?[吧啊呀哈]*"
)
_DECLINE_PREFIX = re.compile(
    rf"^{_FILLER}(?:{_PUNCTUATION.pattern})?"
    rf"(?:(?:先?不用了|不需要了|算了)(?:{_PUNCTUATION.pattern})?"
    rf"|(?:先?不用|不需要|不要){_PUNCTUATION.pattern})"
)
_DECLINE = re.compile(
    rf"{_FILLER}(?:先?不用(?:了|放(?:黑板上)?)?|算了|不要|不需要|先不放(?:黑板上)?){_PARTICLE}"
)


@dataclass(kw_only=True)
class PreparedReport:
    report_id: str
    agent: str
    context_id: str
    task_id: str
    text: str
    requested_skill: str = ""
    title: str = ""
    order: int = 0
    kind: Literal["opening_example", "supplement", "course"] = "course"
    artifact_ids: tuple[str, ...] = ()
    can_start_now: bool | None = None


def parse_prepared_report(message: object) -> PreparedReport | None:
    """Read a preparation report from the dialogue context."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return None
    content = message.get("content")
    if not isinstance(content, str) or not content.startswith(
        (PREPARATION_REPORT_PREFIX, PREPARATION_REPORT_PREFIX_EN)
    ):
        return None
    try:
        payload = json.loads(content.split("\n", 1)[1])
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    agent, context_id, task_id, text = (
        payload.get(key)
        for key in (
            "agent",
            "context_id",
            "task_id",
            "text",
        )
    )
    if not (
        isinstance(agent, str)
        and agent.strip()
        and isinstance(context_id, str)
        and context_id.strip()
        and isinstance(task_id, str)
        and task_id.strip()
        and isinstance(text, str)
        and text.strip()
    ):
        return None
    stripped = text.strip()
    opening_mark = next(
        (mark for mark in OPENING_EXAMPLES if stripped.casefold().startswith(mark.casefold())), None
    )
    kind: Literal["opening_example", "supplement", "course"]
    if opening_mark is not None:
        kind = "opening_example"
        stripped = stripped[len(opening_mark) :].lstrip()
    elif starts_with_marker(stripped, SHORT_SUPPLEMENTS):
        kind = "supplement"
    else:
        kind = "course"
    topic = _SUBJECT.match(stripped)
    bracket = _BRACKET_SUBJECT.match(stripped)
    quoted = _QUOTED_TITLE.search(text)
    heading = ""
    if topic:
        heading = topic[1]
    elif bracket:
        cleaned = _BRACKET_SUFFIX.sub("", bracket[1]).strip()
        if cleaned and cleaned not in {"简短补充", "插播补充", "补充课件", "补充"}:
            heading = cleaned.replace("/", "和")
    if not heading and quoted:
        heading = next(group for group in quoted.groups() if group is not None)
    title = re.split(r"[：:]", heading, maxsplit=1)[0].strip()[:TITLE_CHARS]
    report_id, requested_skill = payload.get("report_id"), payload.get("requested_skill")
    raw_artifacts = payload.get("artifact_ids")
    artifact_ids = (
        tuple(item for item in raw_artifacts if isinstance(item, str) and item.strip())
        if isinstance(raw_artifacts, list)
        else ()
    )
    can_start_now: bool | None = None
    raw_can_start = payload.get("can_start_now")
    if isinstance(raw_can_start, bool):
        can_start_now = raw_can_start
    else:
        raw_prefix_count = payload.get("ready_prefix_count")
        if isinstance(raw_prefix_count, int) and not isinstance(raw_prefix_count, bool):
            can_start_now = raw_prefix_count > 0
        else:
            raw_ready_pages = payload.get("ready_pages")
            if isinstance(raw_ready_pages, list):
                can_start_now = len(raw_ready_pages) > 0
    return PreparedReport(
        report_id=report_id if isinstance(report_id, str) else "",
        agent=agent,
        context_id=context_id,
        task_id=task_id,
        text=text,
        requested_skill=requested_skill if isinstance(requested_skill, str) else "",
        title=title,
        kind=kind,
        artifact_ids=artifact_ids,
        can_start_now=can_start_now,
    )


def _structured_readiness_signal(report: PreparedReport, status_text: str) -> bool | None:
    if report.can_start_now is not None:
        return report.can_start_now
    matched_bool = _STRUCTURED_CAN_START.search(status_text)
    if matched_bool is not None:
        return matched_bool.group(1).lower() == "true"
    matched_count = _STRUCTURED_PREFIX_COUNT.search(status_text)
    if matched_count is not None:
        return int(matched_count.group(1)) > 0
    return None


def is_usable_prepared_report(report: PreparedReport) -> bool:
    """Check whether reported work is ready for standalone playback."""
    if report.kind == "opening_example":
        return False
    status_text = _QUOTED_TITLE.sub(" ", report.text)
    structured = _structured_readiness_signal(report, status_text)
    if structured is False:
        return False
    if structured is True:
        return _TERMINAL_UNUSABLE.search(status_text) is None

    clauses = [clause.strip() for clause in _CLAUSE_SPLIT.split(status_text) if clause.strip()]
    has_whole_incomplete = False
    has_partial_ready = False
    has_ready = False
    has_unusable = False
    has_prefix_negated = False

    for clause in clauses:
        if _REMAINDER_SCOPE.search(clause) and not _OPENING_OR_PREFIX_SUBJECT.search(clause):
            continue
        if _HARD_UNUSABLE.search(clause):
            return False
        if _ENGLISH_NEGATIVE.search(clause):
            if re.search(rf"\b{_PAGE}\b", clause, re.I):
                has_unusable = True
                continue
            if not _WHOLE_INCOMPLETE.search(clause):
                return False
        if _WHOLE_INCOMPLETE.search(clause):
            has_whole_incomplete = True
        if _PREFIX_NEGATED.search(clause):
            has_prefix_negated = True
            has_unusable = True
            continue
        if _CLAUSE_NEGATED_ACTION.search(clause):
            has_unusable = True
            continue
        if _UNUSABLE.search(clause):
            has_unusable = True
        if _PARTIAL_READY.search(clause) or _READY_PAGE.search(clause):
            has_partial_ready = True
            has_ready = True
        elif _READY.search(clause):
            has_ready = True

    if has_prefix_negated:
        return False
    if has_whole_incomplete:
        return has_partial_ready
    return not has_unusable or has_ready


def format_prepared_note(
    reports: Iterable[PreparedReport],
    *,
    active_lecture: bool,
    invited: PreparedReport | None = None,
    language: str = "zh",
) -> str | None:
    """Format usable preparations in the order supplied by playback."""
    fallback = "Supplement" if language == "en" else "补充板书"
    entries: list[str] = []
    for report in reports:
        if report.kind == "opening_example" or (report.kind == "supplement" and not active_lecture):
            continue
        label = f"[{report.title or fallback}]" if active_lecture else f"agent={report.agent}"
        excerpt = " ".join(report.text.split())[:EXCERPT_CHARS]
        entries.append(
            f"- {label} context_id={report.context_id} task_id={report.task_id} {excerpt}"
        )
        if len(entries) == NOTE_REPORTS:
            break
    if not entries:
        return None
    if language == "en":
        instruction = (
            "To show or explain a prepared page, call lecture_board with its exact context_id "
            "and task_id. Omit change to reuse it as is."
            if active_lecture
            else "To reuse a deck, call get_task with the listed agent, context_id and task_id."
        )
        if invited is not None:
            instruction += (
                f" Just offered context_id={invited.context_id} task_id={invited.task_id}."
            )
        return "\n".join(["Available preparations:", *entries, instruction])
    if active_lecture:
        instruction = (
            "学习者要求上板、看图解或讲其中一份时，调用 lecture_board 必须原样传入对应的 "
            "context_id 和 task_id。原样插播时省略 change 或传 false。"
            "禁止省略这两个 ID 让后台重画。"
        )
        if invited is not None:
            instruction += (
                f"\n系统刚向学习者提议了这份板书：context_id={invited.context_id} "
                f"task_id={invited.task_id}。"
            )
    else:
        instruction = (
            "需要开讲且无需大改时，调用 get_task 并原样传入对应的 agent、context_id 和 task_id。"
        )
    return "\n".join(["可接手的后台准备：", *entries, instruction])


def format_prepared_offer(report: PreparedReport, *, language: str = "zh") -> str:
    if language == "en":
        return (
            f"I've prepared notes on {report.title or 'what we just discussed'}. "
            "Shall I show them and walk you through them?"
        )
    return f"刚才聊的{report.title or '这部分'}我整理好板书了，要不要放黑板上讲一下？"


def prepared_offer_response(text: str) -> Literal["accept", "resume", "decline"] | None:
    """Recognize only replies that identify a single action on the invitation."""
    if "?" in text or "？" in text:
        return None
    bare = _PUNCTUATION.sub("", text).casefold()
    if re.fullmatch(
        r"(?:yes|yeah|sure|ok(?:ay)?|show(?:me|it)|goahead|putitontheboard)(?:please)?", bare
    ):
        return "accept"
    if re.fullmatch(r"(?:no(?:thanks|thankyou)?|notnow)", bare):
        return "decline"
    if re.fullmatch(r"(?:nothanks)?(?:resume|continue|goon)(?:the(?:main)?lecture)?", bare):
        return "resume"
    resume = _PUNCTUATION.sub("", _DECLINE_PREFIX.sub("", text.strip()))
    if _RESUME.fullmatch(resume):
        return "resume"
    if _DECLINE.fullmatch(bare):
        return "decline"
    if _ACCEPT.fullmatch(bare):
        return "accept"
    return None
