"""Extract PDF text through the deployment reader and carry handout text to the lecture.

The PDF reader runs behind a Unix socket. The lecture Skill receives the extracted text.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping, Sequence
from typing import Any

# The largest file taken, and how long the reader may work on it (recognising scanned pages
# takes a while).
MATERIAL_BYTES = 15 * 1024 * 1024
READ_SECONDS = 75.0
# The marks between which a lecture request carries material; the lecture Skill defines them.
OPENS, CLOSES = "【材料】", "【材料结束】"
# One answer is one line; a long document's text is a long line.
_LINE_LIMIT = 8 * 1024 * 1024


async def read_file(socket_path: str, body: bytes) -> dict[str, Any]:
    """What the reader behind ``socket_path`` makes of one file.

    The reader is sent the length as ten decimal digits and then the bytes, and answers with one
    line of JSON: ``{"text", "pages", "ocr_pages", "truncated"}`` or ``{"error"}``.
    """
    reader, writer = await asyncio.open_unix_connection(socket_path, limit=_LINE_LIMIT)
    try:
        writer.write(f"{len(body):010d}".encode() + body)
        await writer.drain()
        line = await reader.readline()
    finally:
        writer.close()
        await writer.wait_closed()
    answer = json.loads(line)
    if not isinstance(answer, dict):
        raise ValueError("The reader's answer is not an object")
    return answer


# The marks between which a lecture request lists the courses the learner loaded, as ids with
# commas; the lecture Skill defines them and offers the ready-made animations of those courses.
COURSES_OPENS, COURSES_CLOSES = "【课程】", "【课程结束】"
# The marks between which an independent supplement carries the active course's visual theme.
THEME_OPENS, THEME_CLOSES = "【主题】", "【主题结束】"
# The marks between which an independent supplement carries a custom course art direction.
DESIGN_OPENS, DESIGN_CLOSES = "【设计】", "【设计结束】"


def listed(courses: Sequence[str]) -> str:
    """The loaded courses as they ride after the words of a lecture request."""
    return f"\n{COURSES_OPENS}{','.join(courses)}{COURSES_CLOSES}"


def themed(theme: str) -> str:
    """The active course theme as it rides after the words of a supplement request."""
    return f"\n{THEME_OPENS}{theme}{THEME_CLOSES}"


def designed(art_direction: Mapping[str, Any]) -> str:
    """The active course's custom art direction JSON riding after a supplement request."""
    payload = json.dumps(dict(art_direction), ensure_ascii=False, separators=(",", ":"))
    safe = payload.replace(DESIGN_OPENS, "〔设计〕").replace(DESIGN_CLOSES, "〔设计结束〕")
    return f"\n{DESIGN_OPENS}{safe}{DESIGN_CLOSES}"


def _unmarked(text: str) -> str:
    return text.replace(OPENS, "〔材料〕").replace(CLOSES, "〔材料结束〕")


def enclosed(name: str, text: str) -> str:
    """The material as it rides after the words of a lecture request."""
    return f"\n{OPENS}《{_unmarked(name)}》\n{_unmarked(text)}\n{CLOSES}"
