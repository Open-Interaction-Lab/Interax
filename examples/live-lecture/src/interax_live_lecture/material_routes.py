"""Upload UTF-8 handouts or extract PDF text through the deployment's reader."""

import asyncio
import codecs
import re
from asyncio import LimitOverrunError
from pathlib import PurePath

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from loguru import logger

from interax_live_lecture.config import LectureConfig
from interax_live_lecture.material import MATERIAL_BYTES, READ_SECONDS, read_file

TEXT_TYPES = {
    ".txt": {"text/plain"},
    ".md": {"text/plain", "text/markdown", "text/x-markdown"},
}
DEFAULT_CONTENT_TYPES = {"", "application/octet-stream"}
BINARY_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TEXT_CHUNK_BYTES = 64 * 1024


def material_router(config: LectureConfig) -> APIRouter:
    router = APIRouter()

    @router.get("/lecture/material")
    async def material_offer() -> JSONResponse:
        """Whether a learner can hand over a file here, and how large it may be."""
        pdf_enabled = config.reader is not None
        accept = ",".join([*TEXT_TYPES, *([".pdf"] if pdf_enabled else [])])
        return JSONResponse(
            {
                "enabled": True,
                "maxBytes": MATERIAL_BYTES,
                "pdfEnabled": pdf_enabled,
                "accept": accept,
            }
        )

    @router.post("/lecture/material")
    async def material(request: Request, name: str = "讲义.pdf") -> JSONResponse:
        """Extract bounded text from an uploaded handout."""

        def refuse(status: int, reason: str) -> JSONResponse:
            return JSONResponse({"error": reason}, status_code=status)

        suffix = PurePath(name.strip()).suffix.lower()
        socket_path = config.reader
        if suffix not in TEXT_TYPES and suffix != ".pdf":
            return refuse(415, "请选择 .txt、.md 或已启用解析的 PDF 文件。")
        if suffix == ".pdf" and socket_path is None:
            return refuse(415, "当前环境未启用 PDF 解析，可上传 .txt/.md 文本文件。")
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MATERIAL_BYTES:
            return refuse(413, "文件太大，最多 15 MB。")
        if suffix == ".pdf":
            assert socket_path is not None
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > MATERIAL_BYTES:
                    return refuse(413, "文件太大，最多 15 MB。")
                body.extend(chunk)
            if not body.startswith(b"%PDF-"):
                return refuse(415, "这不是 PDF 文件。")
            try:
                read = await asyncio.wait_for(read_file(socket_path, bytes(body)), READ_SECONDS)
            except (OSError, TimeoutError, ValueError, LimitOverrunError) as error:
                logger.warning(f"The material reader failed: {type(error).__name__}: {error}")
                return refuse(502, "现在读不了文件，稍后再试。")
            text = read.get("text")
            if not isinstance(text, str) or not text.strip():
                return refuse(422, str(read.get("error") or "这份 PDF 里没有读到文字。"))
            kept = text[: config.material_chars]
            truncated = bool(read.get("truncated")) or len(kept) < len(text)
        else:
            content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_type not in TEXT_TYPES[suffix] | DEFAULT_CONTENT_TYPES:
                return refuse(415, "请选择 UTF-8 编码的 .txt 或 .md 文本文件。")
            decoder = codecs.getincrementaldecoder("utf-8-sig")()
            num_bytes = num_chars = 0
            prefix: list[str] = []
            has_text = False
            invalid_text = "请选择 UTF-8 编码的 .txt 或 .md 文本文件。"
            try:
                async for chunk in request.stream():
                    num_bytes += len(chunk)
                    if num_bytes > MATERIAL_BYTES:
                        return refuse(413, "文件太大，最多 15 MB。")
                    for start in range(0, len(chunk), TEXT_CHUNK_BYTES):
                        text = decoder.decode(chunk[start : start + TEXT_CHUNK_BYTES])
                        if BINARY_CONTROLS.search(text):
                            return refuse(415, invalid_text)
                        if num_chars < config.material_chars:
                            prefix.append(text[: config.material_chars - num_chars])
                        num_chars += len(text)
                        has_text = has_text or bool(text.strip())
                        if start + TEXT_CHUNK_BYTES < len(chunk):
                            await asyncio.sleep(0)
                decoder.decode(b"", final=True)
            except UnicodeDecodeError:
                return refuse(415, invalid_text)
            kept = "".join(prefix)
            if kept.startswith("%PDF-"):
                return refuse(415, invalid_text)
            if not has_text:
                return refuse(400, "讲义里没有文字。")
            read = {}
            truncated = len(kept) < num_chars
        return JSONResponse(
            {
                "name": " ".join(name.split())[:80] or "讲义.pdf",
                "text": kept,
                "pages": read.get("pages"),
                "ocrPages": read.get("ocr_pages") or 0,
                "truncated": truncated,
            }
        )

    return router
