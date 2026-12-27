"""Fixed design canvas and isolated component documents for Renderboard."""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path

from .plans import CanvasSpec, ComponentBounds, RenderboardItem

CANVAS_STYLE = """<style id="interax-canvas-style">
html,body{width:var(--canvas-width,100%)!important;height:var(--canvas-height,100%)!important;margin:0!important;
overflow:hidden!important}
#renderboard-page{position:relative!important;width:100%!important;height:100%!important;
min-height:0!important;padding:0!important;margin:0!important;overflow:hidden!important;
display:block!important;box-sizing:border-box}
iframe[data-item-id]{position:absolute;border:0;display:block;min-width:0;min-height:0;
background:transparent;box-sizing:border-box}
</style>"""


def component_bounds(
    item: RenderboardItem, index: int, count: int, canvas: CanvasSpec | None
) -> ComponentBounds | None:
    if item.bounds is not None:
        return item.bounds
    if canvas is None:
        return None
    columns = math.ceil(math.sqrt(max(1, count)))
    rows = math.ceil(max(1, count) / columns)
    width = (canvas.width - canvas.padding * 2 - (columns - 1) * canvas.gap) // columns
    height = (canvas.height - canvas.padding * 2 - (rows - 1) * canvas.gap) // rows
    return ComponentBounds(
        x=canvas.padding + (index % columns) * (width + canvas.gap),
        y=canvas.padding + (index // columns) * (height + canvas.gap),
        width=width,
        height=height,
    )


def component_language(source: str) -> str | None:
    match = re.match(
        r"""\s*(?:<!doctype\s+html[^>]*>\s*)?<[a-z][^<>]*?\slang\s*=\s*["']?(en|zh)(?=[-"'\s>])""",
        source,
        re.I,
    )
    return match[1].lower() if match else None


def text_language(source: str) -> str | None:
    """Infer the language of visible text, ignoring markup and embedded code."""
    source = re.sub(r"<(script|style)\b[^>]*>.*?</\1\s*>", "", source, flags=re.I | re.S)
    # A quotation marked in another language does not set the surrounding page language.
    source = re.sub(r"<([a-z]+)\b[^<>]*\slang\s*=[^<>]*>.*?</\1\s*>", "", source, flags=re.I | re.S)
    text = html.unescape(re.sub(r"<[^>]*>", " ", source))
    match = re.search(r"[a-zA-Z\u3400-\u9fff]", text)
    if match:
        return "en" if match[0].isascii() else "zh"
    return None


def component_document(source: str, *, language: str | None = None) -> str:
    language = language or component_language(source)
    sound = "Enable sound" if language == "en" else "开启声音"
    prefix = (
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<base href="./"><style>html,body{margin:0;width:100%;height:100%;'
        "overflow:hidden;box-sizing:border-box}*,*:before,*:after{box-sizing:border-box}"
        "img,svg,canvas,video{max-width:100%;max-height:100%}"
        ".interax-sound{position:fixed;right:14px;top:14px;z-index:2147483647;"
        "border:1px solid #ffffff40;"
        "border-radius:999px;background:#08111fe6;color:#f5f7fb;padding:8px 13px;font:600 12px/1.2 "
        "system-ui,sans-serif;cursor:pointer;box-shadow:0 8px 28px #0006}</style>"
        "<script>(()=>{const send=(event,target)=>{if(!(target instanceof Element))return;"
        "const link=target.closest('a[href]');if(!link)return;"
        "const href=link.getAttribute('href')||'';"
        "if(href.startsWith('#')){event.preventDefault();"
        "const targetId=href.slice(1);"
        "const destination=targetId?document.getElementById(targetId):document.documentElement;"
        "destination?.scrollIntoView({behavior:'smooth',block:'start'});return;}"
        "if(!link.hasAttribute('download'))return;event.preventDefault();"
        "try{parent.postMessage({type:'interax-download',"
        "url:new URL(href,document.baseURI).href,"
        "filename:link.getAttribute('download')||undefined},"
        "'*')}catch{}};document.addEventListener('click',event=>send(event,event.target));"
        "document.addEventListener('auxclick',event=>{if(event.button===1)"
        "send(event,event.target)});"
        "const hint=video=>{if(video.dataset.interaxSoundHint)return;"
        "video.dataset.interaxSoundHint='1';"
        "const button=document.createElement('button');button.className='interax-sound';"
        f"button.type='button';button.textContent='{sound}';button.onclick=()=>{{video.muted=false;"
        "video.volume=1;button.remove();video.play().catch(()=>video.muted=true)};document.body.append(button)};"
        "const start=video=>{if(video.dataset.interaxAutoplay)return;"
        "video.dataset.interaxAutoplay='1';"
        "video.autoplay=true;video.playsInline=true;video.setAttribute('playsinline','');"
        "if(video.preload!=='auto')video.preload='auto';const play=()=>{const attempt=video.play();"
        "if(attempt&&typeof attempt.catch==='function')attempt.catch(()=>{video.muted=true;"
        "const mutedPlay=video.play();if(mutedPlay&&typeof mutedPlay.catch==='function')"
        "mutedPlay.then(()=>hint(video)).catch(()=>{})})};if(video.readyState>=2)play();"
        "else video.addEventListener('loadeddata',play,{once:true})};"
        "const activate=()=>document.querySelectorAll('video').forEach(start);"
        "if(document.readyState==='loading')document.addEventListener('DOMContentLoaded',activate,{once:true});"
        "else activate()})()</script>"
    )
    if "<head>" in source:
        return source.replace("<head>", "<head>" + prefix, 1)
    return prefix + source


def component_frame(descriptor: dict[str, object]) -> str:
    bounds = descriptor["bounds"]
    style = (
        ";".join(
            f"{property_name}:{bounds[field]}px"
            for property_name, field in (
                ("left", "x"),
                ("top", "y"),
                ("width", "width"),
                ("height", "height"),
            )
        )
        if isinstance(bounds, dict)
        else "position:relative;width:100%;height:100%"
    )
    style += f";z-index:{descriptor.get('z_index', 0)}"
    if descriptor.get("hidden"):
        style += ";display:none"
    focus = ' tabindex="0" data-auto-focus="true"' if descriptor.get("auto_focus") else ""
    return (
        '<iframe sandbox="allow-scripts allow-downloads" allow="autoplay; fullscreen" '
        f'title="{html.escape(str(descriptor["title"]), quote=True)}" '
        f'data-item-id="{html.escape(str(descriptor["item_id"]), quote=True)}" '
        f'data-item-revision="{descriptor["revision"]}"{focus} style="{style}" '
        f'srcdoc="{html.escape(str(descriptor["html"]), quote=True)}"></iframe>'
    )


def page_runtime(
    pageid: int, descriptors: list[dict[str, object]], canvas: CanvasSpec | None
) -> str:
    metadata = json.dumps(
        {
            "page_id": pageid,
            "canvas": canvas.model_dump() if canvas else None,
            "items": descriptors,
        },
        ensure_ascii=True,
    )
    metadata = metadata.replace("<", "\\u003c")
    runtime = Path(__file__).with_name("component_runtime.js").read_text(encoding="utf-8")
    return (
        f'<script type="application/json" id="interax-page-items">{metadata}</script>'
        f"<script>{runtime}</script>"
    )
