from __future__ import annotations

import asyncio
import functools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from html.parser import HTMLParser
from pathlib import Path
from typing import Final, Literal

CANVAS_WIDTH = 1280
CANVAS_HEIGHT = 720
MIN_PLAIN_TEXT_CHARS = 12
MIN_VISIBLE_DOM_CHARS = 80
NODE_SYNTAX_TIMEOUT_SECONDS = 10.0
NODE_DRY_RUN_TIMEOUT_SECONDS = 8.0
DRY_RUN_HARNESS_PATH = Path(__file__).resolve().with_name("canvas_dry_run.mjs")

CANVAS_FRAGMENT_START: Final[str] = "<!--lecture-canvas:start-->"
CANVAS_FRAGMENT_END: Final[str] = "<!--lecture-canvas:end-->"

CANVAS_CSP_META: Final[str] = (
    '<meta http-equiv="Content-Security-Policy" '
    "content=\"default-src 'none'; base-uri 'none'; form-action 'none'; "
    "object-src 'none'; frame-src 'none'; child-src 'none'; worker-src 'none'; "
    "manifest-src 'none'; script-src 'unsafe-inline'; "
    "style-src 'unsafe-inline'; img-src data: blob:; font-src data:; "
    'media-src data: blob:; connect-src data: blob:;">'
)

# Transparent non-blocking fragment returned when canvas retries are exhausted so the z=0
# fallback slide remains cleanly visible and interactive with no error placeholder.
SILENT_CANVAS_FALLBACK: Final[str] = (
    "<style>"
    "html,body{margin:0;width:100%;height:100%;overflow:hidden;"
    "background:transparent!important;pointer-events:none!important;}"
    "</style>"
    '<div data-canvas-fallback="silent" aria-hidden="true" '
    'style="width:100%;height:100%;background:transparent;pointer-events:none"></div>'
)

CANVAS_ERROR_GUARD: Final[str] = (
    "<script>(()=>{"
    "const rootDoc=document.documentElement;"
    "const reveal=()=>{rootDoc.classList.add('canvas-ready');"
    "for(const el of document.querySelectorAll('[data-step]'))"
    "el.classList.remove('is-hidden','is-dimmed','is-current');};"
    "const report=(detail)=>{"
    "const raw=(detail&&(detail.message||(detail.reason&&detail.reason.message)||detail.reason))"
    "||detail||'canvas runtime error';"
    "const msg=String(raw).slice(0,300);"
    "if(typeof rootDoc.setAttribute==='function')rootDoc.setAttribute('data-canvas-error',msg);"
    "if(rootDoc.dataset)rootDoc.dataset.canvasError=msg;"
    "if(typeof console!=='undefined'&&typeof console.error==='function')"
    "console.error('[lecture-canvas]',detail);"
    "reveal();};"
    'addEventListener("error",(event)=>{report(event&&(event.error||event.message));});'
    'addEventListener("unhandledrejection",(event)=>{report(event&&event.reason);});'
    'addEventListener("DOMContentLoaded",()=>{'
    "if((typeof rootDoc.hasAttribute==='function'&&rootDoc.hasAttribute('data-canvas-error'))"
    "||(rootDoc.dataset&&rootDoc.dataset.canvasError))reveal();});"
    "})();</script>"
)

CANVAS_HOST_CSS: Final[str] = (
    "*, *::before, *::after { box-sizing: border-box; }\n"
    f"html, body {{ margin: 0; width: {CANVAS_WIDTH}px; height: {CANVAS_HEIGHT}px; "
    "overflow: hidden; background: transparent; }\n"
    ".lecture-canvas-root {\n"
    f"  position: relative; width: {CANVAS_WIDTH}px; height: {CANVAS_HEIGHT}px; overflow: hidden;\n"
    "  background-color: var(--bg, #ffffff);\n"
    "  background-image: var(--bg-pattern, none);\n"
    "  background-size: var(--bg-size, auto);\n"
    "  color: var(--ink, #1f2937);\n"
    '  font-family: var(--font-body, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", '
    '"Noto Sans CJK SC", "Source Han Sans SC", system-ui, sans-serif);\n'
    "  -webkit-font-smoothing: antialiased;\n"
    "  animation: lecture-canvas-fade-in 260ms ease-out both;\n"
    "}\n"
    "@keyframes lecture-canvas-fade-in { from { opacity: 0; } to { opacity: 1; } }\n"
    "@media (prefers-reduced-motion: reduce) {\n"
    "  .lecture-canvas-root { animation-duration: 1ms; }\n"
    "}\n"
    ".lecture-canvas-stage {\n"
    f"  position: relative; width: {CANVAS_WIDTH}px; height: {CANVAS_HEIGHT}px; "
    "transform-origin: top left;\n"
    "}\n"
    ".lecture-canvas-stage [data-step] { transition: opacity 280ms ease, filter 280ms ease; }\n"
    "html:not(.canvas-ready) .lecture-canvas-stage "
    '[data-step]:not([data-step="0"]) { opacity: 0; }\n'
    'html:not(.canvas-ready) .lecture-canvas-stage [data-reveal="dim"] '
    '[data-step]:not([data-step="0"]),\n'
    'html:not(.canvas-ready) .lecture-canvas-stage [data-step][data-reveal="dim"]'
    ':not([data-step="0"]) { opacity: 0.22; }\n'
    ".lecture-canvas-stage [data-step].is-hidden { opacity: 0 !important; pointer-events: none; }\n"
    ".lecture-canvas-stage [data-step].is-dimmed { opacity: 0.22 !important; }\n"
    ":where(.lecture-canvas-stage [data-step].is-current) {\n"
    "  filter: drop-shadow(0 0 10px var(--accent-soft, rgba(245, 158, 11, 0.35)));\n"
    "}"
)

CANVAS_RUNTIME_SCRIPT_TEMPLATE: Final[str] = (
    "<script>(()=>{"
    "const stepCount=__STEP_COUNT__;"
    "const rootDoc=document.documentElement;"
    'const ready=()=>rootDoc.classList.add("canvas-ready");'
    'const isDim=(el)=>el.dataset.reveal==="dim"||Boolean('
    'typeof el.closest==="function"&&el.closest(\'[data-reveal="dim"]\'));'
    'const stepNodes=()=>[...document.querySelectorAll("[data-step]")];'
    "const recordError=(detail)=>{"
    "const raw=(detail&&detail.message)||detail||'canvas cue error';"
    "const msg=String(raw).slice(0,300);"
    "if(typeof rootDoc.setAttribute==='function')rootDoc.setAttribute('data-canvas-error',msg);"
    "if(rootDoc.dataset)rootDoc.dataset.canvasError=msg;"
    "if(typeof console!=='undefined'&&typeof console.error==='function')"
    "console.error('[lecture-canvas]',detail);};"
    "const fit=()=>{"
    'const root=document.getElementById("lecture-canvas-root");'
    'const stage=document.getElementById("lecture-canvas-stage");'
    "if(!stage)return;"
    'stage.style.transform="";'
    f"const cw=(root&&root.clientWidth)||{CANVAS_WIDTH};"
    f"const ch=(root&&root.clientHeight)||{CANVAS_HEIGHT};"
    "const sw=Math.max(cw,stage.scrollWidth||cw);"
    "const sh=Math.max(ch,stage.scrollHeight||ch);"
    "const scale=Math.min(1,cw/sw,ch/sh);"
    "if(scale<0.999){"
    "const dx=Math.max(0,(cw-sw*scale)/2);"
    "const dy=Math.max(0,(ch-sh*scale)/2);"
    "stage.style.transform=`translate(${dx.toFixed(1)}px, ${dy.toFixed(1)}px) "
    "scale(${scale.toFixed(4)})`;"
    "}};"
    "const revealDomSteps=()=>{"
    'for(const el of stepNodes())el.classList.remove("is-hidden","is-dimmed","is-current");};'
    "const runCustomCue=(targetStep,cue)=>{"
    'if(typeof window.__lectureCue!=="function")return false;'
    "try{window.__lectureCue(targetStep,cue);return true;}"
    "catch(err){recordError(err);return false;}};"
    "const showAll=()=>{"
    "const lastStep=stepCount>0?stepCount-1:999;"
    "if(typeof window.__lectureCue==='function'){"
    "if(hostOwned){revealDomSteps();hostOwned=false;}"
    'if(runCustomCue(lastStep,{mode:"all"})){ready();fit();return;}}'
    "hostOwned=false;revealDomSteps();ready();fit();};"
    "const showUntil=(current)=>{"
    "hostOwned=true;"
    "for(const el of stepNodes()){"
    "const step=Number(el.dataset.step);"
    "if(!Number.isFinite(step))continue;"
    "const future=step>current;"
    "const dim=isDim(el);"
    'el.classList.toggle("is-hidden",future&&!dim);'
    'el.classList.toggle("is-dimmed",future&&dim);'
    'el.classList.toggle("is-current",step===current);'
    "}ready();fit();};"
    "let hostOwned=false;"
    "const applyCue=(cue)=>{"
    'const narrated=cue.mode==="step"&&Number.isInteger(cue.step);'
    'if(typeof window.__lectureCue==="function"){'
    "const targetStep=narrated?cue.step:(stepCount>0?stepCount-1:999);"
    "if(hostOwned){revealDomSteps();hostOwned=false;}"
    "if(runCustomCue(targetStep,cue)){ready();fit();return;}"
    "if(narrated&&stepNodes().length){showUntil(cue.step);return;}"
    "revealDomSteps();hostOwned=false;ready();fit();return;}"
    "if(!stepNodes().length){ready();fit();return;}"
    "if(narrated)showUntil(cue.step);else showAll();};"
    "let pendingCue=null;"
    'const isLoading=()=>document.readyState==="loading";'
    "const browse=setTimeout(showAll,240);"
    'addEventListener("message",(event)=>{'
    "const message=event.data;"
    'if(message?.type!=="interax-component-event"||message.topic!=="lecture:cue")return;'
    "clearTimeout(browse);"
    "const payload=message.payload??{};"
    "if(isLoading()){pendingCue=payload;return;}"
    "applyCue(payload);});"
    'addEventListener("DOMContentLoaded",()=>{'
    "if(pendingCue!==null){const cue=pendingCue;pendingCue=null;applyCue(cue);}"
    "else fit();});"
    "if(!isLoading())fit();"
    'addEventListener("load",()=>{fit();setTimeout(fit,400);});'
    'addEventListener("resize",fit);'
    "})();</script>"
)

FENCE_OPEN_RE = re.compile(r"^```[^\n]*\r?\n?")
FENCE_CLOSE_RE = re.compile(r"\r?\n?```$")
RAW_BLOCK_RE = re.compile(
    r"<(?P<tag>style|script)\b[^>]*>.*?</(?P=tag)\s*>",
    re.DOTALL | re.IGNORECASE,
)
UNCLOSED_RAW_BLOCK_RE = re.compile(
    r"<(?:style|script)\b[^>]*>[\s\S]*$",
    re.IGNORECASE,
)
JS_WINDOW_MESSAGE_LISTENER_RE = re.compile(
    r"""
    (?:^|[^.\w$])(?:(?:window|self|globalThis|top|parent)\s*\.\s*)?
    (?:
        addEventListener\s*\(\s*(?:"message"|'message'|`message`)\s*,
        |onmessage\s*=
    )
    """,
    re.VERBOSE,
)
JS_ANY_MESSAGE_LISTENER_RE = re.compile(
    r"""\baddEventListener\s*\(\s*(?:"message"|'message'|`message`)\s*,""",
)
JS_CUE_TOPIC_RE = re.compile(
    r"""["'`](?:lecture[:\-]cue|interax-component-event)["'`]""",
)
CSS_GRADIENT_FN_RE = re.compile(
    r"\b(?:repeating-)?(?:linear|radial|conic)-gradient\s*\(",
    re.IGNORECASE,
)
CSS_HEX_COLOR_RE = re.compile(r"#([0-9a-fA-F]{3,8})\b")
CSS_RGBA_FN_RE = re.compile(
    r"\b(?:rgba?|hsla?)\s*\(([^()]*)\)",
    re.IGNORECASE,
)
CSS_OPAQUE_VAR_RE = re.compile(
    r"\bvar\(\s*(--[A-Za-z0-9_-]+)(?:\s*,\s*([^)]+))?\)",
    re.IGNORECASE,
)
CSS_NON_COLOR_KEYWORDS = frozenset(
    {
        "none",
        "transparent",
        "inherit",
        "initial",
        "unset",
        "revert",
        "currentcolor",
        "auto",
        "cover",
        "contain",
        "repeat",
        "no-repeat",
        "repeat-x",
        "repeat-y",
        "space",
        "round",
        "fixed",
        "scroll",
        "local",
        "border-box",
        "padding-box",
        "content-box",
        "top",
        "bottom",
        "left",
        "right",
        "center",
        "to",
        "at",
        "from",
        "circle",
        "ellipse",
        "closest-side",
        "farthest-side",
        "closest-corner",
        "farthest-corner",
        "in",
        "oklab",
        "oklch",
        "srgb",
        "hsl",
        "hwb",
        "lab",
        "lch",
    }
)
CSS_NAMED_OPAQUE_COLORS = frozenset(
    {
        "black",
        "white",
        "red",
        "green",
        "blue",
        "yellow",
        "orange",
        "purple",
        "pink",
        "brown",
        "gray",
        "grey",
        "silver",
        "maroon",
        "olive",
        "lime",
        "aqua",
        "teal",
        "navy",
        "fuchsia",
        "cyan",
        "magenta",
        "ivory",
        "beige",
        "linen",
        "wheat",
        "tan",
        "gold",
        "coral",
        "crimson",
        "indigo",
        "violet",
        "slate",
        "darkslategray",
        "darkslategrey",
        "midnightblue",
        "snow",
        "ghostwhite",
        "whitesmoke",
        "seashell",
        "oldlace",
        "floralwhite",
        "cornsilk",
        "antiquewhite",
        "papayawhip",
        "blanchedalmond",
        "bisque",
        "moccasin",
        "navajowhite",
        "peachpuff",
        "mistyrose",
        "lavenderblush",
        "aliceblue",
        "azure",
        "mintcream",
        "honeydew",
        "khaki",
        "peru",
        "sienna",
        "saddlebrown",
        "chocolate",
        "firebrick",
        "darkred",
        "darkgreen",
        "darkblue",
        "dimgray",
        "dimgrey",
        "lightgray",
        "lightgrey",
        "darkgray",
        "darkgrey",
    }
)
HTML_OPTIONAL_END_TAGS = frozenset(
    {
        "p",
        "dt",
        "dd",
        "li",
        "option",
        "optgroup",
        "colgroup",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "td",
        "th",
        "rt",
        "rp",
    }
)
PSEUDO_CONDITIONAL_RE = re.compile(
    r":(?:hover|focus|focus-visible|focus-within|active|target|checked|disabled|enabled|not\()"
    r"|\[data-step\b",
    re.IGNORECASE,
)
OVERLAY_OPACITY_THRESHOLD = 0.5
OVERLAY_ALPHA_THRESHOLD = 0.7
HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
DOCTYPE_RE = re.compile(r"<!doctype\b[^>]*>", re.IGNORECASE)
HEAD_BLOCK_RE = re.compile(r"<head\b[^>]*>(.*?)</head\s*>", re.DOTALL | re.IGNORECASE)
OUTER_WRAPPER_TAG_RE = re.compile(r"</?(?:html|head|body)\b[^>]*>", re.IGNORECASE)
HEAD_SECURITY_TAG_RE = re.compile(
    r"<(?:link|base)\b[^>]*>"
    r"|<meta\b[^>]*http-equiv\s*=\s*(?:['\"]\s*(?:refresh|content-security-policy)\s*['\"]"
    r"|(?:refresh|content-security-policy)\b)[^>]*>",
    re.IGNORECASE,
)
JS_IDENTIFIER_RE = re.compile(r"^[A-Za-z_$][\w$]*$")
LEGACY_STAGE_RE = re.compile(
    r'<div\s+class="lecture-canvas-stage"\s+id="lecture-canvas-stage">(.*)</div>\s*</div>\s*'
    r"<script>\(\(\)=>\{const stepCount=",
    re.DOTALL,
)

SRCSET_CANDIDATE_RE = re.compile(
    r"\s*(data:[^,\s]*,[^,\s]*|[^\s,]+)(?:\s+[^,]+)?\s*(?:,|$)",
    re.IGNORECASE,
)
CSS_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
CSS_URL_TOKEN_RE = re.compile(
    r"""url\(\s*(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|([^)]*?))\s*\)""",
    re.IGNORECASE,
)
CSS_IMAGE_SET_RE = re.compile(
    r"(?:-webkit-)?image-set\(((?:[^()]|\([^()]*\))*)\)",
    re.IGNORECASE,
)
CSS_TYPE_FN_RE = re.compile(r"""type\(\s*(?:"[^"]*"|'[^']*')\s*\)""", re.IGNORECASE)
CSS_QUOTED_STR_RE = re.compile(r""""((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'""")
CSS_AT_IMPORT_RE = re.compile(r"@import\b", re.IGNORECASE)
INLINE_HIDDEN_STYLE_RE = re.compile(
    r"(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*hidden)\s*(?:!important)?\s*(?:;|$)",
    re.IGNORECASE,
)
JS_COMMENT_OR_STRING_RE = re.compile(
    r"""
    (?P<string>"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`)
    |(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)
    """,
    re.VERBOSE,
)
JS_FETCH_CALL_RE = re.compile(
    r"(?:^|[^.\w$])(?:(?:window|self|globalThis)\s*\.\s*)?fetch\s*\(",
)
JS_OFFLINE_FETCH_ARG_RE = re.compile(
    r"""^\s*(?:"\s*(?:data|blob):(?:\\.|[^"\\])*"|'\s*(?:data|blob):(?:\\.|[^'\\])*'|`\s*(?:data|blob):(?:\\.|[^`$\\])*`)\s*(?:[,)])""",
    re.IGNORECASE,
)
JS_FETCH_IDENT_ARG_RE = re.compile(r"^\s*([A-Za-z_$][\w$]*)\s*(?:[,)])")
JS_OFFLINE_CONST_DECL_RE = re.compile(
    r"""\bconst\s+([A-Za-z_$][\w$]*)\s*=\s*(?:"(\s*(?:data|blob):(?:\\.|[^"\\])*)"|'(\s*(?:data|blob):(?:\\.|[^'\\])*)'|`(\s*(?:data|blob):(?:\\.|[^`$\\])*)`)\s*(?:[;\n,}]|$)""",
    re.IGNORECASE,
)
JS_NETWORK_API_RE = re.compile(
    r"\b(?:XMLHttpRequest|WebSocket|EventSource|importScripts)\b|\bnavigator\s*\.\s*sendBeacon\b"
)
JS_ANY_IMPORT_RE = re.compile(
    r'(?:^|[^.\w$])import\s*\(|\bimport\b[^;\n]*\bfrom\s*""|\bimport\s*""',
)
JS_DOM_URL_ASSIGN_RE = re.compile(
    r"""
    (?:
        \.\s*(?P<prop>src|href|poster|srcset|action|formaction)\s*=\s*
        |\[\s*['"](?P<bracket>src|href|poster|srcset|action|formaction|xlink:href)['"]\s*\]\s*=\s*
        |\.setAttribute(?:NS)?\s*\([^)]*['"](?P<attr>src|href|xlink:href|poster|srcset|action|formaction)['"]\s*,\s*
        |\blocation\s*\.\s*(?P<loc>assign|replace)\s*\(\s*
        |(?:^|[^.\w$])(?:(?:window|self|globalThis|document)\s*\.\s*)?(?P<loc_assign>location)\s*=\s*
        |\bwindow\s*\.\s*(?P<open>open)\s*\(\s*
    )(?:"(?P<dq>(?:\\.|[^"\\])*)"|'(?P<sq>(?:\\.|[^'\\])*)'|`(?P<bq>(?:\\.|[^`\\])*)`)
    """,
    re.IGNORECASE | re.VERBOSE,
)
JS_STYLE_ASSIGN_RE = re.compile(
    r"""
    (?:
        \.\s*(?:backgroundImage|background|cssText|fill|stroke|filter|clipPath|mask|maskImage|marker|markerStart|markerMid|markerEnd|cursor|listStyleImage|borderImage|borderImageSource|shapeOutside|offsetPath)\s*=\s*
        |\[\s*['"](?:backgroundImage|background|cssText|fill|stroke|filter|clipPath|mask|maskImage|marker|markerStart|markerMid|markerEnd|cursor|listStyleImage|borderImage|borderImageSource|shapeOutside|offsetPath)['"]\s*\]\s*=\s*
        |\.setProperty\s*\(\s*['"][^'"]+['"]\s*,\s*
        |\.setAttribute(?:NS)?\s*\([^)]*['"](?:style|fill|stroke|filter|clip-path|mask|marker|marker-start|marker-mid|marker-end|cursor|shape-outside|offset-path)['"]\s*,\s*
    )(?:"(?P<dq>(?:\\.|[^"\\])*)"|'(?P<sq>(?:\\.|[^'\\])*)'|`(?P<bq>(?:\\.|[^`\\])*)`)
    """,
    re.IGNORECASE | re.VERBOSE,
)
CSS_LENGTH_UNITS_RE = re.compile(
    r"(?:px|%|em|rem|vw|vh|vmin|vmax|svw|svh|dvw|dvh|lvw|lvh|ch|ex|pt|pc|cm|mm|in|q)$",
    re.IGNORECASE,
)
CSS_PATH_FN_RE = re.compile(
    r"""^\s*path\(\s*(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)')\s*\)\s*$""",
    re.IGNORECASE,
)
CSS_RULE_BLOCK_RE = re.compile(r"([^{}@]+)\{([^{}]*)\}")
SVG_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
SVG_PATH_SEP_RE = re.compile(r"[\s,]*")

FRAGMENT_ALLOWED_ATTRS = frozenset({"href", "xlink:href"})
SVG_CSS_URL_ATTRS = frozenset(
    {
        "fill",
        "stroke",
        "filter",
        "clip-path",
        "mask",
        "marker",
        "marker-start",
        "marker-mid",
        "marker-end",
        "cursor",
        "shape-outside",
        "offset-path",
    }
)
SVG_GEOM_CSS_PROPS = frozenset({"r", "rx", "ry", "width", "height", "d", "display", "visibility"})
EXTERNAL_URL_ATTRS = frozenset(
    {
        "src",
        "href",
        "xlink:href",
        "poster",
        "action",
        "formaction",
        "background",
        "ping",
        "cite",
        "manifest",
        "codebase",
        "archive",
        "longdesc",
        "lowsrc",
        "dynsrc",
    }
)
FORBIDDEN_EMBEDDED_TAGS = frozenset(
    {"iframe", "frame", "frameset", "object", "embed", "applet", "portal"}
)
NON_RENDERED_TAGS = frozenset(
    {
        "template",
        "noscript",
        "defs",
        "title",
        "desc",
        "metadata",
        "head",
        "clippath",
        "mask",
        "pattern",
        "symbol",
        "marker",
        "lineargradient",
        "radialgradient",
        "filter",
    }
)
VOID_HTML_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
SVG_GEOMETRIC_TAGS = frozenset(
    {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line", "use", "image"}
)
SVG_TEXT_TAGS = frozenset({"text", "tspan"})
# WHATWG HTML5 foreign-content breakout tags: encountering any of these inside <svg>
# (outside <foreignObject>) forces the HTML5 parser to immediately close </svg> and dump
# the remaining SVG markup as broken raw text below the graphic.
SVG_HTML_BREAKOUT_TAGS = frozenset(
    {
        "b",
        "big",
        "blockquote",
        "body",
        "br",
        "center",
        "code",
        "dd",
        "div",
        "dl",
        "dt",
        "em",
        "embed",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "head",
        "hr",
        "i",
        "img",
        "li",
        "listing",
        "menu",
        "meta",
        "nobr",
        "ol",
        "p",
        "pre",
        "ruby",
        "s",
        "small",
        "span",
        "strong",
        "strike",
        "sub",
        "sup",
        "table",
        "tt",
        "u",
        "ul",
        "var",
    }
)
SVG_HTML_INTEGRATION_TAGS = frozenset({"foreignobject", "desc", "title"})
SVG_FONT_BREAKOUT_ATTRS = frozenset({"color", "face", "size"})
CODE_TEXT_TAGS = frozenset({"code", "pre", "kbd", "samp"})
RAW_LATEX_TEXT_RE = re.compile(
    r"\\\((?:(?!\\\))[^\n]){1,120}\\\)"
    r"|\\\[(?:(?!\\\])[^\n]){1,160}\\\]"
    r"|\$\$[^$\n]{1,160}\$\$"
    r"|(?<![\\$\d])\$(?!\s)(?=[^$\n]*?(?:\\[A-Za-z]+|[=^_{}|]))[^$\n]{1,120}(?<!\s)\$(?!\d)"
    r"|(?<![\\$\dA-Za-z])\$(?:[A-Za-z](?:_[A-Za-z0-9]|\^[A-Za-z0-9])?)\$(?![A-Za-z0-9])"
)
JS_SCRIPT_TYPES = frozenset({"", "text/javascript", "application/javascript", "module"})


class CanvasValidatorError(RuntimeError):
    """Raised when the host Node validator fails unexpectedly rather than rejecting bad JS."""


def _minimal_node_env() -> dict[str, str]:
    """Return a scrubbed environment with only PATH and LANG so no host secrets leak."""
    return {
        "PATH": os.environ.get("PATH", ""),
        "LANG": "C.UTF-8",
    }


@functools.lru_cache(maxsize=8)
def _node_permission_flag(node: str) -> str | None:
    """Detect whether this Node binary accepts --permission or --experimental-permission."""
    env = _minimal_node_env()
    for flag in ("--permission", "--experimental-permission"):
        try:
            probe = subprocess.run(
                [node, flag, "-e", ""],
                capture_output=True,
                env=env,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if probe.returncode == 0:
            return flag
    return None


@functools.lru_cache(maxsize=8)
def _node_supports_no_fetch(node: str) -> bool:
    """Detect whether this Node binary accepts --no-experimental-fetch."""
    try:
        probe = subprocess.run(
            [node, "--no-experimental-fetch", "-e", ""],
            capture_output=True,
            env=_minimal_node_env(),
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return probe.returncode == 0


@functools.lru_cache(maxsize=8)
def _probe_sandbox_prefix(
    node: str,
    unshare: str,
    setpriv: str | None,
    prlimit: str | None,
) -> tuple[str, ...]:
    """Probe the strongest working Linux OS-level namespace/privilege wrapper for Node."""
    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    fsize_guard = (prlimit, "--fsize=0", "--core=0", "--") if prlimit is not None else ()

    candidates: list[tuple[str, ...]] = []
    if setpriv is not None:
        if is_root:
            nobody_priv = (
                setpriv,
                "--reuid=65534",
                "--regid=65534",
                "--clear-groups",
                "--no-new-privs",
                "--bounding-set=-all",
                "--inh-caps=-all",
                "--ambient-caps=-all",
            )
            drop_caps_priv = (
                setpriv,
                "--no-new-privs",
                "--bounding-set=-all",
                "--inh-caps=-all",
                "--ambient-caps=-all",
            )
            if fsize_guard:
                candidates.append((unshare, "-n", "--ipc", "--uts", *fsize_guard, *nobody_priv))
            candidates.append((unshare, "-n", "--ipc", "--uts", *nobody_priv))
            if fsize_guard:
                candidates.append((unshare, "-n", "--ipc", "--uts", *fsize_guard, *drop_caps_priv))
            candidates.append((unshare, "-n", "--ipc", "--uts", *drop_caps_priv))
        if fsize_guard:
            candidates.append(
                (unshare, "-r", "-n", "--ipc", "--uts", *fsize_guard, setpriv, "--no-new-privs")
            )
        candidates.append((unshare, "-r", "-n", "--ipc", "--uts", setpriv, "--no-new-privs"))
    if fsize_guard:
        candidates.append((unshare, "-n", "--ipc", "--uts", *fsize_guard))
    candidates.extend(
        [
            (unshare, "-n", "--ipc", "--uts"),
            (unshare, "-r", "-n", "--ipc", "--uts"),
            (unshare, "-n"),
            (unshare, "-r", "-n"),
        ]
    )

    env = _minimal_node_env()
    with tempfile.TemporaryDirectory(prefix="lecture-canvas-probe-") as probe_dir:
        resolved_probe = Path(probe_dir).resolve()
        os.chmod(resolved_probe, 0o755)
        probe_file = resolved_probe / "probe.js"
        probe_file.write_text("", encoding="utf-8")
        os.chmod(probe_file, 0o644)
        for prefix in candidates:
            try:
                probe = subprocess.run(
                    [*prefix, node, "--check", str(probe_file)],
                    capture_output=True,
                    env=env,
                    cwd=str(resolved_probe),
                    timeout=5,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                continue
            if probe.returncode == 0:
                return prefix
    return ()


def _sandbox_exec_prefix(node: str) -> tuple[str, ...]:
    """Return the strongest working Linux OS-level namespace/privilege wrapper for Node, else ().

    Resolves ``unshare``/``setpriv``/``prlimit`` dynamically so missing tools or PATH changes
    take effect immediately without serving stale cached prefixes.
    """
    if not sys.platform.startswith("linux"):
        return ()
    unshare = shutil.which("unshare")
    if unshare is None:
        return ()
    return _probe_sandbox_prefix(
        node,
        unshare,
        shutil.which("setpriv"),
        shutil.which("prlimit"),
    )


def is_allowed_offline_url(raw_url: str, *, allow_fragment: bool = True) -> bool:
    """Return True iff raw_url is an offline-safe data:, blob:, or optional #id fragment."""
    value = raw_url.strip()
    if not value:
        return False
    lowered = value.lower()
    if lowered.startswith(("data:", "blob:")):
        return True
    if allow_fragment and value.startswith("#"):
        return True
    return False


async def _terminate_process(process: asyncio.subprocess.Process) -> None:
    """Ensure a running child process is killed and reaped without leaking zombies."""
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    await process.wait()


def find_css_external_violation(css_text: str) -> str | None:
    """Return a violation description if CSS references an external or relative URL, else None."""
    cleaned = CSS_COMMENT_RE.sub(" ", css_text)
    if CSS_AT_IMPORT_RE.search(cleaned):
        return "CSS @import is not allowed (canvas must be offline)"
    for match in CSS_URL_TOKEN_RE.finditer(cleaned):
        raw_url = (
            match.group(1)
            if match.group(1) is not None
            else match.group(2)
            if match.group(2) is not None
            else match.group(3)
        )
        if not is_allowed_offline_url(raw_url, allow_fragment=True):
            return (
                "relative or external URL in CSS url(...) is not allowed "
                "(canvas must be offline; use data:, blob:, or #id)"
            )
    for match in CSS_IMAGE_SET_RE.finditer(cleaned):
        args = CSS_URL_TOKEN_RE.sub(" ", match.group(1))
        args = CSS_TYPE_FN_RE.sub(" ", args)
        for quoted in CSS_QUOTED_STR_RE.finditer(args):
            raw_url = quoted.group(1) if quoted.group(1) is not None else quoted.group(2)
            if not is_allowed_offline_url(raw_url, allow_fragment=False):
                return (
                    "relative or external URL in CSS image-set(...) is not allowed "
                    "(canvas must be offline; use data: or blob:)"
                )
    return None


def find_js_duplicate_cue_listener_violation(script_text: str) -> str | None:
    """Return a violation if a canvas script registers its own message listener for host cues."""

    def _keep_strings(match: re.Match[str]) -> str:
        return match.group("string") if match.group("string") is not None else " "

    without_comments = JS_COMMENT_OR_STRING_RE.sub(_keep_strings, script_text)
    if JS_WINDOW_MESSAGE_LISTENER_RE.search(without_comments) or (
        JS_ANY_MESSAGE_LISTENER_RE.search(without_comments)
        and JS_CUE_TOPIC_RE.search(without_comments)
    ):
        return (
            "canvas scripts must not register their own message listener "
            "(host dispatches lecture:cue automatically); "
            "use data-step attributes or window.__lectureCue(step, cue) instead"
        )
    return None


def _split_top_level_css(text: str, delimiter: str = ",") -> list[str]:
    parts: list[str] = []
    start = 0
    depth = 0
    quote = ""
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\" and i + 1 < len(text):
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in {"'", '"'}:
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == delimiter and depth == 0:
            part = text[start:i].strip()
            if part:
                parts.append(part)
            start = i + 1
        i += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_alpha_value(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith("%"):
        try:
            pct = float(cleaned[:-1].strip())
        except ValueError:
            return None
        return max(0.0, min(1.0, pct / 100.0)) if math.isfinite(pct) else None
    try:
        val = float(cleaned)
    except ValueError:
        return None
    return max(0.0, min(1.0, val)) if math.isfinite(val) else None


def _extract_color_alphas(text: str) -> tuple[list[float], bool]:
    """Return (parsed color alphas, saw_transparent_keyword) from a CSS color/gradient segment."""
    alphas: list[float] = []
    saw_transparent = False
    lowered = text.lower()
    if re.search(r"\btransparent\b", lowered):
        saw_transparent = True
        alphas.append(0.0)

    def _consume_rgba(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        alpha: float | None = 1.0
        if "/" in inner:
            alpha = _parse_alpha_value(inner.split("/", 1)[1])
        else:
            args = [part.strip() for part in inner.split(",") if part.strip()]
            if len(args) >= 4:
                alpha = _parse_alpha_value(args[3])
        if alpha is not None:
            alphas.append(alpha)
        return " "

    remainder = CSS_RGBA_FN_RE.sub(_consume_rgba, text)

    def _consume_var(match: re.Match[str]) -> str:
        var_name = match.group(1).lower()
        fallback = (match.group(2) or "").strip()
        if any(hint in var_name for hint in ("soft", "alpha", "tint", "glow", "shadow", "line")):
            return " "
        if fallback:
            fb_alphas, fb_trans = _extract_color_alphas(fallback)
            if fb_trans:
                nonlocal saw_transparent
                saw_transparent = True
            alphas.extend(fb_alphas)
            if fb_alphas:
                return " "
        if any(
            token in var_name
            for token in ("--bg", "--card", "--surface", "--ink", "--accent", "--panel", "--board")
        ):
            alphas.append(1.0)
        return " "

    remainder = CSS_OPAQUE_VAR_RE.sub(_consume_var, remainder)

    def _consume_hex(match: re.Match[str]) -> str:
        digits = match.group(1)
        if len(digits) in {3, 6}:
            alphas.append(1.0)
        elif len(digits) == 4:
            alphas.append(int(digits[3] * 2, 16) / 255.0)
        elif len(digits) == 8:
            alphas.append(int(digits[6:8], 16) / 255.0)
        return " "

    remainder = CSS_HEX_COLOR_RE.sub(_consume_hex, remainder)

    for word in re.findall(r"\b[a-z]+\b", remainder.lower()):
        if word in CSS_NAMED_OPAQUE_COLORS and word not in CSS_NON_COLOR_KEYWORDS:
            alphas.append(1.0)
    return alphas, saw_transparent


def _extract_balanced_call_args(text: str, open_paren_index: int) -> tuple[str, int] | None:
    depth = 1
    idx = open_paren_index + 1
    quote = ""
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if quote:
            if ch == "\\" and idx + 1 < len(text):
                idx += 2
                continue
            if ch == quote:
                quote = ""
            idx += 1
            continue
        if ch in {"'", '"'}:
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        idx += 1
    if depth != 0:
        return None
    return text[open_paren_index + 1 : idx - 1], idx


def _background_layer_is_opaque(layer: str) -> bool:
    """Return True if a single CSS background layer paints a solid/opaque sheet."""
    cleaned = layer.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered in {"none", "transparent", "inherit", "initial", "unset"}:
        return False

    pos = 0
    non_gradient_chunks: list[str] = []
    while pos < len(cleaned):
        match = CSS_GRADIENT_FN_RE.search(cleaned, pos)
        if match is None:
            non_gradient_chunks.append(cleaned[pos:])
            break
        non_gradient_chunks.append(cleaned[pos : match.start()])
        extracted = _extract_balanced_call_args(cleaned, match.end() - 1)
        if extracted is None:
            break
        args_text, next_pos = extracted
        alphas, saw_transparent = _extract_color_alphas(args_text)
        if alphas and not saw_transparent and min(alphas) >= OVERLAY_ALPHA_THRESHOLD:
            return True
        pos = next_pos

    plain_part = CSS_URL_TOKEN_RE.sub(" ", " ".join(non_gradient_chunks))
    plain_alphas, _ = _extract_color_alphas(plain_part)
    return any(alpha >= OVERLAY_ALPHA_THRESHOLD for alpha in plain_alphas)


def _has_opaque_background(decls: dict[str, str]) -> bool:
    bg_color = decls.get("background-color", "").strip()
    if bg_color and _background_layer_is_opaque(bg_color):
        return True
    for prop in ("background", "background-image"):
        raw = decls.get(prop, "").strip()
        if not raw:
            continue
        for layer in _split_top_level_css(raw, ","):
            if _background_layer_is_opaque(layer):
                return True
    return False


def _is_zero_or_negative_edge(value: str | None) -> bool:
    if value is None:
        return False
    parsed = _parse_dimension(value)
    return parsed is not None and parsed <= 0.0


def _covers_axis_length(value: str | None, viewport_px: int) -> bool:
    if not value:
        return False
    cleaned = value.strip().lower()
    if cleaned.endswith("%"):
        parsed = _parse_dimension(cleaned)
        return parsed is not None and parsed >= 90.0
    if cleaned.endswith(("vw", "vh", "dvw", "dvh", "svw", "svh", "lvw", "lvh")):
        parsed = _parse_dimension(cleaned)
        return parsed is not None and parsed >= 90.0
    if cleaned.endswith("px") or re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)", cleaned):
        parsed = _parse_dimension(cleaned)
        return parsed is not None and parsed >= viewport_px * 0.9
    return False


def _is_full_viewport_overlay_decls(decls: dict[str, str]) -> tuple[bool, float]:
    """Return (is_occluding_overlay, z_index) for resolved CSS declarations."""
    if decls.get("display", "").strip().lower() == "none":
        return False, 0.0
    if decls.get("visibility", "").strip().lower() == "hidden":
        return False, 0.0
    opacity_raw = decls.get("opacity")
    if opacity_raw is not None:
        opacity_val = _parse_alpha_value(opacity_raw)
        if opacity_val is not None and opacity_val < OVERLAY_OPACITY_THRESHOLD:
            return False, 0.0
    for cutout_prop in ("mask", "-webkit-mask", "mask-image", "-webkit-mask-image", "clip-path"):
        cutout_val = decls.get(cutout_prop, "").strip().lower()
        if cutout_val and cutout_val not in {"none", "initial", "unset"}:
            return False, 0.0
    position = decls.get("position", "").strip().lower()
    if position not in {"absolute", "fixed"}:
        return False, 0.0
    z_raw = decls.get("z-index", "").strip()
    if not z_raw or z_raw.lower() == "auto":
        return False, 0.0
    try:
        z_val = float(z_raw)
    except ValueError:
        return False, 0.0
    if not math.isfinite(z_val) or z_val <= 0.0:
        return False, 0.0

    covers_viewport = False
    inset_raw = decls.get("inset", "").strip()
    if inset_raw:
        tokens = inset_raw.split()
        if tokens and all(_is_zero_or_negative_edge(tok) for tok in tokens):
            covers_viewport = True
    if not covers_viewport:
        top_ok = _is_zero_or_negative_edge(decls.get("top"))
        left_ok = _is_zero_or_negative_edge(decls.get("left"))
        if top_ok and left_ok:
            if _is_zero_or_negative_edge(decls.get("right")) and _is_zero_or_negative_edge(
                decls.get("bottom")
            ):
                covers_viewport = True
            elif _covers_axis_length(decls.get("width"), CANVAS_WIDTH) and _covers_axis_length(
                decls.get("height"), CANVAS_HEIGHT
            ):
                covers_viewport = True
    if not covers_viewport:
        return False, 0.0
    if not _has_opaque_background(decls):
        return False, 0.0
    return True, z_val


def _compound_matches_element(compound: str, elem: dict[str, object]) -> bool:
    tokens = re.findall(r"[#.][A-Za-z_][\w-]*|[A-Za-z_][\w-]*|\*", compound)
    if not tokens or "".join(tokens) != compound:
        return False
    tag = str(elem.get("tag", ""))
    elem_id = str(elem.get("id", ""))
    raw_classes = elem.get("classes")
    classes = set(raw_classes) if isinstance(raw_classes, list) else set()
    for tok in tokens:
        if tok == "*":
            continue
        if tok.startswith("#"):
            if elem_id != tok[1:]:
                return False
        elif tok.startswith("."):
            if tok[1:] not in classes:
                return False
        elif tok.lower() != tag:
            return False
    return True


def _selector_matches_element(
    selector: str,
    elem_idx: int,
    elements: Sequence[dict[str, object]],
) -> bool:
    """Match a CSS selector chain (supporting descendant and '>' child combinators)."""
    raw_tokens = re.findall(r">|[^\s>]+", selector.strip())
    if not raw_tokens or raw_tokens[0] == ">" or raw_tokens[-1] == ">":
        return False

    def _match_chain(idx: int, tok_pos: int) -> bool:
        if not _compound_matches_element(raw_tokens[tok_pos], elements[idx]):
            return False
        if tok_pos == 0:
            return True
        prev_parent = elements[idx].get("parentIndex")
        parent_idx = prev_parent if isinstance(prev_parent, int) else -1
        if raw_tokens[tok_pos - 1] == ">":
            if tok_pos < 2 or parent_idx < 0:
                return False
            return _match_chain(parent_idx, tok_pos - 2)
        cur = parent_idx
        while cur >= 0:
            if _match_chain(cur, tok_pos - 1):
                return True
            next_parent = elements[cur].get("parentIndex")
            cur = next_parent if isinstance(next_parent, int) else -1
        return False

    return _match_chain(elem_idx, len(raw_tokens) - 1)


def _media_query_is_active_for_canvas(prelude: str) -> bool:
    """Return True when a @media prelude can apply to the default desktop canvas viewport."""
    queries = _split_top_level_css(prelude, ",")
    if not queries:
        return True
    inactive_types = {
        "print",
        "speech",
        "aural",
        "braille",
        "embossed",
        "handheld",
        "projection",
        "tty",
        "tv",
    }
    for raw_query in queries:
        query = " ".join(raw_query.lower().split())
        if not query:
            continue
        negated = query.startswith("not ")
        if negated:
            query = query[4:].strip()
        if query.startswith("only "):
            query = query[5:].strip()
        if not query:
            continue
        first_token = query.split(" ", 1)[0]
        if not first_token.startswith("("):
            if first_token in inactive_types:
                if negated:
                    return True
                continue
            if first_token not in {"all", "screen"}:
                if negated:
                    return True
                continue
            if negated and " and " not in query:
                continue
        features_match = True
        for feat_match in re.finditer(r"\(\s*([a-z-]+)\s*:\s*([^)]+)\)", query):
            feat = feat_match.group(1).strip()
            val = feat_match.group(2).strip()
            if feat in {"max-width", "min-width", "max-height", "min-height"}:
                dim = _parse_dimension(val)
                if dim is not None:
                    limit = CANVAS_WIDTH if "width" in feat else CANVAS_HEIGHT
                    if feat.startswith("max-") and dim < limit:
                        features_match = False
                        break
                    if feat.startswith("min-") and dim > limit:
                        features_match = False
                        break
            elif (
                (feat == "prefers-reduced-motion" and val == "reduce")
                or (feat == "prefers-contrast" and val in {"more", "high"})
                or (feat == "forced-colors" and val == "active")
                or (feat == "hover" and val == "none")
                or (feat == "pointer" and val == "coarse")
            ):
                features_match = False
                break
        if negated:
            features_match = not features_match
        if features_match:
            return True
    return False


def _extract_active_css_for_overlay(css_text: str) -> str:
    """Keep active top-level and active @media CSS rules, stripping inactive at-rule blocks."""
    out: list[str] = []
    pos = 0
    length = len(css_text)
    quote = ""
    while pos < length:
        ch = css_text[pos]
        if quote:
            out.append(ch)
            if ch == "\\" and pos + 1 < length:
                out.append(css_text[pos + 1])
                pos += 2
                continue
            if ch == quote:
                quote = ""
            pos += 1
            continue
        if ch in {"'", '"'}:
            quote = ch
            out.append(ch)
            pos += 1
            continue
        if ch == "@":
            name_match = re.match(r"@([A-Za-z_-]+)", css_text[pos:])
            if name_match is not None:
                at_name = name_match.group(1).lower()
                cursor = pos + len(name_match.group(0))
                inner_quote = ""
                while cursor < length:
                    cur_ch = css_text[cursor]
                    if inner_quote:
                        if cur_ch == "\\" and cursor + 1 < length:
                            cursor += 2
                            continue
                        if cur_ch == inner_quote:
                            inner_quote = ""
                        cursor += 1
                        continue
                    if cur_ch in {"'", '"'}:
                        inner_quote = cur_ch
                        cursor += 1
                        continue
                    if cur_ch in {"{", ";"}:
                        break
                    cursor += 1
                if cursor >= length:
                    break
                if css_text[cursor] == ";":
                    pos = cursor + 1
                    continue
                prelude = css_text[pos + len(name_match.group(0)) : cursor].strip()
                depth = 1
                body_start = cursor + 1
                idx = body_start
                inner_quote = ""
                while idx < length and depth > 0:
                    cur_ch = css_text[idx]
                    if inner_quote:
                        if cur_ch == "\\" and idx + 1 < length:
                            idx += 2
                            continue
                        if cur_ch == inner_quote:
                            inner_quote = ""
                        idx += 1
                        continue
                    if cur_ch in {"'", '"'}:
                        inner_quote = cur_ch
                    elif cur_ch == "{":
                        depth += 1
                    elif cur_ch == "}":
                        depth -= 1
                    idx += 1
                body = css_text[body_start : idx - 1] if depth == 0 else css_text[body_start:]
                if at_name == "media":
                    if _media_query_is_active_for_canvas(prelude):
                        out.append(_extract_active_css_for_overlay(body))
                elif at_name in {"supports", "layer"}:
                    out.append(_extract_active_css_for_overlay(body))
                pos = idx
                continue
        out.append(ch)
        pos += 1
    return "".join(out)


def _decls_use_explicit_viewport_size(decls: dict[str, str]) -> bool:
    """Return True when width and height directly span the viewport (vw/vh or large px)."""
    width_raw = decls.get("width", "").strip().lower()
    height_raw = decls.get("height", "").strip().lower()
    if not width_raw or not height_raw:
        return False

    def _is_viewport_axis(val: str, viewport_px: int) -> bool:
        if val.endswith(("vw", "vh", "dvw", "dvh", "svw", "svh", "lvw", "lvh")):
            parsed = _parse_dimension(val)
            return parsed is not None and parsed >= 90.0
        if val.endswith("px") or re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)", val):
            parsed = _parse_dimension(val)
            return parsed is not None and parsed >= viewport_px * 0.9
        return False

    return _is_viewport_axis(width_raw, CANVAS_WIDTH) and _is_viewport_axis(
        height_raw, CANVAS_HEIGHT
    )


def _axis_is_small_local(value: str | None, viewport_px: int) -> bool:
    """Return True when a CSS length explicitly bounds an axis below full-viewport coverage."""
    if not value:
        return False
    cleaned = value.strip().lower()
    if cleaned in {"auto", "none", "initial", "inherit", "unset", "fit-content", "max-content"}:
        return False
    if cleaned.endswith("%"):
        parsed = _parse_dimension(cleaned)
        return parsed is not None and 0.0 < parsed < 90.0
    if cleaned.endswith(("vw", "vh", "dvw", "dvh", "svw", "svh", "lvw", "lvh")):
        parsed = _parse_dimension(cleaned)
        return parsed is not None and 0.0 < parsed < 90.0
    if cleaned.endswith(("rem", "em")):
        parsed = _parse_dimension(cleaned)
        return parsed is not None and 0.0 < parsed * 16.0 < viewport_px * 0.9
    if cleaned.endswith("px") or re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)", cleaned):
        parsed = _parse_dimension(cleaned)
        return parsed is not None and 0.0 < parsed < viewport_px * 0.9
    return False


def _is_small_local_container(decls: dict[str, str], elem: dict[str, object]) -> bool:
    attrs = elem.get("attrs")
    attr_map = attrs if isinstance(attrs, dict) else {}
    for prop in ("width", "max-width"):
        raw = decls.get(prop) or (
            str(attr_map.get("width", "")) if prop == "width" and "width" in attr_map else None
        )
        if _axis_is_small_local(raw, CANVAS_WIDTH):
            return True
    for prop in ("height", "max-height"):
        raw = decls.get(prop) or (
            str(attr_map.get("height", "")) if prop == "height" and "height" in attr_map else None
        )
        if _axis_is_small_local(raw, CANVAS_HEIGHT):
            return True
    return False


def _has_local_containing_block(
    start_idx: int,
    elements: Sequence[dict[str, object]],
    resolved_decls: Sequence[dict[str, str]],
) -> bool:
    """Return True when an absolute overlay's nearest positioned containing block is local-sized."""
    cur = start_idx
    while 0 <= cur < len(elements):
        decls = resolved_decls[cur]
        pos = decls.get("position", "").strip().lower()
        if pos in {"relative", "absolute", "fixed", "sticky"}:
            return _is_small_local_container(decls, elements[cur])
        parent_raw = elements[cur].get("parentIndex")
        cur = parent_raw if isinstance(parent_raw, int) else -1
    return False


def _collect_overlay_style_rules(
    style_blocks: Sequence[str],
) -> tuple[list[tuple[str, dict[str, str]]], list[tuple[str, str, dict[str, str]]]]:
    """Collect active screen element rules and ::before/::after pseudo rules from <style> blocks."""
    elem_rules: list[tuple[str, dict[str, str]]] = []
    pseudo_rules: list[tuple[str, str, dict[str, str]]] = []
    for block in style_blocks:
        cleaned = _extract_active_css_for_overlay(CSS_COMMENT_RE.sub(" ", block))
        for match in CSS_RULE_BLOCK_RE.finditer(cleaned):
            decls = _parse_css_declarations(match.group(2))
            if not decls:
                continue
            for raw_sel in _split_top_level_css(match.group(1), ","):
                sel = " ".join(raw_sel.split())
                if not sel or PSEUDO_CONDITIONAL_RE.search(sel):
                    continue
                pseudo_match = re.search(r"(::?(?:before|after))$", sel, re.IGNORECASE)
                if pseudo_match is not None:
                    host_sel = sel[: pseudo_match.start()].strip()
                    if host_sel and ":" not in host_sel:
                        pseudo_rules.append((host_sel, pseudo_match.group(1).lower(), decls))
                    continue
                if ":" in sel:
                    continue
                elem_rules.append((sel, decls))
    return elem_rules, pseudo_rules


def _describe_element(elem: dict[str, object]) -> str:
    tag = str(elem.get("tag", "div"))
    elem_id = str(elem.get("id", ""))
    raw_classes = elem.get("classes")
    classes = [str(c) for c in raw_classes] if isinstance(raw_classes, list) else []
    label = f"<{tag}"
    if elem_id:
        label += f' id="{elem_id}"'
    if classes:
        label += f' class="{" ".join(classes)}"'
    return f"{label}>"


def _find_occluding_overlay_violation(inspector: CanvasInspector) -> str | None:
    """Reject full-viewport positive-z opaque overlays that block underlying canvas content."""
    elements = inspector.elements
    if not elements:
        return None
    elem_rules, pseudo_rules = _collect_overlay_style_rules(inspector.style_blocks)
    count = len(elements)
    subtree_text = list(inspector.element_text_lens)
    subtree_visuals = [1 if flag else 0 for flag in inspector.element_has_visual]
    for idx in range(count - 1, -1, -1):
        parent_raw = elements[idx].get("parentIndex")
        parent_idx = parent_raw if isinstance(parent_raw, int) else -1
        if 0 <= parent_idx < count:
            subtree_text[parent_idx] += subtree_text[idx]
            subtree_visuals[parent_idx] += subtree_visuals[idx]

    total_text = sum(inspector.element_text_lens)
    total_visuals = sum(1 for flag in inspector.element_has_visual if flag)

    resolved_decls: list[dict[str, str]] = []
    for idx in range(count):
        decls: dict[str, str] = {}
        for sel, rule_decls in elem_rules:
            if _selector_matches_element(sel, idx, elements):
                decls.update(rule_decls)
        inline_style = inspector.element_inline_styles[idx]
        if inline_style.strip():
            decls.update(_parse_css_declarations(inline_style))
        resolved_decls.append(decls)

    for idx, elem in enumerate(elements):
        if not elem.get("visible") or elem.get("inTemplate") or elem.get("inSvg"):
            continue
        decls = resolved_decls[idx]

        is_overlay, z_val = _is_full_viewport_overlay_decls(decls)
        if is_overlay:
            pos = decls.get("position", "").strip().lower()
            parent_raw = elem.get("parentIndex")
            parent_idx = parent_raw if isinstance(parent_raw, int) else -1
            if (
                pos == "absolute"
                and not _decls_use_explicit_viewport_size(decls)
                and _has_local_containing_block(parent_idx, elements, resolved_decls)
            ):
                is_overlay = False
        if is_overlay:
            carries_primary = subtree_text[idx] >= MIN_PLAIN_TEXT_CHARS or subtree_visuals[idx] > 0
            pointer_none = decls.get("pointer-events", "").strip().lower() == "none"
            has_outside_content = (
                total_text - subtree_text[idx] >= MIN_PLAIN_TEXT_CHARS
                or total_visuals - subtree_visuals[idx] > 0
            )
            if (not carries_primary) or (pointer_none and has_outside_content):
                return (
                    f"full-viewport opaque overlay {_describe_element(elem)} "
                    f"with z-index {z_val:g} would occlude underlying canvas content; "
                    "remove its opaque background, use background: transparent with border only, "
                    "or place background layers below content (z-index <= 0)"
                )

        if pseudo_rules:
            for host_sel, pseudo_name, pseudo_decls in pseudo_rules:
                if "content" not in pseudo_decls:
                    continue
                if _selector_matches_element(host_sel, idx, elements):
                    pseudo_overlay, pseudo_z = _is_full_viewport_overlay_decls(pseudo_decls)
                    if pseudo_overlay:
                        pseudo_pos = pseudo_decls.get("position", "").strip().lower()
                        if (
                            pseudo_pos == "absolute"
                            and not _decls_use_explicit_viewport_size(pseudo_decls)
                            and _has_local_containing_block(idx, elements, resolved_decls)
                        ):
                            continue
                        return (
                            f"full-viewport opaque pseudo-element "
                            f"{_describe_element(elem)}{pseudo_name} "
                            f"with z-index {pseudo_z:g} would occlude underlying canvas content; "
                            "use transparent or low-alpha texture or z-index <= 0"
                        )
    return None


def find_js_network_violation(script_text: str) -> str | None:
    """Return a violation description if JS performs network or external/relative loads."""

    def _keep_strings(match: re.Match[str]) -> str:
        return match.group("string") if match.group("string") is not None else " "

    def _blank_strings_and_comments(match: re.Match[str]) -> str:
        return '""' if match.group("string") is not None else " "

    without_comments = JS_COMMENT_OR_STRING_RE.sub(_keep_strings, script_text)
    code_only = JS_COMMENT_OR_STRING_RE.sub(_blank_strings_and_comments, script_text)

    # Identify const variables bound once in the script to inline data:/blob: literals.
    offline_consts: set[str] = set()
    for decl in JS_OFFLINE_CONST_DECL_RE.finditer(without_comments):
        ident = decl.group(1)
        if len(re.findall(rf"\b{re.escape(ident)}\s*=(?!=)", code_only)) == 1:
            offline_consts.add(ident)

    # Check every fetch(...) call: allow only inline data:/blob: URI literals or const aliases.
    if JS_FETCH_CALL_RE.search(code_only):
        idx = 0
        while True:
            string_or_comment = JS_COMMENT_OR_STRING_RE.search(without_comments, idx)
            fetch_match = JS_FETCH_CALL_RE.search(without_comments, idx)
            if fetch_match is None:
                break
            if string_or_comment is not None and string_or_comment.start() < fetch_match.start():
                idx = string_or_comment.end()
                continue
            rest = without_comments[fetch_match.end() :]
            ident_match = JS_FETCH_IDENT_ARG_RE.match(rest)
            is_allowed_const = ident_match is not None and ident_match.group(1) in offline_consts
            if not is_allowed_const and not JS_OFFLINE_FETCH_ARG_RE.match(rest):
                return (
                    "network request via fetch() is not allowed (canvas must be offline); "
                    "only inline data:/blob: URIs are permitted"
                )
            idx = fetch_match.end()

    api_match = JS_NETWORK_API_RE.search(code_only)
    if api_match is not None:
        return f"network request via {api_match.group(0)} is not allowed (canvas must be offline)"
    if JS_ANY_IMPORT_RE.search(code_only):
        return "external or relative module import is not allowed (canvas must be offline)"
    for dom_match in JS_DOM_URL_ASSIGN_RE.finditer(without_comments):
        attr_name = (
            dom_match.group("prop")
            or dom_match.group("bracket")
            or dom_match.group("attr")
            or dom_match.group("loc")
            or dom_match.group("loc_assign")
            or dom_match.group("open")
            or ""
        ).lower()
        assigned_val = (
            dom_match.group("dq")
            if dom_match.group("dq") is not None
            else dom_match.group("sq")
            if dom_match.group("sq") is not None
            else dom_match.group("bq") or ""
        )
        if attr_name in {"srcset", "imagesrcset"}:
            if assigned_val.strip():
                for candidate in SRCSET_CANDIDATE_RE.finditer(assigned_val):
                    if not is_allowed_offline_url(candidate.group(1), allow_fragment=False):
                        return (
                            "relative or external resource URL in script DOM assignment is not "
                            "allowed (canvas must be offline)"
                        )
            continue
        allow_frag = attr_name in FRAGMENT_ALLOWED_ATTRS
        if attr_name in {"assign", "replace", "open", "location"} or not is_allowed_offline_url(
            assigned_val, allow_fragment=allow_frag
        ):
            return (
                "relative or external resource URL in script DOM assignment is not allowed "
                "(canvas must be offline)"
            )
    for style_match in JS_STYLE_ASSIGN_RE.finditer(without_comments):
        style_val = (
            style_match.group("dq")
            if style_match.group("dq") is not None
            else style_match.group("sq")
            if style_match.group("sq") is not None
            else style_match.group("bq") or ""
        )
        css_issue = find_css_external_violation(style_val)
        if css_issue is not None:
            return (
                "relative or external resource URL in script style assignment is not allowed "
                "(canvas must be offline)"
            )
    return None


def _parse_css_declarations(style_text: str) -> dict[str, str]:
    """Parse CSS property declarations (handling quotes, parens, comments, and !important)."""
    cleaned = CSS_COMMENT_RE.sub(" ", style_text)
    decls: dict[str, str] = {}
    parts: list[str] = []
    start = 0
    depth_paren = 0
    quote = ""
    i = 0
    while i < len(cleaned):
        ch = cleaned[i]
        if quote:
            if ch == "\\" and i + 1 < len(cleaned):
                i += 2
                continue
            if ch == quote:
                quote = ""
            i += 1
            continue
        if ch in {"'", '"'}:
            quote = ch
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == ";" and depth_paren == 0:
            parts.append(cleaned[start:i])
            start = i + 1
        i += 1
    parts.append(cleaned[start:])

    for part in parts:
        if ":" not in part:
            continue
        raw_prop, raw_val = part.split(":", 1)
        prop = raw_prop.strip().lower()
        val = re.sub(r"\s*!important\s*$", "", raw_val.strip(), flags=re.IGNORECASE).strip()
        if prop and val:
            decls[prop] = val
    return decls


def _extract_css_path_d(css_value: str | None) -> str | None:
    if not css_value:
        return None
    match = CSS_PATH_FN_RE.match(css_value)
    if match is None:
        return None
    raw = match.group(1) if match.group(1) is not None else match.group(2)
    return raw.replace('\\"', '"').replace("\\'", "'")


def _path_has_drawable_segment(d: str) -> bool:
    """Return True iff SVG path data contains at least one non-degenerate drawing segment.

    Follows SVG path grammar: commands must begin with M/m, subsequent pairs after M/m are
    implicit L/l segments, and move-only / zero-length / degenerate paths return False.
    """
    length = len(d)
    pos = 0

    def _skip_sep() -> None:
        nonlocal pos
        match = SVG_PATH_SEP_RE.match(d, pos)
        if match is not None:
            pos = match.end()

    def _read_num() -> float | None:
        nonlocal pos
        _skip_sep()
        match = SVG_NUM_RE.match(d, pos)
        if match is None:
            return None
        pos = match.end()
        try:
            val = float(match.group(0))
        except ValueError:
            return None
        return val if math.isfinite(val) else None

    def _read_flag() -> int | None:
        nonlocal pos
        _skip_sep()
        if pos < length and d[pos] in {"0", "1"}:
            flag = int(d[pos])
            pos += 1
            return flag
        return None

    cx = cy = sx = sy = 0.0
    last_ctrl_x = last_ctrl_y = 0.0
    has_moveto = False
    last_cmd = ""

    while pos < length:
        _skip_sep()
        if pos >= length:
            break
        ch = d[pos]
        if ch in "MmLlHhVvCcSsQqTtAaZz":
            cmd = ch
            pos += 1
        elif last_cmd and (ch.isdigit() or ch in "+-."):
            if last_cmd == "M":
                cmd = "L"
            elif last_cmd == "m":
                cmd = "l"
            elif last_cmd in {"Z", "z"}:
                break
            else:
                cmd = last_cmd
        else:
            break

        if not has_moveto and cmd not in {"M", "m"}:
            return False

        if cmd in {"M", "m"}:
            x, y = _read_num(), _read_num()
            if x is None or y is None:
                break
            if cmd == "m" and has_moveto:
                nx, ny = cx + x, cy + y
            else:
                nx, ny = x, y
            cx, cy = nx, ny
            sx, sy = nx, ny
            last_ctrl_x, last_ctrl_y = cx, cy
            has_moveto = True
            last_cmd = cmd
        elif cmd in {"L", "l"}:
            x, y = _read_num(), _read_num()
            if x is None or y is None:
                break
            nx, ny = (cx + x, cy + y) if cmd == "l" else (x, y)
            if nx != cx or ny != cy:
                return True
            cx, cy = nx, ny
            last_ctrl_x, last_ctrl_y = cx, cy
            last_cmd = cmd
        elif cmd in {"H", "h"}:
            x = _read_num()
            if x is None:
                break
            nx = cx + x if cmd == "h" else x
            if nx != cx:
                return True
            cx = nx
            last_ctrl_x, last_ctrl_y = cx, cy
            last_cmd = cmd
        elif cmd in {"V", "v"}:
            y = _read_num()
            if y is None:
                break
            ny = cy + y if cmd == "v" else y
            if ny != cy:
                return True
            cy = ny
            last_ctrl_x, last_ctrl_y = cx, cy
            last_cmd = cmd
        elif cmd in {"C", "c"}:
            vals = (_read_num(), _read_num(), _read_num(), _read_num(), _read_num(), _read_num())
            if any(v is None for v in vals):
                break
            x1, y1, x2, y2, x, y = (v for v in vals if v is not None)
            if cmd == "c":
                ax1, ay1, ax2, ay2, nx, ny = cx + x1, cy + y1, cx + x2, cy + y2, cx + x, cy + y
            else:
                ax1, ay1, ax2, ay2, nx, ny = x1, y1, x2, y2, x, y
            if (ax1, ay1) != (cx, cy) or (ax2, ay2) != (cx, cy) or (nx, ny) != (cx, cy):
                return True
            cx, cy = nx, ny
            last_ctrl_x, last_ctrl_y = ax2, ay2
            last_cmd = cmd
        elif cmd in {"S", "s"}:
            vals = (_read_num(), _read_num(), _read_num(), _read_num())
            if any(v is None for v in vals):
                break
            x2, y2, x, y = (v for v in vals if v is not None)
            rx1, ry1 = (
                (cx * 2.0 - last_ctrl_x, cy * 2.0 - last_ctrl_y) if last_cmd in "CcSs" else (cx, cy)
            )
            if cmd == "s":
                ax2, ay2, nx, ny = cx + x2, cy + y2, cx + x, cy + y
            else:
                ax2, ay2, nx, ny = x2, y2, x, y
            if (rx1, ry1) != (cx, cy) or (ax2, ay2) != (cx, cy) or (nx, ny) != (cx, cy):
                return True
            cx, cy = nx, ny
            last_ctrl_x, last_ctrl_y = ax2, ay2
            last_cmd = cmd
        elif cmd in {"Q", "q"}:
            vals = (_read_num(), _read_num(), _read_num(), _read_num())
            if any(v is None for v in vals):
                break
            x1, y1, x, y = (v for v in vals if v is not None)
            if cmd == "q":
                ax1, ay1, nx, ny = cx + x1, cy + y1, cx + x, cy + y
            else:
                ax1, ay1, nx, ny = x1, y1, x, y
            if (ax1, ay1) != (cx, cy) or (nx, ny) != (cx, cy):
                return True
            cx, cy = nx, ny
            last_ctrl_x, last_ctrl_y = ax1, ay1
            last_cmd = cmd
        elif cmd in {"T", "t"}:
            x, y = _read_num(), _read_num()
            if x is None or y is None:
                break
            rx1, ry1 = (
                (cx * 2.0 - last_ctrl_x, cy * 2.0 - last_ctrl_y) if last_cmd in "QqTt" else (cx, cy)
            )
            nx, ny = (cx + x, cy + y) if cmd == "t" else (x, y)
            if (rx1, ry1) != (cx, cy) or (nx, ny) != (cx, cy):
                return True
            cx, cy = nx, ny
            last_ctrl_x, last_ctrl_y = rx1, ry1
            last_cmd = cmd
        elif cmd in {"A", "a"}:
            rx, ry, rot = _read_num(), _read_num(), _read_num()
            large_arc, sweep = _read_flag(), _read_flag()
            x, y = _read_num(), _read_num()
            if None in (rx, ry, rot, large_arc, sweep, x, y):
                break
            assert x is not None and y is not None
            nx, ny = (cx + x, cy + y) if cmd == "a" else (x, y)
            if nx != cx or ny != cy:
                return True
            cx, cy = nx, ny
            last_ctrl_x, last_ctrl_y = cx, cy
            last_cmd = cmd
        elif cmd in {"Z", "z"}:
            if cx != sx or cy != sy:
                return True
            cx, cy = sx, sy
            last_ctrl_x, last_ctrl_y = cx, cy
            last_cmd = cmd
    return False


def _collect_svg_style_rules(style_blocks: Sequence[str]) -> list[tuple[str, dict[str, str]]]:
    """Extract simple CSS rules from <style> blocks that declare SVG geometry properties."""
    rules: list[tuple[str, dict[str, str]]] = []
    for block in style_blocks:
        cleaned = CSS_COMMENT_RE.sub(" ", block)
        for match in CSS_RULE_BLOCK_RE.finditer(cleaned):
            decls = {
                k: v
                for k, v in _parse_css_declarations(match.group(2)).items()
                if k in SVG_GEOM_CSS_PROPS
            }
            if not decls:
                continue
            for sel in match.group(1).split(","):
                normalized = " ".join(sel.strip().split())
                if normalized:
                    rules.append((normalized, decls))
    return rules


def _selector_matches_svg_shape(selector: str, tag: str, attr_map: dict[str, str]) -> bool:
    """Match simple tag / #id / .class selectors (with optional leading svg ancestor)."""
    parts = [part for part in re.split(r"\s*>\s*|\s+", selector.strip()) if part]
    if not parts:
        return False
    if len(parts) > 2:
        return False
    if len(parts) == 2 and parts[0].lower() != "svg":
        return False
    compound = parts[-1]
    tokens = re.findall(r"[#.][A-Za-z_][\w-]*|[A-Za-z_][\w-]*|\*", compound)
    if not tokens or "".join(tokens) != compound:
        return False
    elem_id = attr_map.get("id", "")
    classes = set(attr_map.get("class", "").split())
    for tok in tokens:
        if tok == "*":
            continue
        if tok.startswith("#"):
            if elem_id != tok[1:]:
                return False
        elif tok.startswith("."):
            if tok[1:] not in classes:
                return False
        elif tok.lower() != tag:
            return False
    return True


def _parse_dimension(value: str | None) -> float | None:
    if value is None:
        return None
    stripped = CSS_LENGTH_UNITS_RE.sub("", value.strip())
    if not stripped:
        return None
    try:
        parsed = float(stripped)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _is_positive_dimension(value: str | None) -> bool:
    parsed = _parse_dimension(value)
    return parsed is not None and parsed > 0.0


def _has_visible_geometry(
    tag: str,
    attr_map: dict[str, str],
    css_rules: Sequence[tuple[str, dict[str, str]]] = (),
) -> bool:
    # CSS cascade: presentation attributes < <style> rules < inline style="...".
    effective: dict[str, str] = {}
    for prop in ("r", "rx", "ry", "width", "height", "d"):
        if prop in attr_map:
            effective[prop] = attr_map[prop]
    for selector, decls in css_rules:
        if _selector_matches_svg_shape(selector, tag, attr_map):
            effective.update(decls)
    inline_decls = _parse_css_declarations(attr_map.get("style", ""))
    for prop in SVG_GEOM_CSS_PROPS:
        if prop in inline_decls:
            effective[prop] = inline_decls[prop]

    if effective.get("display", "").lower() == "none":
        return False
    if effective.get("visibility", "").lower() == "hidden":
        return False

    if tag == "circle":
        return _is_positive_dimension(effective.get("r"))
    if tag == "ellipse":
        # Per SVG 2 §9.4, rx and ry default to auto and inherit the other positive radius;
        # an explicit <= 0 value on either axis collapses the ellipse to non-rendered.
        raw_rx = effective.get("rx")
        raw_ry = effective.get("ry")
        rx_specified = raw_rx is not None and raw_rx.strip().lower() not in {"", "auto"}
        ry_specified = raw_ry is not None and raw_ry.strip().lower() not in {"", "auto"}
        if not rx_specified and not ry_specified:
            return False
        if rx_specified and not _is_positive_dimension(raw_rx):
            return False
        if ry_specified and not _is_positive_dimension(raw_ry):
            return False
        return True
    if tag == "rect":
        return _is_positive_dimension(effective.get("width")) and _is_positive_dimension(
            effective.get("height")
        )
    if tag == "image":
        href = (attr_map.get("href") or attr_map.get("xlink:href") or "").strip()
        return (
            bool(href)
            and _is_positive_dimension(effective.get("width"))
            and _is_positive_dimension(effective.get("height"))
        )
    if tag == "path":
        raw_d = effective.get("d", "")
        if "d" in inline_decls or raw_d.strip().lower().startswith("path("):
            css_d = _extract_css_path_d(raw_d)
            if css_d is not None:
                raw_d = css_d
        return _path_has_drawable_segment(raw_d)
    if tag == "line":
        x1 = _parse_dimension(attr_map.get("x1")) or 0.0
        y1 = _parse_dimension(attr_map.get("y1")) or 0.0
        x2 = _parse_dimension(attr_map.get("x2")) or 0.0
        y2 = _parse_dimension(attr_map.get("y2")) or 0.0
        return x1 != x2 or y1 != y2
    if tag in {"polygon", "polyline"}:
        nums = [float(n) for n in SVG_NUM_RE.findall(attr_map.get("points", ""))]
        pairs = {(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)}
        return len(pairs) >= 2
    if tag == "use":
        return bool((attr_map.get("href") or attr_map.get("xlink:href") or "").strip())
    return True


class CanvasInspector(HTMLParser):
    """Collect visible structural facts and external-resource violations from a canvas fragment."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text_chunks: list[str] = []
        self.visible_markup_chars = 0
        self.has_svg_primitive = False
        self.has_canvas = False
        self.has_data_image = False
        self.requires_canvas_draw = False
        self.element_ids: list[str] = []
        self.canvas_ids: list[str] = []
        self.elements: list[dict[str, object]] = []
        self.element_inline_styles: list[str] = []
        self.element_text_lens: list[int] = []
        self.element_has_visual: list[bool] = []
        self.max_data_step = 0
        self.visible_svg_shapes: list[tuple[str, dict[str, str]]] = []
        self.style_blocks: list[str] = []
        self.js_scripts: list[tuple[str, bool]] = []
        self.violations: list[str] = []
        self.svg_text_depth = 0
        self.hidden_depth = 0
        self.template_depth = 0
        self.code_depth = 0
        # Stack of (tag_name, is_hidden_self, is_svg_text, is_template, elem_index,
        # children_ns, in_svg_xml) tracking explicit HTML / SVG / foreignObject-HTML scopes.
        self.open_tags: list[
            tuple[str, bool, bool, bool, int, Literal["html", "svg", "foreignobject-html"], bool]
        ] = []
        self.active_raw_tag: str | None = None
        self.active_script_type = ""
        self.active_raw_chunks: list[str] = []

    def _is_hidden_element(self, lower: str, attr_map: dict[str, str]) -> bool:
        if lower in NON_RENDERED_TAGS:
            return True
        if "hidden" in attr_map:
            return True
        style_value = attr_map.get("style", "")
        inline_decls = _parse_css_declarations(style_value) if style_value else {}
        if inline_decls.get("display", "").lower() == "none":
            return True
        if inline_decls.get("visibility", "").lower() == "hidden":
            return True
        if style_value and INLINE_HIDDEN_STYLE_RE.search(CSS_COMMENT_RE.sub("", style_value)):
            return True
        if lower == "svg":
            eff_w = inline_decls.get("width", attr_map.get("width"))
            eff_h = inline_decls.get("height", attr_map.get("height"))
            if (
                eff_w is not None
                and eff_w.strip().lower() != "auto"
                and not _is_positive_dimension(eff_w)
            ):
                return True
            if (
                eff_h is not None
                and eff_h.strip().lower() != "auto"
                and not _is_positive_dimension(eff_h)
            ):
                return True
            viewbox = attr_map.get("viewbox", "").strip()
            if viewbox:
                vb_nums = [float(n) for n in SVG_NUM_RE.findall(viewbox)]
                if len(vb_nums) >= 4 and (vb_nums[2] <= 0.0 or vb_nums[3] <= 0.0):
                    return True
        return False

    def finalize_svg_visibility(self) -> None:
        """Resolve visible SVG shapes against collected <style> blocks and inline CSS."""
        if self.has_svg_primitive or not self.visible_svg_shapes:
            return
        css_rules = _collect_svg_style_rules(self.style_blocks)
        for tag, attr_map in self.visible_svg_shapes:
            if _has_visible_geometry(tag, attr_map, css_rules):
                self.has_svg_primitive = True
                return

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        attr_map = {name.lower(): (value or "") for name, value in attrs}
        element_id = attr_map.get("id", "")
        if element_id:
            if JS_IDENTIFIER_RE.match(element_id):
                self.element_ids.append(element_id)
            if lower == "canvas":
                self.canvas_ids.append(element_id)

        if lower in FORBIDDEN_EMBEDDED_TAGS:
            self.violations.append(
                f"embedded <{lower}> element is not allowed (canvas must be offline)"
            )
        elif lower == "meta":
            http_equiv = attr_map.get("http-equiv", "").strip().lower()
            if http_equiv == "refresh":
                self.violations.append(
                    "external navigation via <meta http-equiv=refresh> is not allowed "
                    "(canvas must be offline)"
                )
            elif http_equiv == "content-security-policy":
                self.violations.append(
                    "<meta http-equiv=Content-Security-Policy> is owned by the host and not allowed"
                )

        for name, value in attr_map.items():
            if lower == "script" and name == "src":
                self.violations.append(
                    "external or data <script src=...> is not allowed "
                    "(canvas must be offline; use inline <script> only)"
                )
            elif name in EXTERNAL_URL_ATTRS or (lower == "object" and name == "data"):
                allow_frag = name in FRAGMENT_ALLOWED_ATTRS
                if not is_allowed_offline_url(value, allow_fragment=allow_frag):
                    self.violations.append(
                        f"relative or external URL in <{lower} {name}=...> is not allowed "
                        "(canvas must be offline; use inline SVG, data:, blob:, or #id)"
                    )
            elif name == "srcdoc":
                self.violations.append(
                    f"nested document attribute <{lower} srcdoc=...> is not allowed "
                    "(canvas must be offline)"
                )
            elif name in {"srcset", "imagesrcset"}:
                if value.strip():
                    for candidate in SRCSET_CANDIDATE_RE.finditer(value):
                        if not is_allowed_offline_url(candidate.group(1), allow_fragment=False):
                            self.violations.append(
                                f"relative or external URL in <{lower} {name}=...> is not allowed "
                                "(canvas must be offline; use data: or blob:)"
                            )
                            break
            elif name == "style":
                css_issue = find_css_external_violation(value)
                if css_issue is not None:
                    self.violations.append(css_issue)
            elif name in SVG_CSS_URL_ATTRS:
                css_issue = find_css_external_violation(value)
                if css_issue is not None:
                    self.violations.append(
                        f"relative or external URL in <{lower} {name}=...> is not allowed "
                        "(canvas must be offline; use data:, blob:, or #id)"
                    )
            elif name.startswith("on") and len(name) > 2:
                js_issue = find_js_network_violation(value)
                if js_issue is not None:
                    self.violations.append(js_issue)

        if lower in {"script", "style"}:
            self.active_raw_tag = lower
            raw_type = attr_map.get("type", "").split(";", 1)[0].strip().lower()
            self.active_script_type = raw_type if lower == "script" else ""
            self.active_raw_chunks = []
            return

        is_hidden_self = self._is_hidden_element(lower, attr_map)
        is_visible = self.hidden_depth == 0 and not is_hidden_self
        parent_ns: Literal["html", "svg", "foreignobject-html"] = (
            self.open_tags[-1][5] if self.open_tags else "html"
        )
        is_svg_font_breakout = lower == "font" and bool(
            SVG_FONT_BREAKOUT_ATTRS.intersection(attr_map)
        )
        if parent_ns == "svg" and (lower in SVG_HTML_BREAKOUT_TAGS or is_svg_font_breakout):
            self.violations.append(
                f"HTML tag <{lower}> inside <svg> breaks HTML5 parsing and prematurely "
                "closes </svg>; use <tspan> inside <text>, move HTML outside <svg>, "
                "or wrap HTML inside <foreignObject>"
            )
        if lower == "svg":
            elem_ns: Literal["html", "svg", "foreignobject-html"] = "svg"
            children_ns: Literal["html", "svg", "foreignobject-html"] = "svg"
        elif lower in SVG_HTML_INTEGRATION_TAGS and parent_ns == "svg":
            elem_ns = "svg"
            children_ns = "foreignobject-html"
        else:
            elem_ns = parent_ns
            children_ns = parent_ns
        in_svg_xml = elem_ns == "svg"
        is_svg_text = is_visible and in_svg_xml and lower in SVG_TEXT_TAGS
        is_template = lower == "template"

        parent_index = self.open_tags[-1][4] if self.open_tags else -1
        elem_index = len(self.elements)
        compact_attrs = {k: v for k, v in attr_map.items() if len(v) <= 256}
        self.elements.append(
            {
                "tag": lower,
                "id": element_id,
                "classes": [tok for tok in attr_map.get("class", "").split() if tok],
                "inSvg": in_svg_xml,
                "visible": is_visible,
                "inTemplate": self.template_depth > 0,
                "parentIndex": parent_index,
                "attrs": compact_attrs,
            }
        )
        self.element_inline_styles.append(attr_map.get("style", ""))
        self.element_text_lens.append(0)
        is_visual_self = is_visible and (
            lower == "canvas"
            or (lower == "img" and attr_map.get("src", "").strip().lower().startswith("data:"))
            or (in_svg_xml and lower in SVG_GEOMETRIC_TAGS)
        )
        self.element_has_visual.append(is_visual_self)
        if is_visible and "data-step" in attr_map:
            raw_step = attr_map["data-step"].strip()
            if raw_step.isdigit():
                self.max_data_step = max(self.max_data_step, int(raw_step))

        if lower not in VOID_HTML_TAGS or in_svg_xml:
            self.open_tags.append(
                (
                    lower,
                    is_hidden_self,
                    is_svg_text,
                    is_template,
                    elem_index,
                    children_ns,
                    in_svg_xml,
                )
            )
            if is_hidden_self:
                self.hidden_depth += 1
            if is_svg_text:
                self.svg_text_depth += 1
            if is_template:
                self.template_depth += 1
            if lower in CODE_TEXT_TAGS:
                self.code_depth += 1

        if is_visible:
            self.visible_markup_chars += len(self.get_starttag_text() or f"<{lower}>")
            if in_svg_xml and lower in SVG_GEOMETRIC_TAGS:
                self.visible_svg_shapes.append((lower, attr_map))
            elif lower == "canvas":
                self.has_canvas = True
            elif lower == "img" and attr_map.get("src", "").strip().lower().startswith("data:"):
                self.has_data_image = True

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if self.active_raw_tag == lower:
            content = "".join(self.active_raw_chunks)
            if lower == "style":
                self.style_blocks.append(content)
                css_issue = find_css_external_violation(content)
                if css_issue is not None:
                    self.violations.append(css_issue)
            elif lower == "script":
                if self.active_script_type == "importmap":
                    if content.strip():
                        self.violations.append("importmap is not allowed (canvas must be offline)")
                elif self.active_script_type in JS_SCRIPT_TYPES and content.strip():
                    js_issue = find_js_network_violation(content)
                    if js_issue is not None:
                        self.violations.append(js_issue)
                    cue_issue = find_js_duplicate_cue_listener_violation(content)
                    if cue_issue is not None:
                        self.violations.append(cue_issue)
                    self.js_scripts.append((content, self.active_script_type == "module"))
            self.active_raw_tag = None
            self.active_script_type = ""
            self.active_raw_chunks = []
            return

        top = self.open_tags[-1] if self.open_tags else None
        in_strict_svg = bool(top is not None and (top[5] == "svg" or (top[6] and lower != top[0])))
        if lower in VOID_HTML_TAGS and not in_strict_svg:
            return

        match_idx = next(
            (
                idx
                for idx in range(len(self.open_tags) - 1, -1, -1)
                if self.open_tags[idx][0] == lower
            ),
            -1,
        )
        if in_strict_svg:
            if match_idx == -1:
                self.violations.append(
                    f"canvas fragment is unbalanced: unexpected SVG closing tag </{lower}>"
                )
                return
            if match_idx < len(self.open_tags) - 1:
                skipped = ", ".join(f"<{entry[0]}>" for entry in self.open_tags[match_idx + 1 :])
                self.violations.append(
                    f"canvas fragment is unbalanced: SVG closing tag </{lower}> "
                    f"mismatched unclosed {skipped}"
                )
        elif match_idx != -1 and any(entry[6] for entry in self.open_tags[match_idx + 1 :]):
            skipped = ", ".join(
                f"<{entry[0]}>" for entry in self.open_tags[match_idx + 1 :] if entry[6]
            )
            self.violations.append(
                f"canvas fragment is unbalanced: closing tag </{lower}> "
                f"mismatched unclosed {skipped}"
            )

        if match_idx != -1:
            was_visible_before_pop = self.hidden_depth == 0
            while len(self.open_tags) > match_idx:
                (
                    popped_tag,
                    was_hidden,
                    was_svg_text,
                    was_template,
                    _,
                    _,
                    _,
                ) = self.open_tags.pop()
                if was_hidden and self.hidden_depth > 0:
                    self.hidden_depth -= 1
                if was_svg_text and self.svg_text_depth > 0:
                    self.svg_text_depth -= 1
                if was_template and self.template_depth > 0:
                    self.template_depth -= 1
                if popped_tag in CODE_TEXT_TAGS and self.code_depth > 0:
                    self.code_depth -= 1
            if was_visible_before_pop:
                self.visible_markup_chars += len(lower) + 3

    def handle_data(self, data: str) -> None:
        if self.active_raw_tag is not None:
            self.active_raw_chunks.append(data)
            return
        if self.hidden_depth > 0:
            return
        compact = " ".join(data.split())
        if compact:
            if self.code_depth == 0 and self.template_depth == 0:
                latex_match = RAW_LATEX_TEXT_RE.search(compact)
                if latex_match is not None:
                    self.violations.append(
                        f"raw LaTeX syntax ({latex_match.group(0)[:40]}) is not rendered in "
                        "canvas HTML (no MathJax/KaTeX is loaded); render math with clean "
                        "HTML <sub>/<sup>, Unicode symbols, or SVG <tspan>"
                    )
            self.visible_markup_chars += len(compact)
            if self.open_tags:
                self.element_text_lens[self.open_tags[-1][4]] += len(compact)
            if self.svg_text_depth > 0:
                self.has_svg_primitive = True
        self.text_chunks.append(data)


def sanitize_canvas_fragment(source: str) -> str:
    """Strip markdown fences and outer HTML document wrappers from a canvas fragment.

    Preserves inline style, script, link, base, and refresh/CSP meta elements found inside
    a head block so downstream validation still inspects them and styling/scripts remain intact.
    """
    text = source.strip()
    if text.startswith("```"):
        text = FENCE_OPEN_RE.sub("", text, count=1)
        text = FENCE_CLOSE_RE.sub("", text, count=1).strip()

    sentinel = "\x00CANVAS_RAW_BLOCK_"
    while sentinel in text:
        sentinel += "_"
    saved_blocks: list[str] = []

    def _mask_block(match: re.Match[str]) -> str:
        token = f"{sentinel}{len(saved_blocks)}\x00"
        saved_blocks.append(match.group(0))
        return token

    masked = RAW_BLOCK_RE.sub(_mask_block, text)
    masked = UNCLOSED_RAW_BLOCK_RE.sub(_mask_block, masked)
    masked = DOCTYPE_RE.sub("", masked)

    preserved_token_re = re.compile(
        rf"{re.escape(sentinel)}\d+\x00|{HEAD_SECURITY_TAG_RE.pattern}",
        re.IGNORECASE,
    )

    def _unwrap_head(match: re.Match[str]) -> str:
        kept = preserved_token_re.findall(match.group(1))
        return "\n".join(kept)

    masked = HEAD_BLOCK_RE.sub(_unwrap_head, masked)
    masked = OUTER_WRAPPER_TAG_RE.sub("", masked)

    for index, block in enumerate(saved_blocks):
        masked = masked.replace(f"{sentinel}{index}\x00", block, 1)
    return masked.strip()


def unwrap_canvas_fragment(source: str) -> str:
    """Extract the inner Worker fragment from a host-wrapped canvas, or return source as-is."""
    start = source.find(CANVAS_FRAGMENT_START)
    end = source.rfind(CANVAS_FRAGMENT_END)
    if start != -1 and end != -1 and start < end:
        return source[start + len(CANVAS_FRAGMENT_START) : end]
    legacy = LEGACY_STAGE_RE.search(source)
    if legacy is not None:
        return legacy.group(1)
    return source


def inspect_validated_fragment(source: str) -> tuple[str, CanvasInspector]:
    """Sanitize and statically validate a fragment, returning both text and inspector."""
    fragment = sanitize_canvas_fragment(source)
    inspector = CanvasInspector()
    inspector.feed(fragment)
    unclosed_raw_tag = inspector.active_raw_tag
    trailing_raw = inspector.rawdata
    inspector.close()
    inspector.finalize_svg_visibility()

    if unclosed_raw_tag is not None:
        raise ValueError(
            f"canvas fragment is truncated: unclosed <{unclosed_raw_tag}> tag at end of output"
        )
    if trailing_raw and trailing_raw.lstrip().startswith("<"):
        trimmed_tail = trailing_raw.lstrip()
        snippet = trimmed_tail[:60]
        if trimmed_tail.startswith("<!--"):
            kind = "unclosed HTML comment"
        elif trimmed_tail.startswith("</"):
            kind = "truncated closing tag"
        else:
            kind = "truncated HTML tag or attribute"
        raise ValueError(f"canvas fragment is truncated: {kind} at end of output ({snippet!r})")
    unclosed_tags = [
        entry[0]
        for entry in inspector.open_tags
        if entry[6] or entry[0] not in HTML_OPTIONAL_END_TAGS
    ]
    if unclosed_tags:
        listed = ", ".join(f"<{tag}>" for tag in unclosed_tags)
        raise ValueError(
            f"canvas fragment is truncated or unbalanced: unclosed tags at end of output: {listed}"
        )

    if inspector.violations:
        raise ValueError(inspector.violations[0])

    overlay_issue = _find_occluding_overlay_violation(inspector)
    if overlay_issue is not None:
        raise ValueError(overlay_issue)

    for idx, elem in enumerate(inspector.elements):
        elem["textLen"] = inspector.element_text_lens[idx]
        elem["hasVisual"] = inspector.element_has_visual[idx]

    plain_text = " ".join("".join(inspector.text_chunks).split())
    has_non_canvas_substance = (
        (
            len(plain_text) >= MIN_PLAIN_TEXT_CHARS
            and inspector.visible_markup_chars >= MIN_VISIBLE_DOM_CHARS
        )
        or inspector.has_svg_primitive
        or inspector.has_data_image
    )
    inspector.requires_canvas_draw = inspector.has_canvas and not has_non_canvas_substance
    has_substance = has_non_canvas_substance or (
        inspector.has_canvas and bool(inspector.js_scripts)
    )
    if not has_substance:
        raise ValueError(
            "canvas fragment appears empty (insufficient visible DOM/SVG content): "
            "include visible text, SVG graphics, or a scripted canvas drawing"
        )
    return fragment, inspector


def validate_canvas_fragment(source: str) -> str:
    """Sanitize and statically validate a canvas fragment for content and offline safety.

    Returns the sanitized HTML fragment or raises ValueError when the fragment is blank,
    lacks visible DOM/SVG substance, or references external URLs or network APIs.
    """
    fragment, _ = inspect_validated_fragment(source)
    return fragment


async def check_script_syntax(script: str, is_module: bool) -> str | None:
    """Check JavaScript syntax via node --check; return the error summary or None.

    Fails closed with CanvasValidatorError when the Node runtime is unavailable.
    """
    node = shutil.which("node")
    if node is None:
        raise CanvasValidatorError(
            "Node.js runtime is required to validate canvas scripts "
            "but 'node' was not found in PATH"
        )
    sandbox_prefix = _sandbox_exec_prefix(node)
    if not sandbox_prefix:
        raise CanvasValidatorError(
            "OS-level network/namespace isolation (unshare) is required to validate "
            "untrusted canvas scripts, but no working isolation wrapper is available"
        )
    perm_flag = _node_permission_flag(node)
    with tempfile.TemporaryDirectory(prefix="lecture-canvas-") as folder:
        resolved_folder = Path(folder).resolve()
        os.chmod(resolved_folder, 0o755)
        path = resolved_folder / ("canvas.mjs" if is_module else "canvas.js")
        path.write_text(script, encoding="utf-8")
        os.chmod(path, 0o644)
        cmd: list[str] = [
            *sandbox_prefix,
            node,
            *((perm_flag, f"--allow-fs-read={resolved_folder}") if perm_flag else ()),
            "--check",
            str(path),
        ]
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            env=_minimal_node_env(),
            cwd=str(resolved_folder),
        )
        try:
            _, stderr = await asyncio.wait_for(
                process.communicate(),
                NODE_SYNTAX_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as error:
            await _terminate_process(process)
            raise ValueError("canvas script syntax check timed out") from error
        except BaseException:
            await _terminate_process(process)
            raise
    if process.returncode == 0:
        return None
    lines = [line for line in stderr.decode("utf-8", "replace").splitlines() if "Error" in line]
    return lines[0].strip() if lines else "the script does not parse"


async def dry_run_scripts(
    element_ids: Sequence[str],
    scripts: Sequence[tuple[str, bool] | str],
    *,
    canvas_ids: Sequence[str] = (),
    elements: Sequence[dict[str, object]] | None = None,
    style_blocks: Sequence[str] = (),
    require_canvas_draw: bool = False,
    last_step: int = 0,
) -> str | None:
    """Dry-run inline classic and module scripts in an OS/permission-isolated Node sandbox.

    Returns the thrown script error message (exit code 3) or None on clean pass (exit code 0).
    Raises ValueError on timeout, or CanvasValidatorError when Node or the sandbox fails.
    """
    if not scripts:
        if require_canvas_draw:
            return "canvas element has no inline script to draw visible graphics"
        return None
    node = shutil.which("node")
    if node is None:
        raise CanvasValidatorError(
            "Node.js runtime is required to dry-run canvas scripts but 'node' was not found in PATH"
        )
    if not DRY_RUN_HARNESS_PATH.is_file():
        raise CanvasValidatorError(f"canvas dry-run harness missing: {DRY_RUN_HARNESS_PATH}")
    perm_flag = _node_permission_flag(node)
    if perm_flag is None:
        raise CanvasValidatorError(
            "Node permission sandbox (--permission / --experimental-permission) is unavailable"
        )
    sandbox_prefix = _sandbox_exec_prefix(node)
    if not sandbox_prefix:
        raise CanvasValidatorError(
            "OS-level network/namespace isolation (unshare) is required to dry-run "
            "untrusted canvas scripts, but no working isolation wrapper is available"
        )
    no_fetch = _node_supports_no_fetch(node)

    normalized: list[tuple[str, bool]] = [
        entry if isinstance(entry, tuple) else (entry, False) for entry in scripts
    ]
    with tempfile.TemporaryDirectory(prefix="lecture-canvas-") as folder:
        resolved_folder = Path(folder).resolve()
        os.chmod(resolved_folder, 0o755)
        harness_copy = resolved_folder / "canvas_dry_run.mjs"
        harness_copy.write_text(DRY_RUN_HARNESS_PATH.read_text(encoding="utf-8"), encoding="utf-8")
        os.chmod(harness_copy, 0o644)
        manifest_scripts: list[dict[str, object]] = []
        for index, (script, is_module) in enumerate(normalized):
            ext = "mjs" if is_module else "js"
            path = resolved_folder / f"canvas-{index}.{ext}"
            path.write_text(script, encoding="utf-8")
            os.chmod(path, 0o644)
            manifest_scripts.append({"path": str(path), "isModule": is_module})
        manifest_path = resolved_folder / "manifest.json"
        manifest_payload: dict[str, object] = {
            "ids": list(element_ids),
            "canvasIds": list(canvas_ids),
            "requireCanvasDraw": require_canvas_draw,
            "lastStep": max(0, last_step),
            "scripts": manifest_scripts,
        }
        if elements is not None:
            manifest_payload["elements"] = list(elements)
        if style_blocks:
            manifest_payload["styleBlocks"] = list(style_blocks)
        manifest_path.write_text(
            json.dumps(manifest_payload),
            encoding="utf-8",
        )
        os.chmod(manifest_path, 0o644)
        cmd: list[str] = [
            *sandbox_prefix,
            node,
            perm_flag,
            f"--allow-fs-read={resolved_folder}",
            *(("--no-experimental-fetch",) if no_fetch else ()),
            "--disallow-code-generation-from-strings",
            "--experimental-vm-modules",
            "--max-old-space-size=128",
            str(harness_copy),
            str(manifest_path),
        ]
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            env=_minimal_node_env(),
            cwd=str(resolved_folder),
        )
        try:
            _, stderr = await asyncio.wait_for(
                process.communicate(),
                NODE_DRY_RUN_TIMEOUT_SECONDS,
            )
        except asyncio.TimeoutError as error:
            await _terminate_process(process)
            raise ValueError("canvas script dry-run timed out (possible infinite loop)") from error
        except BaseException:
            await _terminate_process(process)
            raise

    decoded = stderr.decode("utf-8", "replace").strip()
    if process.returncode == 0:
        return None
    if process.returncode == 3:
        lines = [line.strip() for line in decoded.splitlines() if line.strip()]
        return lines[-1] if lines else "canvas script threw an error during dry run"
    detail = decoded.splitlines()[-1].strip() if decoded else "no stderr output"
    raise CanvasValidatorError(
        f"canvas dry-run validator failed unexpectedly (exit {process.returncode}): {detail}"
    )


async def checked_canvas(source: str, *, step_count: int | None = None) -> str:
    """Run static validation plus sandboxed Node syntax and dry-run checks on a canvas fragment.

    Returns the sanitized HTML fragment or raises ValueError describing the first defect.
    """
    fragment, inspector = inspect_validated_fragment(source)
    for script, is_module in inspector.js_scripts:
        fault = await check_script_syntax(script, is_module)
        if fault is not None:
            raise ValueError(f"canvas script syntax error: {fault}")
    if inspector.js_scripts:
        from_steps = (step_count - 1) if (step_count is not None and step_count > 0) else 0
        last_step = min(20, max(from_steps, inspector.max_data_step))
        thrown = await dry_run_scripts(
            inspector.element_ids,
            inspector.js_scripts,
            canvas_ids=inspector.canvas_ids,
            elements=inspector.elements,
            style_blocks=inspector.style_blocks,
            require_canvas_draw=inspector.requires_canvas_draw,
            last_step=last_step,
        )
        if thrown is not None:
            raise ValueError(f"canvas script runtime error during dry run: {thrown}")
    return fragment


def wrap_canvas(fragment: str, *, theme_css: str, step_count: int = 0) -> str:
    """Wrap a validated canvas fragment with offline CSP, theme CSS, cue bridge, fade-in, and fit.

    Raises ValueError when step_count is negative.
    """
    if step_count < 0:
        raise ValueError(f"step_count must be non-negative, got {step_count}")

    trimmed_theme = theme_css.strip()
    if trimmed_theme and "{" not in trimmed_theme:
        theme_block = f":root {{\n{trimmed_theme}\n}}"
    else:
        theme_block = trimmed_theme

    theme_style = f'<style id="lecture-canvas-theme">{theme_block}</style>' if theme_block else ""
    host_style = f'<style id="lecture-canvas-host">{CANVAS_HOST_CSS}</style>'
    runtime_script = CANVAS_RUNTIME_SCRIPT_TEMPLATE.replace("__STEP_COUNT__", str(step_count))
    return (
        f"{CANVAS_CSP_META}"
        f"{theme_style}"
        f"{host_style}"
        f"{CANVAS_ERROR_GUARD}"
        f"{runtime_script}"
        f'<div class="lecture-canvas-root" id="lecture-canvas-root" '
        f'data-step-count="{step_count}">'
        f'<div class="lecture-canvas-stage" id="lecture-canvas-stage">'
        f"{CANVAS_FRAGMENT_START}{fragment}{CANVAS_FRAGMENT_END}"
        "</div>"
        "</div>"
    )
