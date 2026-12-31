from __future__ import annotations

import asyncio
import atexit
import html as html_lib
import logging
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import weakref
from collections.abc import Coroutine
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from interax_live_lecture.canvas_guard import CANVAS_HEIGHT, CANVAS_WIDTH

if TYPE_CHECKING:
    from playwright.async_api import Browser, Playwright

    from interax_live_lecture.canvas_driver import CanvasPlaywright

logger = logging.getLogger(__name__)

LAYOUT_GATE_TIMEOUT_SECONDS = 4.5
LAYOUT_GATE_MIN_BUDGET_SECONDS = 0.4
LAYOUT_GATE_MAX_CONCURRENCY = 2
LAYOUT_GATE_IDLE_TIMEOUT_SECONDS = 60.0
PLAYWRIGHT_START_TIMEOUT_SECONDS = 5.0
BROWSER_CLOSE_TIMEOUT_SECONDS = 1.0
LAYOUT_GATE_ENV = "INTERAX_CANVAS_LAYOUT_GATE"

LayoutGateStatus = Literal[
    "disabled",
    "passed",
    "failed",
    "unavailable",
    "budget_exhausted",
]


@dataclass(frozen=True)
class LayoutGateResult:
    """Explicit outcome of a real-Chromium canvas geometry check."""

    status: LayoutGateStatus
    defects: tuple[str, ...] = ()
    reason: str = ""


# Real-DOM geometric audit executed inside a sandboxed 1280x720 <iframe sandbox="allow-scripts">
# matching the production component_frame() constraints.
_LAYOUT_AUDIT_JS = r"""async (stepCount) => {
  const W = __CANVAS_WIDTH__;
  const H = __CANVAS_HEIGHT__;
  const stage = document.getElementById('lecture-canvas-stage') || document.body;

  // Snap CSS transitions/animations so stepped opacity/layout checks see steady state.
  const noAnim = document.createElement('style');
  noAnim.textContent =
    '*,*::before,*::after{transition:none!important;' +
    'animation-duration:0s!important;animation-delay:0s!important;}';
  document.head.appendChild(noAnim);

  const waitFrames = () =>
    new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        resolve();
      };
      const timer = setTimeout(finish, 90);
      if (typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() =>
          requestAnimationFrame(() => {
            clearTimeout(timer);
            finish();
          }),
        );
      } else {
        clearTimeout(timer);
        finish();
      }
    });

  const parseAlpha = (color) => {
    if (!color || color === 'none' || color === 'transparent') return 0;
    const m = color.match(/rgba?\(\s*[\d.]+\s*,\s*[\d.]+\s*,\s*[\d.]+(?:\s*,\s*([\d.]+))?\s*\)/i);
    if (m) return m[1] === undefined ? 1 : parseFloat(m[1]);
    return 1;
  };

  const cumulativeOpacity = (el) => {
    let cur = el;
    let eff = 1;
    while (cur && cur.nodeType === 1) {
      const op = parseFloat(getComputedStyle(cur).opacity);
      if (Number.isFinite(op)) eff *= op;
      if (cur === stage || cur === document.body) break;
      cur = cur.parentElement;
    }
    return eff;
  };

  const effectiveFillAlpha = (el) => {
    const cs = getComputedStyle(el);
    const base = parseAlpha(cs.fill);
    const fo = parseFloat(cs.fillOpacity);
    return base * (Number.isFinite(fo) ? fo : 1);
  };

  const effectivePaintAlpha = (el) => effectiveFillAlpha(el) * cumulativeOpacity(el);

  const isVisibleEl = (el, minOpacity = 0.12) => {
    if (!el || el.nodeType !== 1) return false;
    let cur = el;
    let effOpacity = 1;
    while (cur && cur.nodeType === 1) {
      const cs = getComputedStyle(cur);
      if (cs.display === 'none' || cs.visibility === 'hidden') return false;
      const op = parseFloat(cs.opacity);
      if (Number.isFinite(op)) effOpacity *= op;
      if (effOpacity < minOpacity) return false;
      if (cur === stage || cur === document.body) break;
      cur = cur.parentElement;
    }
    return true;
  };

  const inspectCurrentState = (stepLabel) => {
    const defects = [];
    const seen = new Set();
    const push = (key, msg) => {
      if (seen.has(key) || defects.length >= 8) return;
      seen.add(key);
      defects.push(`[${stepLabel}] ${msg}`);
    };

    const canvasErr = document.documentElement.getAttribute('data-canvas-error');
    if (canvasErr) {
      push('runtime_err', `Canvas threw runtime error in Chromium: ${canvasErr.slice(0, 140)}`);
    }

    // 1. Detect HTML5 foreign-content breakout out of <svg>: only flag SVG-only tags that
    // escaped outside <svg> into the HTML namespace (never flag normal prose after an icon <svg>).
    const brokenSvgTags = new Set([
      'G', 'PATH', 'RECT', 'CIRCLE', 'ELLIPSE', 'LINE', 'POLYGON', 'POLYLINE', 'TEXT', 'TSPAN',
    ]);
    for (const el of stage.querySelectorAll('*')) {
      if (
        el.namespaceURI === 'http://www.w3.org/1999/xhtml' &&
        brokenSvgTags.has(el.tagName)
      ) {
        const leakTag = el.tagName.toLowerCase();
        push(
          'svg_breakout',
          `SVG appears prematurely closed; <${leakTag}> leaked outside <svg>`,
        );
        break;
      }
    }

    // 2. Invisible SVG <text> (including fill-opacity: 0), while allowing parent <text fill="none">
    // when every visible non-empty child <tspan> sets an explicit readable fill.
    for (const t of stage.querySelectorAll('svg text')) {
      const txt = (t.textContent || '').trim();
      if (!txt || !isVisibleEl(t, 0.18)) continue;
      const r = t.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) continue;

      const directText = Array.from(t.childNodes)
        .filter((n) => n.nodeType === 3)
        .map((n) => (n.textContent || '').trim())
        .join('');
      const leafTspans = Array.from(t.querySelectorAll('tspan')).filter((sp) => {
        if (!isVisibleEl(sp, 0.18)) return false;
        const ownText = Array.from(sp.childNodes)
          .filter((n) => n.nodeType === 3)
          .map((n) => (n.textContent || '').trim())
          .join('');
        return ownText.length > 0;
      });

      let invisibleLabel = null;
      let invisibleDetail = '';
      if (directText.length > 0 || leafTspans.length === 0) {
        if (effectiveFillAlpha(t) < 0.08) {
          const cs = getComputedStyle(t);
          invisibleLabel = (directText || txt).slice(0, 28);
          invisibleDetail = `fill=${cs.fill}, fill-opacity=${cs.fillOpacity}`;
        }
      }
      if (!invisibleLabel && leafTspans.length > 0) {
        for (const sp of leafTspans) {
          if (effectiveFillAlpha(sp) < 0.08) {
            const cs = getComputedStyle(sp);
            const own = Array.from(sp.childNodes)
              .filter((n) => n.nodeType === 3)
              .map((n) => (n.textContent || '').trim())
              .join('');
            invisibleLabel = (own || sp.textContent || '').trim().slice(0, 28);
            invisibleDetail = `fill=${cs.fill}, fill-opacity=${cs.fillOpacity}`;
            break;
          }
        }
      }
      if (invisibleLabel) {
        push(
          `svg_invis:${invisibleLabel.slice(0, 16)}`,
          `SVG text "${invisibleLabel}" has invisible fill (${invisibleDetail})`,
        );
      }
    }

    // 3. Collect exact visible text leaf bounding boxes (Range for HTML, BBox for SVG <text>).
    const textBoxes = [];
    const walker = document.createTreeWalker(
      stage,
      NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT,
      {
        acceptNode(node) {
          if (node.nodeType === 1) {
            const tag = node.tagName.toLowerCase();
            if (['script', 'style', 'defs', 'title', 'desc'].includes(tag)) {
              return NodeFilter.FILTER_REJECT;
            }
            if (tag === 'text' && node.namespaceURI === 'http://www.w3.org/2000/svg') {
              return NodeFilter.FILTER_ACCEPT;
            }
            return NodeFilter.FILTER_SKIP;
          }
          return NodeFilter.FILTER_ACCEPT;
        },
      },
    );
    let node;
    while ((node = walker.nextNode())) {
      if (node.nodeType === 1) {
        const txt = (node.textContent || '').trim();
        if (!txt || !isVisibleEl(node, 0.2)) continue;
        const r = node.getBoundingClientRect();
        if (r.width < 4 || r.height < 6) continue;
        textBoxes.push({ el: node, kind: 'svg', txt: txt.slice(0, 32), r });
      } else {
        const parent = node.parentElement;
        if (!parent || parent.namespaceURI === 'http://www.w3.org/2000/svg') continue;
        const txt = (node.textContent || '').replace(/\s+/g, ' ').trim();
        if (!txt || !isVisibleEl(parent, 0.2)) continue;
        const range = document.createRange();
        range.selectNodeContents(node);
        const rects = Array.from(range.getClientRects()).filter(
          (r) => r.width >= 4 && r.height >= 6,
        );
        for (const r of rects) {
          textBoxes.push({
            el: parent, kind: 'html', txt: txt.slice(0, 32), r, lineRects: rects,
          });
        }
      }
    }

    // 4. Viewport clipping, SVG edge clipping, and HTML card/box text overflow.
    const findBorderedBox = (el) => {
      let cur = el;
      while (cur && cur !== stage && cur !== document.body) {
        const cs = getComputedStyle(cur);
        if (cs.display !== 'inline') {
          const r = cur.getBoundingClientRect();
          const hasBg = parseAlpha(cs.backgroundColor) >= 0.45;
          const bw =
            (parseFloat(cs.borderTopWidth) || 0) +
            (parseFloat(cs.borderBottomWidth) || 0) +
            (parseFloat(cs.borderLeftWidth) || 0) +
            (parseFloat(cs.borderRightWidth) || 0);
          const sized = r.width >= 40 && r.height >= 24 && r.width < W - 40 && r.height < H - 40;
          if ((hasBg || bw >= 1) && sized) {
            return { el: cur, cs, r };
          }
        }
        cur = cur.parentElement;
      }
      return null;
    };

    const scrollOverflow = new Set(['auto', 'scroll']);
    const hiddenOverflow = new Set(['hidden', 'clip']);
    const singleLine = new Set(['nowrap', 'pre']);
    const textFlowsFrom = (tb, el, rejectOffset = null) => {
      if (tb.kind !== 'html') return false;
      for (let parent = tb.el; parent && parent !== el; parent = parent.parentElement) {
        const cs = getComputedStyle(parent);
        if (cs.position === 'absolute' || cs.position === 'fixed') return false;
        if (cs.display !== 'inline' && cs.display !== 'contents') return false;
        if (rejectOffset && (
          cs.transform !== 'none' || cs.translate !== 'none'
          || (rejectOffset === 'x' && [cs.marginLeft, cs.marginRight]
            .some((value) => Math.abs(parseFloat(value)) > 0))
          || (cs.position !== 'static'
            && (rejectOffset === 'x' ? [cs.left, cs.right] : [cs.top, cs.bottom])
              .some((value) => Math.abs(parseFloat(value)) > 0))
        )) return false;
      }
      return true;
    };
    const ellipsisLines = new Map();
    const inlineStart = (rect, rtl) => rtl ? -rect.right : rect.left;
    const inlineEnd = (rect, rtl) => rtl ? -rect.left : rect.right;
    const hasIntentionalOverflowX = (tb, el, cs, r) => {
      if (scrollOverflow.has(cs.overflowX)) return true;
      if (!hiddenOverflow.has(cs.overflowX) || cs.textOverflow !== 'ellipsis') return false;

      const rtl = cs.direction === 'rtl';
      const scaleX = el.offsetWidth ? r.width / el.offsetWidth : 1;
      const left = r.left + el.clientLeft * scaleX;
      const right = left + el.clientWidth * scaleX;
      const start = rtl ? -right : left;
      const end = rtl ? -left : right;
      if (inlineStart(tb.r, rtl) < start || inlineEnd(tb.r, rtl) <= end) return false;
      // Text entirely beyond the edge must be a continuation of the inline flow.
      if (!textFlowsFrom(tb, el, inlineStart(tb.r, rtl) >= end ? 'x' : null)) return false;
      if (!ellipsisLines.has(el)) {
        const visibleFlow = textBoxes.filter((box) => el.contains(box.el)
          && textFlowsFrom(box, el) && box.r.top >= r.top && box.r.bottom <= r.bottom
          && inlineStart(box.r, rtl) >= start && inlineStart(box.r, rtl) < end);
        if (singleLine.has(cs.whiteSpace)) {
          // The ellipsis can fall exactly between spans, leaving no shortened Range rect.
          ellipsisLines.set(el, visibleFlow);
        } else {
          // Chromium returns both a full and a shortened rect when it ellipsizes a word.
          ellipsisLines.set(el, visibleFlow.filter((box) => inlineEnd(box.r, rtl) > end
            && box.lineRects.some((short) => short.top === box.r.top
              && inlineStart(short, rtl) === inlineStart(box.r, rtl)
              && inlineEnd(short, rtl) <= end)));
        }
      }
      return ellipsisLines.get(el).some((box) => box === tb || (
        singleLine.has(cs.whiteSpace)
        && box.r.top < tb.r.bottom && box.r.bottom > tb.r.top
      ));
    };
    const clampHeights = new Map();
    const measureClamp = (el) => {
      // Chromium reports flow-root for an active clamp and can fit the ellipsis
      // without a second Range rect. Compare intrinsic heights to distinguish
      // an effective clamp from a fixed-height box with an ignored clamp.
      const style = el.getAttribute('style');
      try {
        el.style.setProperty('height', 'max-content', 'important');
        el.style.setProperty('max-height', 'none', 'important');
        el.style.setProperty('min-height', '0', 'important');
        const height = el.getBoundingClientRect().height;
        el.style.setProperty('-webkit-line-clamp', 'none', 'important');
        return el.getBoundingClientRect().height > height ? height : null;
      } finally {
        if (style === null) el.removeAttribute('style');
        else el.setAttribute('style', style);
      }
    };
    const hasIntentionalOverflowY = (tb, el, cs, r) => {
      if (scrollOverflow.has(cs.overflowY)) return true;
      if (!hiddenOverflow.has(cs.overflowY) || cs.webkitBoxOrient !== 'vertical'
          || !(Number(cs.webkitLineClamp) > 0) || !textFlowsFrom(tb, el, 'y')
          || tb.r.bottom <= r.bottom || tb.r.left < r.left || tb.r.left >= r.right) return false;
      if (!clampHeights.has(el)) clampHeights.set(el, measureClamp(el));
      const height = clampHeights.get(el);
      // Glyphs can extend just above or below their line box.
      return height !== null && (tb.r.top + tb.r.bottom) / 2 >= r.top + height;
    };
    const textRectWithin = (tb, boundary, intentionalOnly = false) => {
      const { left, right, top, bottom } = tb.r;
      const rect = { left, right, top, bottom };
      for (let el = tb.el; el && el !== boundary && el !== stage; el = el.parentElement) {
        const cs = getComputedStyle(el);
        if (el instanceof HTMLElement) {
          if (cs.display === 'inline' || cs.display === 'contents') continue;
        } else if (!(el instanceof SVGSVGElement)) continue;
        const r = el.getBoundingClientRect();
        const clipsX = hasIntentionalOverflowX(tb, el, cs, r)
          || (!intentionalOnly && hiddenOverflow.has(cs.overflowX));
        const clipsY = hasIntentionalOverflowY(tb, el, cs, r)
          || (!intentionalOnly && hiddenOverflow.has(cs.overflowY));
        if (!clipsX && !clipsY) continue;
        if (clipsX) {
          rect.left = Math.max(rect.left, r.left);
          rect.right = Math.min(rect.right, r.right);
        }
        if (clipsY) {
          rect.top = Math.max(rect.top, r.top);
          rect.bottom = Math.min(rect.bottom, r.bottom);
        }
        if (rect.left >= rect.right || rect.top >= rect.bottom) return null;
      }
      return rect;
    };

    for (const tb of textBoxes) {
      const visible = textRectWithin(tb, stage, true);
      const r = tb.r;
      if (visible && (
        visible.right > W + 8 || visible.bottom > H + 8 || visible.left < -8 || visible.top < -8
      )) {
        const coords = [visible.left, visible.top, visible.right, visible.bottom]
          .map((v) => Math.round(v)).join(',');
        push(
          `clip:${tb.txt.slice(0, 14)}`,
          `Text "${tb.txt}" extends outside 1280x720 viewport (${coords})`,
        );
      }
      if (tb.kind === 'svg') {
        const ownerSvg = tb.el.ownerSVGElement;
        if (ownerSvg && getComputedStyle(ownerSvg).overflow !== 'visible') {
          const sr = ownerSvg.getBoundingClientRect();
          if (
            sr.width >= 60 &&
            sr.height >= 40 &&
            (r.left < sr.left - 14 ||
              r.right > sr.right + 14 ||
              r.top < sr.top - 10 ||
              r.bottom > sr.bottom + 10)
          ) {
            push(
              `svg_edge:${tb.txt.slice(0, 14)}`,
              `SVG text "${tb.txt}" is clipped at the edge of its <svg> viewBox`,
            );
          }
        }
      }
      if (tb.kind === 'html') {
        const box = findBorderedBox(tb.el);
        if (box) {
          const text = textRectWithin(tb, box.el);
          if (!text) continue;
          const br = box.r;
          const overBottom = hasIntentionalOverflowY(tb, box.el, box.cs, br)
            ? 0 : text.bottom - br.bottom;
          const overRight = hasIntentionalOverflowX(tb, box.el, box.cs, br)
            ? 0 : text.right - br.right;
          if (overBottom > 6 || overRight > 10) {
            const cls = box.el.className && String(box.el.className).slice(0, 24);
            const boxId = box.el.id || cls || box.el.tagName.toLowerCase();
            const ob = Math.round(Math.max(0, overBottom));
            const or = Math.round(Math.max(0, overRight));
            push(
              `spill:${boxId}`,
              `Text "${tb.txt}" overflows container "${boxId}" (+${ob}px bottom, +${or}px right)`,
            );
          }
        }
      } else {
        const parentG = tb.el.parentElement;
        if (parentG && parentG.tagName.toLowerCase() === 'g') {
          const rects = Array.from(parentG.children).filter(
            (c) => c.tagName.toLowerCase() === 'rect',
          );
          if (rects.length === 1) {
            const rr = rects[0].getBoundingClientRect();
            const isSmallBadge = rr.width < 80 || rr.height < 36;
            const isFullStage = rr.width > W - 120 && rr.height > H - 120;
            if (!isSmallBadge && !isFullStage) {
              const overR = r.right - rr.right;
              const overB = r.bottom - rr.bottom;
              const insideX = r.left >= rr.left - 8 && r.left < rr.right;
              const insideY = r.top >= rr.top - 8 && r.top < rr.bottom;
              if (insideX && insideY && (overR > 10 || overB > 8)) {
                const over = Math.round(Math.max(overR, overB));
                push(
                  `svg_spill:${tb.txt.slice(0, 14)}`,
                  `SVG label "${tb.txt}" overflows its enclosing card rect by ${over}px`,
                );
              }
            }
          }
        }
      }
    }

    // Catch hidden/clipped vertical AND horizontal text overflow (including transparent boxes),
    // checking actual text rects so overflowing decorative graphics do not trigger false positives.
    for (const el of stage.querySelectorAll('*')) {
      if (!(el instanceof HTMLElement) || el.closest('svg')) continue;
      const cs = getComputedStyle(el);
      if (cs.display === 'inline' || cs.display === 'contents') continue;
      const clipsY = hiddenOverflow.has(cs.overflowY);
      const clipsX = hiddenOverflow.has(cs.overflowX);
      if ((!clipsY && !clipsX) || !isVisibleEl(el, 0.2)) continue;
      const r = el.getBoundingClientRect();
      if (r.height < 16 || r.width < 32 || (r.height >= H - 40 && r.width >= W - 40)) continue;
      const descendantText = textBoxes
        .filter((tb) => el.contains(tb.el))
        .map((tb) => ({ tb, rect: textRectWithin(tb, el) }))
        .filter(({ rect }) => rect !== null);
      if (descendantText.length === 0) continue;
      const cls = el.className && String(el.className).slice(0, 24);
      const boxId = el.id || cls || el.tagName.toLowerCase();
      if (clipsY) {
        const maxOverY = Math.max(...descendantText.map(
          ({ tb, rect }) => hasIntentionalOverflowY(tb, el, cs, r)
            ? 0 : Math.max(r.top - rect.top, rect.bottom - r.bottom),
        ));
        if (maxOverY > 10) {
          push(
            `overflow_clip_y:${boxId}`,
            `Box "${boxId}" clips text vertically by ${Math.round(maxOverY)}px`,
          );
        }
      }
      if (clipsX) {
        const maxOverX = Math.max(...descendantText.map(
          ({ tb, rect }) => hasIntentionalOverflowX(tb, el, cs, r)
            ? 0 : Math.max(r.left - rect.left, rect.right - r.right),
        ));
        if (maxOverX > 10) {
          push(
            `overflow_clip_x:${boxId}`,
            `Box "${boxId}" clips text horizontally by ${Math.round(maxOverX)}px`,
          );
        }
      }
    }

    // 5. Pairwise visible text-on-text collision (including same-parent overlapping siblings).
    const visibleTextBoxes = textBoxes
      .map((tb) => ({ ...tb, r: textRectWithin(tb, stage) }))
      .filter((tb) => tb.r !== null);
    for (let i = 0; i < visibleTextBoxes.length; i++) {
      const a = visibleTextBoxes[i];
      for (let j = i + 1; j < visibleTextBoxes.length; j++) {
        const b = visibleTextBoxes[j];
        if (a.el === b.el) continue;
        if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
        const ix = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left);
        const iy = Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top);
        if (ix > 8 && iy > 7) {
          const minArea = Math.min(
            (a.r.right - a.r.left) * (a.r.bottom - a.r.top),
            (b.r.right - b.r.left) * (b.r.bottom - b.r.top),
          );
          const ratio = (ix * iy) / Math.max(1, minArea);
          if (ratio > 0.2) {
            push(
              `txt_ov:${a.txt.slice(0, 10)}:${b.txt.slice(0, 10)}`,
              `Text "${a.txt}" overlaps "${b.txt}" by ${Math.round(ix)}x${Math.round(iy)}px`,
            );
          }
        }
      }
    }

    // 6. SVG text occluded by a later-painted opaque sibling/nested <rect>.
    const svgTexts = textBoxes.filter((tb) => tb.kind === 'svg');
    const opaqueSvgRects = [];
    for (const rect of stage.querySelectorAll('svg rect')) {
      if (!isVisibleEl(rect, 0.2)) continue;
      if (effectivePaintAlpha(rect) < 0.55) continue;
      const rr = rect.getBoundingClientRect();
      if (rr.width < 20 || rr.height < 16) continue;
      opaqueSvgRects.push({ el: rect, r: rr });
    }
    for (const tb of svgTexts) {
      for (const rect of opaqueSvgRects) {
        if (tb.el.ownerSVGElement !== rect.el.ownerSVGElement) continue;
        // Only check rects painted AFTER the text in document order (compareDocumentPosition 4).
        if ((tb.el.compareDocumentPosition(rect.el) & Node.DOCUMENT_POSITION_FOLLOWING) === 0) {
          continue;
        }
        const ix = Math.min(tb.r.right, rect.r.right) - Math.max(tb.r.left, rect.r.left);
        const iy = Math.min(tb.r.bottom, rect.r.bottom) - Math.max(tb.r.top, rect.r.top);
        if (ix > 8 && iy > 7) {
          const tArea = Math.max(1, tb.r.width * tb.r.height);
          if ((ix * iy) / tArea > 0.35) {
            push(
              `svg_occ:${tb.txt.slice(0, 14)}`,
              `SVG text "${tb.txt}" is covered by an opaque <rect> painted on top of it`,
            );
            break;
          }
        }
      }
    }

    // 7. Pairwise major card/panel/node collision (HTML floating cards + SVG node cards).
    const panels = [];
    for (const el of stage.querySelectorAll('aside, section, article, div')) {
      if (!isVisibleEl(el, 0.2)) continue;
      if (
        el === stage ||
        el.id === 'lecture-canvas-root' ||
        el.id === 'lecture-canvas-stage'
      ) {
        continue;
      }
      const cs = getComputedStyle(el);
      const hasBg = parseAlpha(cs.backgroundColor) >= 0.55;
      const hasBorder =
        (parseFloat(cs.borderTopWidth) || 0) >= 1 &&
        parseAlpha(cs.borderTopColor) >= 0.1;
      if (!hasBg && !hasBorder) continue;
      const r = el.getBoundingClientRect();
      if (r.width < 100 || r.height < 42 || r.width > 920 || r.height > 540) continue;
      const txt = (el.innerText || '').trim();
      if (txt.length < 3) continue;
      panels.push({
        el,
        kind: 'html',
        label: txt.replace(/\s+/g, ' ').slice(0, 22),
        r,
      });
    }
    for (const g of stage.querySelectorAll('svg g')) {
      if (!isVisibleEl(g, 0.2)) continue;
      const directRects = Array.from(g.children).filter((c) => c.tagName.toLowerCase() === 'rect');
      const hasText = g.querySelector('text') !== null;
      if (directRects.length !== 1 || !hasText) continue;
      const rr = directRects[0].getBoundingClientRect();
      if (rr.width < 72 || rr.height < 24 || rr.width > 640 || rr.height > 420) continue;
      const txt = (g.textContent || '').replace(/\s+/g, ' ').trim();
      if (txt.length < 2) continue;
      panels.push({
        el: g,
        kind: 'svg',
        label: txt.slice(0, 22),
        r: rr,
      });
    }

    for (let i = 0; i < panels.length; i++) {
      const a = panels[i];
      for (let j = i + 1; j < panels.length; j++) {
        const b = panels[j];
        if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
        const ix = Math.min(a.r.right, b.r.right) - Math.max(a.r.left, b.r.left);
        const iy = Math.min(a.r.bottom, b.r.bottom) - Math.max(a.r.top, b.r.top);
        if (ix > 14 && iy > 12) {
          const areaA = Math.max(1, a.r.width * a.r.height);
          const areaB = Math.max(1, b.r.width * b.r.height);
          const minArea = Math.min(areaA, areaB);
          const maxArea = Math.max(areaA, areaB);
          const ratio = (ix * iy) / minArea;
          // Allow intentional SVG diagram nesting (e.g. sample-space Ω box enclosing event A).
          if (a.kind === 'svg' && b.kind === 'svg' && ratio >= 0.85 && maxArea > minArea * 1.4) {
            continue;
          }
          if (ratio > 0.1) {
            push(
              `panel_ov:${a.label.slice(0, 10)}:${b.label.slice(0, 10)}`,
              `Panel "${a.label}" overlaps "${b.label}" by ${Math.round(ix)}x${Math.round(iy)}px`,
            );
          }
        }
      }
    }

    return defects;
  };

  const applyStep = (step) => {
    const cue = { mode: 'step', step };
    window.dispatchEvent(
      new MessageEvent('message', {
        data: { type: 'interax-component-event', topic: 'lecture:cue', payload: cue },
      }),
    );
  };

  const lastStep = Math.max(0, Number.isFinite(stepCount) ? stepCount - 1 : 0);
  const stepsToCheck = [];
  if (lastStep <= 6) {
    for (let s = 0; s <= lastStep; s += 1) stepsToCheck.push(s);
  } else {
    stepsToCheck.push(0, 1, Math.floor(lastStep / 2), lastStep - 1, lastStep);
  }

  const allDefects = [];
  const globalSeen = new Set();
  for (const step of stepsToCheck) {
    applyStep(step);
    await waitFrames();
    const found = inspectCurrentState(`step ${step}`);
    for (const d of found) {
      const bare = d.replace(/^\[step \d+\]\s*/, '');
      if (!globalSeen.has(bare)) {
        globalSeen.add(bare);
        allDefects.push(d);
      }
    }
    if (allDefects.length >= 6) break;
  }
  return { defects: allDefects };
}""".replace("__CANVAS_WIDTH__", str(CANVAS_WIDTH)).replace("__CANVAS_HEIGHT__", str(CANVAS_HEIGHT))


def _layout_gate_enabled() -> bool:
    raw = os.environ.get(LAYOUT_GATE_ENV, "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _resolve_chromium_executable() -> Path | None:
    """Find a Playwright Chromium binary without mutating process-wide os.environ."""
    roots: list[Path] = []
    explicit = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if explicit:
        roots.append(Path(explicit))
    cache_home = os.environ.get("XDG_CACHE_HOME")
    if cache_home:
        roots.append(Path(cache_home) / "ms-playwright")
    roots.append(Path.home() / ".cache/ms-playwright")

    patterns = (
        "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell",
        "chromium_headless_shell-*/chrome-linux/headless_shell",
        "chromium-*/chrome-linux64/chrome",
        "chromium-*/chrome-linux/chrome",
    )
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in patterns:
            matches = sorted(p for p in root.glob(pattern) if p.is_file() and os.access(p, os.X_OK))
            if matches:
                return matches[-1]
    return None


def _path_traversable_by_nobody(target: Path) -> bool:
    """Return True if UID 65534 (other) has execute permission on every ancestor directory."""
    cur = target.resolve()
    for part in (cur, *cur.parents):
        try:
            mode = part.stat().st_mode
        except OSError:
            return False
        if part.is_dir():
            if not (mode & 0o001):
                return False
        elif not (mode & 0o005):
            return False
    return True


def _create_isolated_chrome_wrapper(chrome_exe: Path) -> tuple[Path, Path] | None:
    """Create a Linux OS-isolated launcher wrapper (unshare -n --ipc --uts + cap drop) if usable."""
    if not sys.platform.startswith("linux"):
        return None
    unshare = shutil.which("unshare")
    if unshare is None:
        return None
    setpriv = shutil.which("setpriv")
    prlimit = shutil.which("prlimit")

    is_root = hasattr(os, "geteuid") and os.geteuid() == 0
    drop_to_nobody = is_root and _path_traversable_by_nobody(chrome_exe)

    exec_parts: list[str] = [unshare, "-n", "--ipc", "--uts"]
    if prlimit is not None:
        exec_parts.extend([prlimit, "--core=0", "--"])
    if setpriv is not None:
        exec_parts.append(setpriv)
        if drop_to_nobody:
            exec_parts.extend(["--reuid=65534", "--regid=65534", "--clear-groups"])
        exec_parts.extend(
            [
                "--no-new-privs",
                "--bounding-set=-all",
                "--inh-caps=-all",
                "--ambient-caps=-all",
            ]
        )

    wrapper_dir = Path(tempfile.mkdtemp(prefix="lecture-gate-chrome-"))
    os.chmod(wrapper_dir, 0o755)
    tmp_home = wrapper_dir / "home"
    tmp_home.mkdir()
    os.chmod(tmp_home, 0o777)
    wrapper = wrapper_dir / "isolated-chrome.sh"

    chmod_user_data = (
        'for arg in "$@"; do\n'
        '  case "$arg" in\n'
        '    --user-data-dir=*) chmod 0777 "${arg#--user-data-dir=}" 2>/dev/null || true ;;\n'
        "  esac\n"
        "done\n"
        if drop_to_nobody
        else ""
    )
    quoted_exec = " ".join(shlex.quote(part) for part in [*exec_parts, str(chrome_exe)])
    wrapper.write_text(
        "#!/bin/sh\n"
        f"export HOME={shlex.quote(str(tmp_home))}\n"
        f"export XDG_CONFIG_HOME={shlex.quote(str(tmp_home))}\n"
        f"export XDG_CACHE_HOME={shlex.quote(str(tmp_home))}\n"
        f"export TMPDIR={shlex.quote(str(tmp_home))}\n"
        f"{chmod_user_data}"
        f'exec {quoted_exec} "$@"\n',
        encoding="utf-8",
    )
    os.chmod(wrapper, 0o755)
    return wrapper, wrapper_dir


def _sandbox_iframe_host_html(wrapped_html: str) -> str:
    """Host document rendering wrapped_html inside a sandboxed iframe matching component_frame()."""
    escaped = html_lib.escape(wrapped_html, quote=True)
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<style>html,body{margin:0;padding:0;width:100%;height:100%;overflow:hidden;}"
        f"iframe{{border:0;width:{CANVAS_WIDTH}px;height:{CANVAS_HEIGHT}px;display:block;}}</style>"
        "</head><body>"
        '<iframe id="lecture-gate-frame" sandbox="allow-scripts" '
        f'srcdoc="{escaped}"></iframe>'
        "</body></html>"
    )


@dataclass
class _BrowserHandle:
    generation: int
    pw_manager: CanvasPlaywright
    browser: Browser | None
    wrapper_dir: Path | None = None
    in_flight: int = 0
    poisoned: bool = False
    closed: bool = False
    closing_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class _LoopBrowserPool:
    """Per-event-loop persistent headless Chromium pool with generation-scoped recycling."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        self._lock = asyncio.Lock()
        self._sem = asyncio.Semaphore(LAYOUT_GATE_MAX_CONCURRENCY)
        self._handle: _BrowserHandle | None = None
        self._closed = False
        self._generation = 0
        self._ever_launched = False
        self._unavailable_reason: str | None = None
        self._idle_handle: asyncio.TimerHandle | None = None
        self._orphaned_cleanup_tasks: set[asyncio.Task[Any]] = set()

    def _cancel_idle_timer(self) -> None:
        if self._idle_handle is not None:
            self._idle_handle.cancel()
            self._idle_handle = None

    def _schedule_cleanup(self, cleanup: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = self._loop.create_task(cleanup)
        self._orphaned_cleanup_tasks.add(task)
        task.add_done_callback(self._orphaned_cleanup_tasks.discard)
        return task

    def _schedule_idle_close(self) -> None:
        self._cancel_idle_timer()
        handle = self._handle
        if self._closed or handle is None or handle.closed or handle.in_flight > 0:
            return
        if self._loop.is_closed():
            return

        async def close_if_idle() -> None:
            if self._handle is handle and handle.in_flight == 0:
                await self._close_handle(handle)

        def _trigger() -> None:
            self._idle_handle = None
            self._schedule_cleanup(close_if_idle())

        self._idle_handle = self._loop.call_later(LAYOUT_GATE_IDLE_TIMEOUT_SECONDS, _trigger)

    async def _close_handle(self, handle: _BrowserHandle) -> None:
        async with handle.closing_lock:
            if handle.closed:
                return
            handle.closed = True
            if self._handle is handle:
                self._handle = None
                self._cancel_idle_timer()
            closing = None
            try:
                if handle.browser is not None:
                    closing = self._loop.create_task(handle.browser.close())
                    await asyncio.wait({closing}, timeout=BROWSER_CLOSE_TIMEOUT_SECONDS)
                if closing is not None and not closing.done():
                    # Kill the owner of the pipe before cancelling a pending Playwright RPC.
                    await handle.pw_manager.stop(force=True)
                else:
                    await handle.pw_manager.stop()
            except (
                OSError,
                RuntimeError,
                asyncio.TimeoutError,
                subprocess.SubprocessError,
            ) as error:
                logger.warning("Playwright driver cleanup failed: %s", error)
            finally:
                if closing is not None:
                    closing.cancel()
                    await asyncio.gather(closing, return_exceptions=True)
                if handle.wrapper_dir is not None:
                    shutil.rmtree(handle.wrapper_dir, ignore_errors=True)
                    handle.wrapper_dir = None

    async def _reap_start(
        self,
        handle: _BrowserHandle,
        start_task: asyncio.Task[Playwright],
    ) -> None:
        try:
            await self._close_handle(handle)
        finally:
            if not start_task.done():
                start_task.cancel()
            await asyncio.gather(start_task, return_exceptions=True)

    async def _ensure_handle(self) -> _BrowserHandle | None:
        if self._closed:
            return None
        current = self._handle
        if (
            current is not None
            and not current.closed
            and not current.poisoned
            and current.browser is not None
            and current.browser.is_connected()
        ):
            return current

        async with self._lock:
            if self._closed:
                return None
            current = self._handle
            if (
                current is not None
                and not current.closed
                and not current.poisoned
                and current.browser is not None
                and current.browser.is_connected()
            ):
                return current
            if self._unavailable_reason is not None:
                return None
            if current is not None:
                await asyncio.shield(self._schedule_cleanup(self._close_handle(current)))
                if self._closed:
                    return None

            try:
                from interax_live_lecture.canvas_driver import CanvasPlaywright
            except ImportError as exc:
                self._unavailable_reason = f"playwright not installed ({exc})"
                logger.warning("Canvas layout gate unavailable: %s", self._unavailable_reason)
                return None

            chrome_exe = _resolve_chromium_executable()
            launch_attempts: list[tuple[Path | None, Path | None, bool]] = []
            is_root = hasattr(os, "geteuid") and os.geteuid() == 0
            is_linux = sys.platform.startswith("linux")

            wrapper_pair: tuple[Path, Path] | None = None
            if chrome_exe is not None:
                wrapper_pair = _create_isolated_chrome_wrapper(chrome_exe)
                if wrapper_pair is not None:
                    w_exe, w_dir = wrapper_pair
                    if not is_root:
                        launch_attempts.append((w_exe, w_dir, True))
                    launch_attempts.append((w_exe, w_dir, False))
                # Never fall back to bare chromium_sandbox=False on Linux: require either OS
                # namespace+privilege isolation or Chromium's native sandbox.
                if not is_root:
                    launch_attempts.append((chrome_exe, None, True))
                elif not is_linux:
                    launch_attempts.append((chrome_exe, None, False))
            else:
                if not is_root:
                    launch_attempts.append((None, None, True))
                elif not is_linux:
                    launch_attempts.append((None, None, False))

            if not launch_attempts:
                if wrapper_pair is not None:
                    shutil.rmtree(wrapper_pair[1], ignore_errors=True)
                reason = (
                    "isolated Chromium launch unavailable (OS namespace isolation required "
                    "when running as root on Linux)"
                )
                if not self._ever_launched:
                    self._unavailable_reason = reason
                logger.warning("Canvas layout gate unavailable: %s", reason)
                return None

            base_args = [
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-extensions",
                "--disable-background-networking",
                "--js-flags=--max-old-space-size=128",
            ]

            last_exc: Exception | None = None
            cleanup: asyncio.Task[None] | None = None
            try:
                for exe_path, w_dir, use_sandbox in launch_attempts:
                    if self._closed:
                        return None
                    pw_manager = CanvasPlaywright()
                    start_task = self._loop.create_task(pw_manager.start())
                    pending = _BrowserHandle(
                        generation=self._generation + 1,
                        pw_manager=pw_manager,
                        browser=None,
                    )
                    try:
                        playwright = await asyncio.wait_for(
                            asyncio.shield(start_task), timeout=PLAYWRIGHT_START_TIMEOUT_SECONDS
                        )
                        if not self._closed:
                            launch_kwargs: dict[str, Any] = {
                                "headless": True,
                                "chromium_sandbox": use_sandbox,
                                "args": base_args,
                            }
                            if exe_path is not None:
                                launch_kwargs["executable_path"] = str(exe_path)
                            pending.browser = await asyncio.wait_for(
                                playwright.chromium.launch(**launch_kwargs),
                                timeout=PLAYWRIGHT_START_TIMEOUT_SECONDS,
                            )
                    except BaseException as exc:
                        cleanup = self._schedule_cleanup(self._reap_start(pending, start_task))
                        if not isinstance(exc, Exception):
                            raise
                        await asyncio.shield(cleanup)
                        last_exc = exc
                        continue

                    if self._closed:
                        cleanup = self._schedule_cleanup(self._close_handle(pending))
                        await asyncio.shield(cleanup)
                        return None
                    self._generation = pending.generation
                    self._ever_launched = True
                    self._unavailable_reason = None
                    pending.wrapper_dir = w_dir
                    self._handle = pending
                    self._schedule_idle_close()
                    if w_dir is not None:
                        wrapper_pair = None
                    return pending
            finally:
                if wrapper_pair is not None:
                    wrapper_dir = wrapper_pair[1]
                    if cleanup is not None and not cleanup.done():
                        cleanup.add_done_callback(
                            lambda _: shutil.rmtree(wrapper_dir, ignore_errors=True)
                        )
                    else:
                        shutil.rmtree(wrapper_dir, ignore_errors=True)

            if self._closed:
                return None
            reason = f"chromium launch failed ({last_exc})"
            if not self._ever_launched:
                self._unavailable_reason = reason
            logger.warning("Canvas layout gate unavailable: %s", reason)
            return None

    async def close(self) -> None:
        self._closed = True
        self._cancel_idle_timer()
        async with self._lock:
            if self._handle is not None:
                self._schedule_cleanup(self._close_handle(self._handle))
            orphans = list(self._orphaned_cleanup_tasks)
        if orphans:
            await asyncio.shield(asyncio.gather(*orphans, return_exceptions=True))

    async def evaluate_html(
        self,
        wrapped_html: str,
        *,
        step_count: int = 0,
        timeout_seconds: float = LAYOUT_GATE_TIMEOUT_SECONDS,
        require_browser: bool = False,
    ) -> LayoutGateResult:
        deadline = time.monotonic() + timeout_seconds
        host_html = _sandbox_iframe_host_html(wrapped_html)

        for attempt in range(2):
            if self._closed:
                return LayoutGateResult(status="failed", reason="pool_closed")
            remaining = deadline - time.monotonic()
            if remaining < LAYOUT_GATE_MIN_BUDGET_SECONDS:
                return LayoutGateResult(
                    status="budget_exhausted",
                    defects=(
                        "Canvas layout gate ran out of execution budget before finishing audit",
                    ),
                    reason="budget_exhausted",
                )

            try:
                handle = await asyncio.wait_for(self._ensure_handle(), timeout=remaining)
            except asyncio.TimeoutError:
                if self._closed:
                    return LayoutGateResult(status="failed", reason="pool_closed")
                return LayoutGateResult(
                    status="budget_exhausted",
                    defects=("Canvas layout gate timed out waiting for Chromium startup",),
                    reason="budget_exhausted",
                )
            if self._closed:
                return LayoutGateResult(status="failed", reason="pool_closed")
            if handle is None:
                reason = self._unavailable_reason or "chromium recovery launch failed"
                if attempt > 0 or self._ever_launched:
                    return LayoutGateResult(
                        status="failed",
                        defects=(
                            "Canvas layout gate replacement browser failed to launch; "
                            "refusing to publish unverified canvas",
                        ),
                        reason="recovery_launch_failed",
                    )
                if require_browser:
                    raise RuntimeError(f"Canvas layout gate browser unavailable: {reason}")
                return LayoutGateResult(status="unavailable", reason=reason)

            if handle.in_flight == 0:
                self._schedule_idle_close()
            wait_budget = deadline - time.monotonic()
            if wait_budget < LAYOUT_GATE_MIN_BUDGET_SECONDS:
                return LayoutGateResult(
                    status="budget_exhausted",
                    defects=(
                        "Canvas layout gate ran out of execution budget before acquiring slot",
                    ),
                    reason="budget_exhausted",
                )
            try:
                await asyncio.wait_for(self._sem.acquire(), timeout=wait_budget)
            except asyncio.TimeoutError:
                if self._closed:
                    return LayoutGateResult(status="failed", reason="pool_closed")
                return LayoutGateResult(
                    status="budget_exhausted",
                    defects=("Canvas layout gate timed out waiting in queue for browser slot",),
                    reason="budget_exhausted",
                )

            try:
                if self._closed:
                    return LayoutGateResult(status="failed", reason="pool_closed")
                if (deadline - time.monotonic()) < LAYOUT_GATE_MIN_BUDGET_SECONDS:
                    return LayoutGateResult(
                        status="budget_exhausted",
                        defects=(
                            "Canvas layout gate exhausted budget while queued for browser slot",
                        ),
                        reason="budget_exhausted",
                    )
                browser = handle.browser
                if (
                    handle.closed
                    or handle.poisoned
                    or browser is None
                    or not browser.is_connected()
                ):
                    if attempt == 0:
                        continue
                    return LayoutGateResult(
                        status="failed",
                        defects=(
                            "Canvas layout gate browser recycled mid-audit; "
                            "refusing to publish unverified canvas",
                        ),
                        reason="browser_recycled",
                    )

                self._cancel_idle_timer()
                handle.in_flight += 1
                context: Any = None
                needs_recycle = False
                try:
                    step_budget = deadline - time.monotonic()
                    if step_budget <= 0.0:
                        raise asyncio.TimeoutError
                    context = await asyncio.wait_for(
                        browser.new_context(
                            viewport={"width": CANVAS_WIDTH, "height": CANVAS_HEIGHT},
                            reduced_motion="reduce",
                        ),
                        timeout=step_budget,
                    )
                    step_budget = deadline - time.monotonic()
                    if step_budget <= 0.0:
                        raise asyncio.TimeoutError
                    await asyncio.wait_for(
                        context.route("**/*", lambda route: route.abort()),
                        timeout=step_budget,
                    )
                    step_budget = deadline - time.monotonic()
                    if step_budget <= 0.0:
                        raise asyncio.TimeoutError
                    page = await asyncio.wait_for(context.new_page(), timeout=step_budget)
                    step_budget = deadline - time.monotonic()
                    if step_budget <= 0.0:
                        raise asyncio.TimeoutError
                    await asyncio.wait_for(
                        page.set_content(host_html, wait_until="load"),
                        timeout=step_budget,
                    )
                    target_frame = next(
                        (frame for frame in page.frames if frame != page.main_frame),
                        None,
                    )
                    if target_frame is None:
                        return LayoutGateResult(
                            status="failed",
                            defects=("Canvas failed to mount inside sandboxed audit iframe",),
                            reason="missing_iframe",
                        )
                    step_budget = deadline - time.monotonic()
                    if step_budget <= 0.0:
                        raise asyncio.TimeoutError
                    result = await asyncio.wait_for(
                        target_frame.evaluate(_LAYOUT_AUDIT_JS, max(0, step_count)),
                        timeout=step_budget,
                    )
                    raw_defects = result.get("defects", []) if isinstance(result, dict) else []
                    defects = tuple(str(item) for item in raw_defects if item)
                    if defects:
                        return LayoutGateResult(status="failed", defects=defects, reason="defects")
                    return LayoutGateResult(status="passed")
                except asyncio.CancelledError:
                    needs_recycle = True
                    raise
                except asyncio.TimeoutError:
                    needs_recycle = True
                    logger.warning("Canvas layout gate timed out after %.1fs", timeout_seconds)
                    return LayoutGateResult(
                        status="failed",
                        defects=(
                            f"Canvas hung real Chromium render/evaluation for "
                            f">{timeout_seconds:.1f}s (remove self-triggering MutationObserver "
                            "or infinite synchronous loops)",
                        ),
                        reason="timeout",
                    )
                except Exception as exc:
                    was_poisoned = handle.poisoned or handle.closed or not browser.is_connected()
                    if not was_poisoned:
                        needs_recycle = True
                    has_retry_budget = (
                        deadline - time.monotonic()
                    ) >= LAYOUT_GATE_MIN_BUDGET_SECONDS
                    if attempt == 0 and was_poisoned and has_retry_budget:
                        logger.info(
                            "Canvas layout gate retrying after sibling recycle (%s)",
                            type(exc).__name__,
                        )
                        continue
                    logger.warning(
                        "Canvas layout gate interrupted (%s); refusing unverified pass",
                        exc,
                    )
                    if require_browser and not was_poisoned:
                        raise
                    return LayoutGateResult(
                        status="failed",
                        defects=(
                            f"Canvas layout gate did not complete ({type(exc).__name__}); "
                            "refusing to publish unverified canvas",
                        ),
                        reason="interrupted",
                    )
                finally:
                    try:
                        if context is not None:
                            try:
                                await asyncio.wait_for(context.close(), timeout=1.0)
                            except asyncio.CancelledError:
                                needs_recycle = True
                                raise
                            except Exception:
                                needs_recycle = True
                    finally:
                        handle.in_flight = max(0, handle.in_flight - 1)
                        if needs_recycle and not self._closed:
                            handle.poisoned = True
                            close_task = self._schedule_cleanup(self._close_handle(handle))
                            try:
                                await asyncio.shield(close_task)
                            except asyncio.CancelledError:
                                raise
                            except Exception:
                                pass
                        else:
                            self._schedule_idle_close()
            finally:
                self._sem.release()

        return LayoutGateResult(
            status="budget_exhausted",
            defects=("Canvas layout gate exhausted retries before completing audit",),
            reason="retries_exhausted",
        )


_POOLS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _LoopBrowserPool] = (
    weakref.WeakKeyDictionary()
)


def _get_pool() -> _LoopBrowserPool:
    loop = asyncio.get_running_loop()
    pool = _POOLS.get(loop)
    if pool is None:
        pool = _LoopBrowserPool(loop)
        _POOLS[loop] = pool
    return pool


def _cleanup_on_exit() -> None:
    """Best-effort shutdown of lingering browser handles and wrapper tempdirs on exit."""
    for loop, pool in list(_POOLS.items()):
        handle = pool._handle
        if not loop.is_closed() and not loop.is_running():
            try:
                loop.run_until_complete(pool.close())
                continue
            except Exception:
                pass
        if handle is not None and handle.wrapper_dir is not None:
            shutil.rmtree(handle.wrapper_dir, ignore_errors=True)
            handle.wrapper_dir = None


atexit.register(_cleanup_on_exit)


async def close_layout_gate() -> None:
    """Close the current event loop's persistent Chromium layout gate, if running."""
    loop = asyncio.get_running_loop()
    pool = _POOLS.pop(loop, None)
    if pool is not None:
        await pool.close()


async def evaluate_canvas_layout(
    wrapped_html: str,
    *,
    step_count: int = 0,
    timeout_seconds: float = LAYOUT_GATE_TIMEOUT_SECONDS,
    require_browser: bool = False,
) -> LayoutGateResult:
    """Evaluate a host-wrapped canvas in real Chromium and return an explicit status."""
    if not require_browser and not _layout_gate_enabled():
        return LayoutGateResult(status="disabled", reason="disabled_by_env")
    pool = _get_pool()
    return await pool.evaluate_html(
        wrapped_html,
        step_count=step_count,
        timeout_seconds=timeout_seconds,
        require_browser=require_browser,
    )


async def audit_canvas_layout(
    wrapped_html: str,
    *,
    step_count: int = 0,
    timeout_seconds: float = LAYOUT_GATE_TIMEOUT_SECONDS,
    require_browser: bool = False,
) -> list[str]:
    """Return a list of real-DOM geometric layout defects for a host-wrapped canvas."""
    result = await evaluate_canvas_layout(
        wrapped_html,
        step_count=step_count,
        timeout_seconds=timeout_seconds,
        require_browser=require_browser,
    )
    return list(result.defects)


async def check_canvas_layout(
    wrapped_html: str,
    *,
    step_count: int = 0,
    timeout_seconds: float = LAYOUT_GATE_TIMEOUT_SECONDS,
    require_browser: bool = False,
) -> None:
    """Raise ValueError with defect details if the canvas fails or cannot finish layout checks."""
    result = await evaluate_canvas_layout(
        wrapped_html,
        step_count=step_count,
        timeout_seconds=timeout_seconds,
        require_browser=require_browser,
    )
    if result.status in {"disabled", "passed"}:
        return
    if result.status == "unavailable":
        if require_browser:
            raise RuntimeError(f"Canvas layout gate browser unavailable: {result.reason}")
        return
    summary = "; ".join(result.defects[:5]) or result.reason or "layout audit did not pass"
    raise ValueError(
        "canvas layout geometry check failed in real 1280x720 Chromium render: "
        f"{summary}. Use CSS Grid/Flex non-overlapping tracks instead of position:absolute "
        "floating cards over SVG diagrams, remove fixed card heights that clip or spill text, "
        "and ensure every SVG <text> has an explicit readable fill."
    )
