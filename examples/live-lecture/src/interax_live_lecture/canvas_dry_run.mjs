// Sandboxed dry-run harness for offline live-lecture canvas scripts.
//
//   unshare -n ... node --permission --no-experimental-fetch --experimental-vm-modules \
//     --allow-fs-read=<dir> canvas_dry_run.mjs <manifest.json>
//
// Exit 0: every classic and module script plus queued callbacks and async microtasks ran cleanly.
// Exit 3: a script threw an error, rejected a Promise without handling it, left a canvas-only
//         fragment without any mounted drawn <canvas>, or attempted a blocked offline/network
//         action; the concise reason is the last line on stderr.
// Any other non-zero exit indicates a validator harness failure.
"use strict";

import dgram from "node:dgram";
import dns from "node:dns";
import fs from "node:fs";
import http from "node:http";
import https from "node:https";
import net from "node:net";
import tls from "node:tls";
import vm from "node:vm";

const hostSetImmediate = globalThis.setImmediate;
const hostSetTimeout = globalThis.setTimeout;
const writeStderr = process.stderr.write.bind(process.stderr);
const exitProcess = process.exit.bind(process);

const [manifestPath] = process.argv.slice(2);
if (!manifestPath) {
  writeStderr("ValidatorError: missing manifest path\n");
  exitProcess(2);
}

const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const elementIds = Array.isArray(manifest.ids) ? manifest.ids : [];
const canvasIdSet = new Set(Array.isArray(manifest.canvasIds) ? manifest.canvasIds : []);
const manifestElements = Array.isArray(manifest.elements) ? manifest.elements : null;
const manifestStyleBlocks = Array.isArray(manifest.styleBlocks) ? manifest.styleBlocks : [];
const requireCanvasDraw = Boolean(manifest.requireCanvasDraw);
const lastStep =
  Number.isInteger(manifest.lastStep) && manifest.lastStep >= 0
    ? Math.min(manifest.lastStep, 20)
    : 0;
const MESSAGE_LISTENER_ERROR =
  "canvas scripts must not register their own message listener (host dispatches lecture:cue automatically); use data-step attributes or window.__lectureCue(step, cue) instead";
const scriptEntries = (Array.isArray(manifest.scripts) ? manifest.scripts : []).map((entry, idx) => ({
  source: fs.readFileSync(entry.path, "utf8"),
  isModule: Boolean(entry.isModule),
  filename: `canvas-${idx}.${entry.isModule ? "mjs" : "js"}`,
}));

// Scrub all environment variables and disable host network primitives before running untrusted JS.
for (const key of Object.keys(process.env)) {
  delete process.env[key];
}

const blockNetwork = () => {
  throw new Error("network access is disabled in offline canvas dry-run");
};
net.Socket.prototype.connect = blockNetwork;
net.connect = blockNetwork;
net.createConnection = blockNetwork;
tls.connect = blockNetwork;
dgram.createSocket = blockNetwork;
http.request = blockNetwork;
http.get = blockNetwork;
https.request = blockNetwork;
https.get = blockNetwork;
dns.lookup = blockNetwork;
dns.resolve = blockNetwork;
if (dns.promises) {
  dns.promises.lookup = async () => blockNetwork();
  dns.promises.resolve = async () => blockNetwork();
}
try {
  delete globalThis.fetch;
} catch {
  globalThis.fetch = blockNetwork;
}
try {
  delete globalThis.WebSocket;
} catch {
  globalThis.WebSocket = blockNetwork;
}

// Freeze host-realm prototypes to harden against cross-realm prototype pollution.
Object.freeze(Object.prototype);
Object.freeze(Function.prototype);
Object.freeze(Array.prototype);
Object.freeze(Promise.prototype);
Object.freeze(net.Socket.prototype);

const FRAGMENT_ALLOWED_ATTRS = new Set(["href", "xlink:href"]);
const URL_ATTRS = new Set([
  "src",
  "href",
  "xlink:href",
  "poster",
  "srcset",
  "imagesrcset",
  "action",
  "formaction",
  "background",
  "ping",
]);
const CSS_URL_PROPS = new Set([
  "background",
  "backgroundimage",
  "background-image",
  "csstext",
  "style",
  "fill",
  "stroke",
  "filter",
  "clippath",
  "clip-path",
  "mask",
  "maskimage",
  "mask-image",
  "marker",
  "markerstart",
  "marker-start",
  "markermid",
  "marker-mid",
  "markerend",
  "marker-end",
  "cursor",
  "liststyleimage",
  "list-style-image",
  "borderimage",
  "border-image",
  "borderimagesource",
  "border-image-source",
  "shapeoutside",
  "shape-outside",
  "offsetpath",
  "offset-path",
]);
const CSS_URL_RE = /url\(\s*(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|([^)]*?))\s*\)/gi;
const CSS_IMAGE_SET_RE = /(?:-webkit-)?image-set\(((?:[^()]|\([^()]*\))*)\)/gi;
const CSS_QUOTED_RE = /"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'/g;
const SRCSET_CANDIDATE_RE = /\s*(data:[^,\s]*,[^,\s]*|[^\s,]+)(?:\s+[^,]+)?\s*(?:,|$)/gi;

function isAllowedOfflineUrl(raw, allowFragment) {
  const value = String(raw).trim();
  if (!value) return false;
  const lowered = value.toLowerCase();
  if (lowered.startsWith("data:") || lowered.startsWith("blob:")) return true;
  if (allowFragment && value.startsWith("#")) return true;
  return false;
}

function assertOfflineUrl(prop, value) {
  if (typeof value !== "string") return;
  const lowered = prop.toLowerCase();
  if (CSS_URL_PROPS.has(lowered)) {
    const cleaned = value.replace(/\/\*[\s\S]*?\*\//g, " ");
    if (/@import\b/i.test(cleaned)) {
      throw new Error(`CSS @import in ${prop} is not allowed (canvas must be offline)`);
    }
    for (const match of cleaned.matchAll(CSS_URL_RE)) {
      const target = match[1] ?? match[2] ?? match[3] ?? "";
      if (!isAllowedOfflineUrl(target, true)) {
        throw new Error(
          `relative or external URL in ${prop} is not allowed (canvas must be offline)`
        );
      }
    }
    for (const match of cleaned.matchAll(CSS_IMAGE_SET_RE)) {
      const stripped = match[1]
        .replace(CSS_URL_RE, " ")
        .replace(/type\(\s*(?:"[^"]*"|'[^']*')\s*\)/gi, " ");
      for (const quoted of stripped.matchAll(CSS_QUOTED_RE)) {
        const target = quoted[1] ?? quoted[2] ?? "";
        if (!isAllowedOfflineUrl(target, false)) {
          throw new Error(
            `relative or external URL in ${prop} image-set() is not allowed (canvas must be offline)`
          );
        }
      }
    }
    return;
  }
  if (lowered === "srcset" || lowered === "imagesrcset") {
    if (!value.trim()) return;
    for (const match of value.matchAll(SRCSET_CANDIDATE_RE)) {
      if (!isAllowedOfflineUrl(match[1], false)) {
        throw new Error(
          `relative or external URL in ${prop} is not allowed (canvas must be offline)`
        );
      }
    }
    return;
  }
  if (URL_ATTRS.has(lowered)) {
    const allowFrag = FRAGMENT_ALLOWED_ATTRS.has(lowered);
    if (!isAllowedOfflineUrl(value, allowFrag)) {
      throw new Error(
        `relative or external URL in ${prop} assignment is not allowed (canvas must be offline)`
      );
    }
  }
}

const later = [];
const BUDGET = 300;
const NO = /^(has|is|contains|matches|includes|some|every|startsWith|endsWith|toggle|closest)/;
const CANVAS_2D_DRAW_METHODS = new Set([
  "fillRect",
  "strokeRect",
  "fillText",
  "strokeText",
  "fill",
  "stroke",
  "drawImage",
  "putImageData",
]);
const WEBGL_DRAW_METHODS = new Set([
  "clear",
  "drawArrays",
  "drawElements",
  "drawArraysInstanced",
  "drawElementsInstanced",
  "drawRangeElements",
]);
const BITMAP_DRAW_METHODS = new Set(["transferFromImageBitmap"]);

const drawnCanvases = new Set();
const elementMeta = new WeakMap();
const elementsById = new Map();

function hear(_type, heard) {
  if (typeof heard === "function") later.push(heard);
}

function hearWindow(type, heard) {
  if (String(type || "").toLowerCase() === "message") {
    throw new Error(MESSAGE_LISTENER_ERROR);
  }
  if (typeof heard === "function") later.push(heard);
}

function isElementMeta(meta) {
  return (
    meta !== undefined &&
    (meta.kind === "canvas" || meta.kind === "html-element" || meta.kind === "svg-element")
  );
}

function isNodeMeta(meta) {
  return (
    isElementMeta(meta) ||
    (meta !== undefined && (meta.kind === "document" || meta.kind === "fragment"))
  );
}

function syncIdIndex(node, oldId, newId) {
  const meta = elementMeta.get(node);
  if (!meta) return;
  if (oldId && elementsById.get(oldId) === node) {
    elementsById.delete(oldId);
  }
  if (newId && meta.mounted) {
    elementsById.set(newId, node);
  }
}

function setSubtreeMounted(node, mounted) {
  const meta = elementMeta.get(node);
  if (!meta) return;
  meta.mounted = mounted;
  if (meta.id) {
    if (mounted) {
      elementsById.set(meta.id, node);
    } else if (elementsById.get(meta.id) === node) {
      elementsById.delete(meta.id);
    }
  }
  for (const child of meta.children) {
    setSubtreeMounted(child, mounted);
  }
}

function detachNode(node) {
  const meta = elementMeta.get(node);
  if (!meta) return;
  if (meta.parent) {
    const parentMeta = elementMeta.get(meta.parent);
    if (parentMeta) {
      const idx = parentMeta.children.indexOf(node);
      if (idx !== -1) parentMeta.children.splice(idx, 1);
    }
    meta.parent = null;
  }
  setSubtreeMounted(node, false);
}

function attachChild(parent, child, { before = null, prepend = false } = {}) {
  const parentMeta = elementMeta.get(parent);
  const childMeta = elementMeta.get(child);
  if (!parentMeta || !childMeta) return child;
  if (childMeta.kind === "fragment") {
    const moved = [...childMeta.children];
    for (const grand of moved) {
      attachChild(parent, grand, { before, prepend });
    }
    return child;
  }
  if (!isElementMeta(childMeta) && childMeta.kind !== "text") return child;
  if (childMeta.parent) {
    const prevParentMeta = elementMeta.get(childMeta.parent);
    if (prevParentMeta) {
      const oldIdx = prevParentMeta.children.indexOf(child);
      if (oldIdx !== -1) prevParentMeta.children.splice(oldIdx, 1);
    }
  }
  childMeta.parent = parent;
  if (before) {
    const refIdx = parentMeta.children.indexOf(before);
    if (refIdx !== -1) {
      parentMeta.children.splice(refIdx, 0, child);
    } else {
      parentMeta.children.push(child);
    }
  } else if (prepend) {
    parentMeta.children.unshift(child);
  } else {
    parentMeta.children.push(child);
  }
  setSubtreeMounted(child, Boolean(parentMeta.mounted));
  return child;
}

function collectDescendants(root, out) {
  const meta = elementMeta.get(root);
  if (!meta || !meta.children) return;
  for (const child of meta.children) {
    const childMeta = elementMeta.get(child);
    if (isElementMeta(childMeta)) {
      out.push(child);
    }
    collectDescendants(child, out);
  }
}

function splitTopLevel(text, delimiter) {
  const parts = [];
  let depthParen = 0;
  let depthBracket = 0;
  let quote = "";
  let start = 0;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (quote) {
      if (ch === "\\" && i + 1 < text.length) {
        i += 1;
      } else if (ch === quote) {
        quote = "";
      }
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === "(") {
      depthParen += 1;
    } else if (ch === ")") {
      depthParen = Math.max(0, depthParen - 1);
    } else if (ch === "[") {
      depthBracket += 1;
    } else if (ch === "]") {
      depthBracket = Math.max(0, depthBracket - 1);
    } else if (ch === delimiter && depthParen === 0 && depthBracket === 0) {
      parts.push(text.slice(start, i).trim());
      start = i + 1;
    }
  }
  parts.push(text.slice(start).trim());
  return parts.filter(Boolean);
}

function tokenizeComplexSelector(selector) {
  const tokens = [];
  let i = 0;
  const len = selector.length;
  while (i < len) {
    while (i < len && /\s/.test(selector[i])) i += 1;
    if (i >= len) break;
    if (selector[i] === ">" || selector[i] === "+" || selector[i] === "~") {
      tokens.push({ type: "comb", value: selector[i] });
      i += 1;
      continue;
    }
    let start = i;
    let depthParen = 0;
    let depthBracket = 0;
    let quote = "";
    while (i < len) {
      const ch = selector[i];
      if (quote) {
        if (ch === "\\" && i + 1 < len) {
          i += 1;
        } else if (ch === quote) {
          quote = "";
        }
        i += 1;
        continue;
      }
      if (ch === '"' || ch === "'") {
        quote = ch;
      } else if (ch === "(") {
        depthParen += 1;
      } else if (ch === ")") {
        depthParen = Math.max(0, depthParen - 1);
      } else if (ch === "[") {
        depthBracket += 1;
      } else if (ch === "]") {
        depthBracket = Math.max(0, depthBracket - 1);
      } else if (
        depthParen === 0 &&
        depthBracket === 0 &&
        (/\s/.test(ch) || ch === ">" || ch === "+" || ch === "~")
      ) {
        break;
      }
      i += 1;
    }
    const compound = selector.slice(start, i);
    if (tokens.length > 0 && tokens[tokens.length - 1].type === "compound") {
      tokens.push({ type: "comb", value: " " });
    }
    tokens.push({ type: "compound", value: compound });
  }
  return tokens;
}

function matchesAttrCondition(meta, rawCondition) {
  const match = rawCondition.match(
    /^\s*([A-Za-z_][\w:-]*)(?:\s*([~|^$*]?=)\s*(?:"((?:\\.|[^"\\])*)"|'((?:\\.|[^'\\])*)'|([^\s\]"']+))(?:\s+([iIsS]))?)?\s*$/
  );
  if (!match) return false;
  const attrName = match[1].toLowerCase();
  const op = match[2];
  const hasAttr =
    meta.attrs.has(attrName) ||
    (attrName === "id" && Boolean(meta.id)) ||
    (attrName === "class" && meta.classes.size > 0);
  if (!hasAttr) return false;
  if (!op) return true;
  let actual =
    attrName === "id"
      ? meta.id
      : attrName === "class"
        ? [...meta.classes].join(" ")
        : (meta.attrs.get(attrName) ?? "");
  let expected = match[3] ?? match[4] ?? match[5] ?? "";
  if ((match[6] || "").toLowerCase() === "i") {
    actual = actual.toLowerCase();
    expected = expected.toLowerCase();
  }
  if (op === "=") return actual === expected;
  if (op === "~=") return expected !== "" && actual.split(/\s+/).includes(expected);
  if (op === "|=") return actual === expected || actual.startsWith(`${expected}-`);
  if (op === "^=") return expected !== "" && actual.startsWith(expected);
  if (op === "$=") return expected !== "" && actual.endsWith(expected);
  if (op === "*=") return expected !== "" && actual.includes(expected);
  return false;
}

function matchesCompound(el, compound) {
  const meta = elementMeta.get(el);
  if (!isElementMeta(meta)) return false;
  let i = 0;
  const len = compound.length;
  while (i < len) {
    const ch = compound[i];
    if (ch === "*") {
      i += 1;
    } else if (ch === "#") {
      i += 1;
      const start = i;
      while (i < len && /[\w-]/.test(compound[i])) i += 1;
      const expectedId = compound.slice(start, i);
      if (!expectedId || meta.id !== expectedId) return false;
    } else if (ch === ".") {
      i += 1;
      const start = i;
      while (i < len && /[\w-]/.test(compound[i])) i += 1;
      const expectedClass = compound.slice(start, i);
      if (!expectedClass || !meta.classes.has(expectedClass)) return false;
    } else if (ch === "[") {
      i += 1;
      const start = i;
      let quote = "";
      while (i < len) {
        if (quote) {
          if (compound[i] === "\\" && i + 1 < len) i += 2;
          else if (compound[i] === quote) {
            quote = "";
            i += 1;
          } else i += 1;
          continue;
        }
        if (compound[i] === '"' || compound[i] === "'") quote = compound[i];
        else if (compound[i] === "]") break;
        i += 1;
      }
      const cond = compound.slice(start, i);
      if (i < len && compound[i] === "]") i += 1;
      if (!matchesAttrCondition(meta, cond)) return false;
    } else if (ch === ":") {
      i += 1;
      if (i < len && compound[i] === ":") i += 1;
      const nameStart = i;
      while (i < len && /[\w-]/.test(compound[i])) i += 1;
      const pseudoName = compound.slice(nameStart, i).toLowerCase();
      let arg = "";
      if (i < len && compound[i] === "(") {
        i += 1;
        const argStart = i;
        let depth = 1;
        let quote = "";
        while (i < len && depth > 0) {
          if (quote) {
            if (compound[i] === "\\" && i + 1 < len) i += 2;
            else if (compound[i] === quote) {
              quote = "";
              i += 1;
            } else i += 1;
            continue;
          }
          if (compound[i] === '"' || compound[i] === "'") quote = compound[i];
          else if (compound[i] === "(") depth += 1;
          else if (compound[i] === ")") depth -= 1;
          i += 1;
        }
        arg = compound.slice(argStart, i - 1).trim();
      }
      if (pseudoName === "not" && arg) {
        if (matchesSelector(el, arg)) return false;
      } else if ((pseudoName === "is" || pseudoName === "where") && arg) {
        if (!matchesSelector(el, arg)) return false;
      }
    } else if (/[A-Za-z_]/.test(ch)) {
      const start = i;
      while (i < len && /[\w:-]/.test(compound[i])) i += 1;
      const expectedTag = compound.slice(start, i).toLowerCase();
      if (meta.tag !== expectedTag) return false;
    } else {
      return false;
    }
  }
  return true;
}

function previousElementSiblings(el) {
  const meta = elementMeta.get(el);
  if (!meta || !meta.parent) return [];
  const parentMeta = elementMeta.get(meta.parent);
  if (!parentMeta) return [];
  const idx = parentMeta.children.indexOf(el);
  if (idx <= 0) return [];
  const prev = [];
  for (let i = idx - 1; i >= 0; i -= 1) {
    const sib = parentMeta.children[i];
    if (isElementMeta(elementMeta.get(sib))) prev.push(sib);
  }
  return prev;
}

function matchesTokenChain(el, tokens, tokenIndex) {
  const token = tokens[tokenIndex];
  if (!token || token.type !== "compound") return false;
  if (!matchesCompound(el, token.value)) return false;
  if (tokenIndex === 0) return true;
  const comb = tokens[tokenIndex - 1];
  if (!comb || comb.type !== "comb") return false;
  const meta = elementMeta.get(el);
  if (comb.value === ">") {
    if (!meta || !meta.parent || !isElementMeta(elementMeta.get(meta.parent))) return false;
    return matchesTokenChain(meta.parent, tokens, tokenIndex - 2);
  }
  if (comb.value === " ") {
    let cur = meta ? meta.parent : null;
    while (cur) {
      const curMeta = elementMeta.get(cur);
      if (isElementMeta(curMeta) && matchesTokenChain(cur, tokens, tokenIndex - 2)) {
        return true;
      }
      cur = curMeta ? curMeta.parent : null;
    }
    return false;
  }
  if (comb.value === "+") {
    const prev = previousElementSiblings(el);
    return prev.length > 0 && matchesTokenChain(prev[0], tokens, tokenIndex - 2);
  }
  if (comb.value === "~") {
    return previousElementSiblings(el).some((sib) =>
      matchesTokenChain(sib, tokens, tokenIndex - 2)
    );
  }
  return false;
}

function matchesSelector(el, selector) {
  const raw = String(selector || "").trim();
  if (!raw) return false;
  for (const branch of splitTopLevel(raw, ",")) {
    const tokens = tokenizeComplexSelector(branch);
    if (tokens.length > 0 && matchesTokenChain(el, tokens, tokens.length - 1)) {
      return true;
    }
  }
  return false;
}

function makeNodeList(items) {
  const list = Object.create(null);
  for (let i = 0; i < items.length; i += 1) {
    list[i] = items[i];
  }
  list.length = items.length;
  list.item = (index) => (index >= 0 && index < items.length ? items[index] : null);
  list.forEach = (callback, thisArg) => {
    for (let i = 0; i < items.length; i += 1) {
      callback.call(thisArg, items[i], i, list);
    }
  };
  list.entries = function* () {
    for (let i = 0; i < items.length; i += 1) yield [i, items[i]];
  };
  list.keys = function* () {
    for (let i = 0; i < items.length; i += 1) yield i;
  };
  list.values = function* () {
    for (let i = 0; i < items.length; i += 1) yield items[i];
  };
  list[Symbol.iterator] = list.values;
  elementMeta.set(list, { kind: "nodelist" });
  return list;
}

function makeHTMLCollection(items) {
  const list = Object.create(null);
  for (let i = 0; i < items.length; i += 1) {
    list[i] = items[i];
  }
  list.length = items.length;
  list.item = (index) => (index >= 0 && index < items.length ? items[index] : null);
  list.namedItem = (name) => {
    const wanted = String(name);
    for (const el of items) {
      const meta = elementMeta.get(el);
      if (meta && (meta.id === wanted || meta.attrs.get("name") === wanted)) return el;
    }
    return null;
  };
  list[Symbol.iterator] = function* () {
    for (let i = 0; i < items.length; i += 1) yield items[i];
  };
  elementMeta.set(list, { kind: "htmlcollection" });
  return list;
}

function queryRoot(root, selector) {
  const candidates = [];
  collectDescendants(root, candidates);
  return candidates.filter((el) => matchesSelector(el, selector));
}

function makeClassList(meta) {
  const tokenList = {
    add: (...names) => {
      for (const n of names) {
        if (n) meta.classes.add(String(n));
      }
    },
    remove: (...names) => {
      for (const n of names) {
        meta.classes.delete(String(n));
      }
    },
    toggle: (name, force) => {
      const token = String(name);
      const on = force === undefined ? !meta.classes.has(token) : Boolean(force);
      if (on) meta.classes.add(token);
      else meta.classes.delete(token);
      return on;
    },
    replace: (oldToken, newToken) => {
      if (!meta.classes.has(String(oldToken))) return false;
      meta.classes.delete(String(oldToken));
      meta.classes.add(String(newToken));
      return true;
    },
    contains: (name) => meta.classes.has(String(name)),
    item: (index) => [...meta.classes][index] ?? null,
    get length() {
      return meta.classes.size;
    },
    toString: () => [...meta.classes].join(" "),
    [Symbol.iterator]: function* () {
      yield* meta.classes;
    },
  };
  elementMeta.set(tokenList, { kind: "domtokenlist" });
  return tokenList;
}

function makeDataset(meta) {
  const toAttr = (prop) =>
    `data-${String(prop).replace(/[A-Z]/g, (ch) => `-${ch.toLowerCase()}`)}`;
  return new Proxy(Object.create(null), {
    get(_t, key) {
      if (typeof key === "symbol") return undefined;
      return meta.attrs.get(toAttr(key));
    },
    set(_t, key, value) {
      if (typeof key === "string") meta.attrs.set(toAttr(key), String(value));
      return true;
    },
    deleteProperty(_t, key) {
      if (typeof key === "string") meta.attrs.delete(toAttr(key));
      return true;
    },
    has(_t, key) {
      return typeof key === "string" && meta.attrs.has(toAttr(key));
    },
  });
}

function parseVisibilityDecls(styleText) {
  const result = {
    display: "",
    displayImportant: false,
    visibility: "",
    visibilityImportant: false,
    opacity: "",
    opacityImportant: false,
  };
  for (const decl of String(styleText || "").split(";")) {
    const colon = decl.indexOf(":");
    if (colon === -1) continue;
    const prop = decl.slice(0, colon).trim().toLowerCase();
    if (prop !== "display" && prop !== "visibility" && prop !== "opacity") continue;
    const rawVal = decl.slice(colon + 1).trim();
    const important = /!important\s*$/i.test(rawVal);
    const val = rawVal.replace(/!important\s*$/i, "").trim().toLowerCase();
    if (prop === "display") {
      result.display = val;
      result.displayImportant = important;
    } else if (prop === "visibility") {
      result.visibility = val;
      result.visibilityImportant = important;
    } else if (prop === "opacity") {
      result.opacity = val;
      result.opacityImportant = important;
    }
  }
  return result;
}

function parseStyleHidden(styleText) {
  const decls = parseVisibilityDecls(styleText);
  const opNum = decls.opacity === "" ? NaN : Number.parseFloat(decls.opacity);
  return (
    decls.display === "none" ||
    decls.visibility === "hidden" ||
    (Number.isFinite(opNum) && opNum <= 0)
  );
}

function hasUnsupportedPseudo(selector) {
  let i = 0;
  const len = selector.length;
  let quote = "";
  let bracketDepth = 0;
  while (i < len) {
    const ch = selector[i];
    if (quote) {
      if (ch === "\\" && i + 1 < len) i += 2;
      else if (ch === quote) {
        quote = "";
        i += 1;
      } else i += 1;
      continue;
    }
    if (ch === '"' || ch === "'") {
      quote = ch;
      i += 1;
      continue;
    }
    if (ch === "[") {
      bracketDepth += 1;
      i += 1;
      continue;
    }
    if (ch === "]" && bracketDepth > 0) {
      bracketDepth -= 1;
      i += 1;
      continue;
    }
    if (bracketDepth === 0 && ch === ":") {
      if (i + 1 < len && selector[i + 1] === ":") return true;
      const start = i + 1;
      let end = start;
      while (end < len && /[\w-]/.test(selector[end])) end += 1;
      const name = selector.slice(start, end).toLowerCase();
      if (name !== "not" && name !== "is" && name !== "where") return true;
      if (end >= len || selector[end] !== "(") return true;
      i = end + 1;
      continue;
    }
    i += 1;
  }
  return false;
}

function selectorSpecificity(selector) {
  let ids = 0;
  let classesAttrs = 0;
  let tags = 0;
  const tokens = tokenizeComplexSelector(selector);
  for (const token of tokens) {
    if (token.type !== "compound") continue;
    const compound = token.value;
    let i = 0;
    while (i < compound.length) {
      const ch = compound[i];
      if (ch === "#") {
        ids += 1;
        i += 1;
        while (i < compound.length && /[\w-]/.test(compound[i])) i += 1;
      } else if (ch === ".") {
        classesAttrs += 1;
        i += 1;
        while (i < compound.length && /[\w-]/.test(compound[i])) i += 1;
      } else if (ch === "[") {
        classesAttrs += 1;
        while (i < compound.length && compound[i] !== "]") i += 1;
        if (i < compound.length) i += 1;
      } else if (ch === ":") {
        i += 1;
        if (i < compound.length && compound[i] === ":") i += 1;
        const nameStart = i;
        while (i < compound.length && /[\w-]/.test(compound[i])) i += 1;
        const pseudoName = compound.slice(nameStart, i).toLowerCase();
        if (i < compound.length && compound[i] === "(") {
          i += 1;
          const argStart = i;
          let depth = 1;
          let quote = "";
          while (i < compound.length && depth > 0) {
            if (quote) {
              if (compound[i] === "\\" && i + 1 < compound.length) i += 2;
              else if (compound[i] === quote) {
                quote = "";
                i += 1;
              } else i += 1;
              continue;
            }
            if (compound[i] === '"' || compound[i] === "'") quote = compound[i];
            else if (compound[i] === "(") depth += 1;
            else if (compound[i] === ")") depth -= 1;
            i += 1;
          }
          const arg = compound.slice(argStart, i - 1).trim();
          if (arg && (pseudoName === "not" || pseudoName === "is")) {
            let best = [0, 0, 0];
            for (const branch of splitTopLevel(arg, ",")) {
              const sp = selectorSpecificity(branch.trim());
              if (
                sp[0] > best[0] ||
                (sp[0] === best[0] && (sp[1] > best[1] || (sp[1] === best[1] && sp[2] > best[2])))
              ) {
                best = sp;
              }
            }
            ids += best[0];
            classesAttrs += best[1];
            tags += best[2];
          }
        }
      } else if (/[A-Za-z_]/.test(ch)) {
        tags += 1;
        while (i < compound.length && /[\w:-]/.test(compound[i])) i += 1;
      } else {
        i += 1;
      }
    }
  }
  return [ids, classesAttrs, tags];
}

function parseCssVisibilityRules(styleBlocks) {
  const rules = [];
  let seq = 0;
  const parseBlockText = (cssText) => {
    const cleaned = String(cssText || "").replace(/\/\*[\s\S]*?\*\//g, "");
    let i = 0;
    const len = cleaned.length;
    while (i < len) {
      while (i < len && /\s/.test(cleaned[i])) i += 1;
      if (i >= len) break;
      const start = i;
      let braceIdx = -1;
      let semiIdx = -1;
      let quote = "";
      while (i < len) {
        const ch = cleaned[i];
        if (quote) {
          if (ch === "\\" && i + 1 < len) i += 2;
          else if (ch === quote) {
            quote = "";
            i += 1;
          } else i += 1;
          continue;
        }
        if (ch === '"' || ch === "'") quote = ch;
        else if (ch === "{") {
          braceIdx = i;
          break;
        } else if (ch === ";" && cleaned[start] === "@") {
          semiIdx = i;
          break;
        }
        i += 1;
      }
      if (semiIdx !== -1) {
        i = semiIdx + 1;
        continue;
      }
      if (braceIdx === -1) break;
      const prelude = cleaned.slice(start, braceIdx).trim();
      let depth = 1;
      let j = braceIdx + 1;
      quote = "";
      while (j < len && depth > 0) {
        const ch = cleaned[j];
        if (quote) {
          if (ch === "\\" && j + 1 < len) j += 2;
          else if (ch === quote) {
            quote = "";
            j += 1;
          } else j += 1;
          continue;
        }
        if (ch === '"' || ch === "'") quote = ch;
        else if (ch === "{") depth += 1;
        else if (ch === "}") depth -= 1;
        j += 1;
      }
      const body = cleaned.slice(braceIdx + 1, depth === 0 ? j - 1 : j);
      i = j;
      if (prelude.startsWith("@")) {
        const lowerPrelude = prelude.toLowerCase();
        if (
          lowerPrelude.startsWith("@media") &&
          !/\bprint\b/.test(lowerPrelude) &&
          !/prefers-reduced-motion/.test(lowerPrelude) &&
          !/max-width\s*:\s*[0-6]\d\dpx/.test(lowerPrelude)
        ) {
          parseBlockText(body);
        }
        continue;
      }
      const decls = parseVisibilityDecls(body);
      if (decls.display === "" && decls.visibility === "" && decls.opacity === "") continue;
      for (const rawSel of splitTopLevel(prelude, ",")) {
        const sel = rawSel.trim();
        if (!sel || hasUnsupportedPseudo(sel)) continue;
        if (!/\.[A-Za-z_-][\w-]*/.test(sel)) continue;
        const [ids, classesAttrs, tags] = selectorSpecificity(sel);
        seq += 1;
        rules.push({
          selector: sel,
          display: decls.display,
          orderDisplay: [decls.displayImportant ? 1 : 0, ids, classesAttrs, tags, seq],
          visibility: decls.visibility,
          orderVisibility: [decls.visibilityImportant ? 1 : 0, ids, classesAttrs, tags, seq],
          opacity: decls.opacity,
          orderOpacity: [decls.opacityImportant ? 1 : 0, ids, classesAttrs, tags, seq],
        });
      }
    }
  };
  for (const block of styleBlocks) {
    parseBlockText(block);
  }
  return rules;
}

const cssVisibilityRules = parseCssVisibilityRules(manifestStyleBlocks);

function compareCssOrder(a, b) {
  for (let i = 0; i < a.length; i += 1) {
    if (a[i] !== b[i]) return a[i] - b[i];
  }
  return 0;
}

function isElementHidden(el, meta) {
  if (!meta.visible) return true;
  let display = "";
  let visibility = "";
  let opacity = "";
  let displayOrder = [-1, -1, -1, -1, -1];
  let visibilityOrder = [-1, -1, -1, -1, -1];
  let opacityOrder = [-1, -1, -1, -1, -1];

  for (const rule of cssVisibilityRules) {
    if (!matchesSelector(el, rule.selector)) continue;
    if (rule.display !== "" && compareCssOrder(rule.orderDisplay, displayOrder) >= 0) {
      display = rule.display;
      displayOrder = rule.orderDisplay;
    }
    if (rule.visibility !== "" && compareCssOrder(rule.orderVisibility, visibilityOrder) >= 0) {
      visibility = rule.visibility;
      visibilityOrder = rule.orderVisibility;
    }
    if (rule.opacity !== "" && compareCssOrder(rule.orderOpacity, opacityOrder) >= 0) {
      opacity = rule.opacity;
      opacityOrder = rule.orderOpacity;
    }
  }

  const inline = meta.inlineVisibility;
  if (inline) {
    if (inline.display !== "" && (displayOrder[0] !== 1 || inline.displayImportant)) {
      display = inline.display;
    }
    if (inline.visibility !== "" && (visibilityOrder[0] !== 1 || inline.visibilityImportant)) {
      visibility = inline.visibility;
    }
    if (inline.opacity !== "" && (opacityOrder[0] !== 1 || inline.opacityImportant)) {
      opacity = inline.opacity;
    }
  }

  const opNum = opacity === "" ? NaN : Number.parseFloat(opacity);
  return (
    display === "none" ||
    visibility === "hidden" ||
    (Number.isFinite(opNum) && opNum <= 0)
  );
}

function makeStyleProxy(meta = null) {
  const values = new Map();
  const importantFlags = new Map();
  if (meta && meta.inlineVisibility) {
    if (meta.inlineVisibility.display !== "") {
      values.set("display", meta.inlineVisibility.display);
      importantFlags.set("display", meta.inlineVisibility.displayImportant);
    }
    if (meta.inlineVisibility.visibility !== "") {
      values.set("visibility", meta.inlineVisibility.visibility);
      importantFlags.set("visibility", meta.inlineVisibility.visibilityImportant);
    }
    if (meta.inlineVisibility.opacity !== "") {
      values.set("opacity", meta.inlineVisibility.opacity);
      importantFlags.set("opacity", meta.inlineVisibility.opacityImportant);
    }
  }
  const syncVisibility = () => {
    if (!meta) return;
    const display = String(values.get("display") || "").trim().toLowerCase();
    const visibility = String(values.get("visibility") || "").trim().toLowerCase();
    const opacityRaw = String(values.get("opacity") || "").trim();
    const opacityNum = opacityRaw === "" ? NaN : Number.parseFloat(opacityRaw);
    meta.inlineVisibility = {
      display,
      displayImportant: Boolean(importantFlags.get("display")),
      visibility,
      visibilityImportant: Boolean(importantFlags.get("visibility")),
      opacity: opacityRaw.toLowerCase(),
      opacityImportant: Boolean(importantFlags.get("opacity")),
    };
    meta.styleHidden =
      display === "none" ||
      visibility === "hidden" ||
      (Number.isFinite(opacityNum) && opacityNum <= 0);
  };
  const proxy = new Proxy(Object.create(null), {
    get(_t, key) {
      if (typeof key === "symbol" || key === "then") return undefined;
      if (key === "setProperty") {
        return (prop, val, priority) => {
          if (typeof prop === "string") {
            const lower = prop.toLowerCase();
            const rawStr = String(val ?? "");
            assertOfflineUrl(prop, rawStr);
            const cleanVal = rawStr.replace(/!important\s*$/i, "").trim();
            values.set(lower, cleanVal);
            importantFlags.set(
              lower,
              String(priority || "").trim().toLowerCase() === "important" ||
                /!important\s*$/i.test(rawStr)
            );
            syncVisibility();
          }
        };
      }
      if (key === "getPropertyValue") {
        return (prop) => values.get(String(prop || "").toLowerCase()) ?? "";
      }
      if (key === "removeProperty") {
        return (prop) => {
          const k = String(prop || "").toLowerCase();
          const prev = values.get(k) ?? "";
          values.delete(k);
          importantFlags.delete(k);
          syncVisibility();
          return prev;
        };
      }
      if (values.has(key)) return values.get(key);
      return "";
    },
    set(_t, key, value) {
      if (typeof key === "string") {
        const strVal = String(value ?? "");
        assertOfflineUrl(key, strVal);
        const lower = key.toLowerCase();
        if (lower === "csstext") {
          values.delete("display");
          values.delete("visibility");
          values.delete("opacity");
          importantFlags.delete("display");
          importantFlags.delete("visibility");
          importantFlags.delete("opacity");
          const parsed = parseVisibilityDecls(strVal);
          if (parsed.display !== "") {
            values.set("display", parsed.display);
            importantFlags.set("display", parsed.displayImportant);
          }
          if (parsed.visibility !== "") {
            values.set("visibility", parsed.visibility);
            importantFlags.set("visibility", parsed.visibilityImportant);
          }
          if (parsed.opacity !== "") {
            values.set("opacity", parsed.opacity);
            importantFlags.set("opacity", parsed.opacityImportant);
          }
          values.set(key, strVal);
          values.set(lower, strVal);
        } else {
          const cleanVal = strVal.replace(/!important\s*$/i, "").trim();
          values.set(key, cleanVal);
          values.set(lower, cleanVal);
          importantFlags.set(lower, /!important\s*$/i.test(strVal));
        }
        syncVisibility();
      }
      return true;
    },
  });
  elementMeta.set(proxy, { kind: "style" });
  return proxy;
}

const VOID_TAGS = new Set([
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
]);
const INLINE_HTML_TAG_RE = /<(\/?)([A-Za-z][\w:-]*)((?:\s+[^<>]*?)?)(\/?)>/g;
const INLINE_ATTR_RE =
  /([A-Za-z_:][\w:.-]*)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g;

const SVG_PRIMITIVE_TAGS = new Set([
  "path",
  "circle",
  "ellipse",
  "rect",
  "polygon",
  "polyline",
  "line",
  "use",
  "image",
]);

function populateFromInnerHTML(container, htmlText) {
  const containerMeta = elementMeta.get(container);
  if (!containerMeta) return;
  for (const child of [...containerMeta.children]) {
    detachNode(child);
  }
  containerMeta.textLen = 0;
  const stripped = String(htmlText || "").replace(/<!--[\s\S]*?-->/g, "");
  const stack = [container];
  let cursor = 0;
  for (const match of stripped.matchAll(INLINE_HTML_TAG_RE)) {
    const matchIndex = match.index ?? 0;
    if (matchIndex > cursor) {
      const textChunk = stripped.slice(cursor, matchIndex).trim();
      if (textChunk) {
        const currentMeta = elementMeta.get(stack[stack.length - 1]);
        if (currentMeta) currentMeta.textLen = (currentMeta.textLen || 0) + textChunk.length;
      }
    }
    cursor = matchIndex + match[0].length;
    const isClose = match[1] === "/";
    const tag = match[2].toLowerCase();
    const rawAttrs = match[3] || "";
    const selfClose = match[4] === "/";
    if (isClose) {
      for (let i = stack.length - 1; i >= 1; i -= 1) {
        if (elementMeta.get(stack[i])?.tag === tag) {
          stack.length = i;
          break;
        }
      }
      continue;
    }
    const attrs = new Map();
    for (const am of rawAttrs.matchAll(INLINE_ATTR_RE)) {
      const name = am[1].toLowerCase();
      const val = am[2] ?? am[3] ?? am[4] ?? "";
      assertOfflineUrl(name, val);
      attrs.set(name, val);
    }
    const parent = stack[stack.length - 1];
    const parentMeta = elementMeta.get(parent);
    const inSvg = tag === "svg" || parentMeta?.ns === "svg";
    const styleAttr = attrs.get("style") || "";
    const srcAttr = String(attrs.get("src") || "").trim().toLowerCase();
    const hasVisual =
      (inSvg && SVG_PRIMITIVE_TAGS.has(tag)) ||
      (tag === "img" && (srcAttr.startsWith("data:") || srcAttr.startsWith("blob:")));
    const child = makeElement({
      tag,
      ns: inSvg ? "svg" : "html",
      id: attrs.get("id") || "",
      classes: (attrs.get("class") || "").split(/\s+/).filter(Boolean),
      attrs: Object.fromEntries(attrs),
      mounted: Boolean(parentMeta?.mounted),
      visible: !attrs.has("hidden") && !parseStyleHidden(styleAttr),
      hasVisual,
    });
    attachChild(parent, child);
    if (!selfClose && !VOID_TAGS.has(tag)) {
      stack.push(child);
    }
  }
  if (cursor < stripped.length) {
    const tailText = stripped.slice(cursor).trim();
    if (tailText) {
      const currentMeta = elementMeta.get(stack[stack.length - 1]);
      if (currentMeta) currentMeta.textLen = (currentMeta.textLen || 0) + tailText.length;
    }
  }
}

function makeContext(ctxKind, ownerCanvas) {
  const ownerMeta = elementMeta.get(ownerCanvas);
  const drawTarget =
    ownerMeta && ownerMeta.kind === "offscreen-canvas" && ownerMeta.ownerTarget
      ? ownerMeta.ownerTarget
      : ownerCanvas;
  return standIn({
    kind: ctxKind,
    ownerCanvas: drawTarget,
  });
}

function makeElement({
  tag,
  ns = "html",
  id = "",
  classes = [],
  attrs = {},
  mounted = false,
  visible = true,
  kind = null,
  textLen = 0,
  hasVisual = false,
}) {
  const lowerTag = String(tag || "").toLowerCase();
  const resolvedKind =
    kind ??
    (ns === "svg"
      ? "svg-element"
      : ns === "html" && lowerTag === "canvas"
        ? "canvas"
        : "html-element");
  const attrMap = new Map();
  for (const [k, v] of Object.entries(attrs || {})) {
    attrMap.set(k.toLowerCase(), String(v ?? ""));
  }
  const resolvedId = id || attrMap.get("id") || "";
  if (resolvedId) attrMap.set("id", resolvedId);
  const classSet = new Set(classes);
  if (attrMap.has("class")) {
    for (const token of attrMap.get("class").split(/\s+/)) {
      if (token) classSet.add(token);
    }
  }
  const styleAttr = attrMap.get("style") || "";
  const meta = {
    kind: resolvedKind,
    tag: lowerTag,
    ns,
    id: resolvedId,
    classes: classSet,
    attrs: attrMap,
    mounted: Boolean(mounted),
    visible: Boolean(visible),
    styleHidden: parseStyleHidden(styleAttr),
    inlineVisibility: parseVisibilityDecls(styleAttr),
    textLen: Number(textLen) || 0,
    hasVisual: Boolean(hasVisual),
    parent: null,
    children: [],
  };
  return standIn(meta);
}

function standIn(kindOrMeta = "generic") {
  const meta =
    typeof kindOrMeta === "string" ? { kind: kindOrMeta } : kindOrMeta;
  const kept = new Map();

  if (meta.kind === "canvas" || meta.kind === "offscreen-canvas") {
    const parsedW = Number.parseFloat(meta.attrs?.get("width") ?? "");
    const parsedH = Number.parseFloat(meta.attrs?.get("height") ?? "");
    kept.set("width", Number.isFinite(parsedW) && parsedW >= 0 ? parsedW : 300);
    kept.set("height", Number.isFinite(parsedH) && parsedH >= 0 ? parsedH : 150);
  }
  if (isElementMeta(meta) && meta.attrs?.has("value")) {
    kept.set("value", meta.attrs.get("value"));
  }

  let classListCache = null;
  let datasetCache = null;
  let styleCache = null;

  const proxy = new Proxy(function () {}, {
    get(_, key) {
      if (key === Symbol.toPrimitive) return (hint) => (hint === "number" ? 1 : "1");
      if (key === Symbol.iterator) return function* () {};
      if (typeof key === "symbol" || key === "then") return undefined;
      if (kept.has(key)) return kept.get(key);

      if (meta.kind === "ctx2d" || meta.kind === "webgl" || meta.kind === "webgl2" || meta.kind === "bitmaprenderer") {
        if (key === "canvas") return meta.ownerCanvas;
        const isDraw =
          (meta.kind === "ctx2d" && CANVAS_2D_DRAW_METHODS.has(key)) ||
          ((meta.kind === "webgl" || meta.kind === "webgl2") && WEBGL_DRAW_METHODS.has(key)) ||
          (meta.kind === "bitmaprenderer" && BITMAP_DRAW_METHODS.has(key));
        if (isDraw) {
          const drawFn = (..._args) => {
            if (meta.ownerCanvas) {
              drawnCanvases.add(meta.ownerCanvas);
            }
            return standIn("generic");
          };
          kept.set(key, drawFn);
          return drawFn;
        }
      }

      if (key === "getContext") {
        if (meta.kind === "canvas" || meta.kind === "offscreen-canvas") {
          return (ctxType) => {
            const lowered = String(ctxType || "").toLowerCase();
            const ctxKind =
              lowered === "webgl2"
                ? "webgl2"
                : lowered.includes("webgl")
                  ? "webgl"
                  : lowered === "bitmaprenderer"
                    ? "bitmaprenderer"
                    : "ctx2d";
            return makeContext(ctxKind, proxy);
          };
        }
        return undefined;
      }

      if (key === "transferControlToOffscreen") {
        if (meta.kind === "canvas") {
          return () =>
            standIn({
              kind: "offscreen-canvas",
              mounted: false,
              visible: true,
              ownerTarget: proxy,
            });
        }
        return undefined;
      }

      if (isElementMeta(meta) || meta.kind === "document" || meta.kind === "fragment") {
        if (key === "nodeName" || key === "tagName") {
          if (meta.kind === "document") return "#document";
          if (meta.kind === "fragment") return "#document-fragment";
          return meta.ns === "svg" ? meta.tag : meta.tag.toUpperCase();
        }
        if (key === "nodeType") {
          return meta.kind === "document" ? 9 : meta.kind === "fragment" ? 11 : 1;
        }
        if (key === "isConnected") return Boolean(meta.mounted);
        if (key === "parentNode" || key === "parentElement") return meta.parent ?? null;
        if (key === "children") return makeHTMLCollection(meta.children);
        if (key === "childNodes") return makeNodeList(meta.children);
        if (key === "firstChild" || key === "firstElementChild") return meta.children[0] ?? null;
        if (key === "lastChild" || key === "lastElementChild") {
          return meta.children.length ? meta.children[meta.children.length - 1] : null;
        }
        if (key === "nextSibling" || key === "nextElementSibling") {
          const pMeta = meta.parent ? elementMeta.get(meta.parent) : null;
          if (!pMeta) return null;
          const idx = pMeta.children.indexOf(proxy);
          return idx >= 0 && idx + 1 < pMeta.children.length ? pMeta.children[idx + 1] : null;
        }
        if (key === "previousSibling" || key === "previousElementSibling") {
          const pMeta = meta.parent ? elementMeta.get(meta.parent) : null;
          if (!pMeta) return null;
          const idx = pMeta.children.indexOf(proxy);
          return idx > 0 ? pMeta.children[idx - 1] : null;
        }
        if (key === "appendChild") return (node) => attachChild(proxy, node);
        if (key === "insertBefore") return (node, ref) => attachChild(proxy, node, { before: ref });
        if (key === "append") {
          return (...nodes) => {
            for (const n of nodes) {
              if (n && (typeof n === "object" || typeof n === "function") && elementMeta.has(n)) {
                attachChild(proxy, n);
              }
            }
          };
        }
        if (key === "prepend") {
          return (...nodes) => {
            for (let i = nodes.length - 1; i >= 0; i -= 1) {
              const n = nodes[i];
              if (n && (typeof n === "object" || typeof n === "function") && elementMeta.has(n)) {
                attachChild(proxy, n, { prepend: true });
              }
            }
          };
        }
        if (key === "replaceChild") {
          return (newNode, oldNode) => {
            attachChild(proxy, newNode, { before: oldNode });
            detachNode(oldNode);
            return oldNode;
          };
        }
        if (key === "replaceChildren") {
          return (...nodes) => {
            for (const child of [...meta.children]) detachNode(child);
            let nextTextLen = 0;
            for (const n of nodes) {
              if (typeof n === "string" || typeof n === "number") {
                nextTextLen += String(n).trim().length;
              } else if (n && (typeof n === "object" || typeof n === "function") && elementMeta.has(n)) {
                attachChild(proxy, n);
              }
            }
            meta.textLen = nextTextLen;
          };
        }
        if (key === "removeChild") {
          return (node) => {
            detachNode(node);
            return node;
          };
        }
        if (key === "contains") {
          return (other) => {
            let cur = other;
            while (cur) {
              if (cur === proxy) return true;
              cur = elementMeta.get(cur)?.parent ?? null;
            }
            return false;
          };
        }
        if (key === "querySelector") {
          return (selector) => {
            const found = queryRoot(proxy, selector);
            return found.length > 0 ? found[0] : null;
          };
        }
        if (key === "querySelectorAll") {
          return (selector) => makeNodeList(queryRoot(proxy, selector));
        }
        if (key === "getElementsByTagName") {
          return (tagName) => {
            const wanted = String(tagName || "").toLowerCase();
            const all = [];
            collectDescendants(proxy, all);
            return makeHTMLCollection(
              wanted === "*" ? all : all.filter((el) => elementMeta.get(el)?.tag === wanted)
            );
          };
        }
        if (key === "getElementsByClassName") {
          return (classNames) => {
            const needed = String(classNames || "").split(/\s+/).filter(Boolean);
            const all = [];
            collectDescendants(proxy, all);
            return makeHTMLCollection(
              needed.length === 0
                ? []
                : all.filter((el) => {
                    const m = elementMeta.get(el);
                    return m && needed.every((cls) => m.classes.has(cls));
                  })
            );
          };
        }
      }

      if (isElementMeta(meta)) {
        if (key === "id") return meta.id;
        if (key === "className") return [...meta.classes].join(" ");
        if (key === "classList") {
          classListCache ??= makeClassList(meta);
          return classListCache;
        }
        if (key === "dataset") {
          datasetCache ??= makeDataset(meta);
          return datasetCache;
        }
        if (key === "style") {
          styleCache ??= makeStyleProxy(meta);
          return styleCache;
        }
        if (key === "hidden") return !meta.visible;
        if (key === "clientWidth" || key === "offsetWidth") {
          return meta.kind === "canvas" ? kept.get("width") : 1280;
        }
        if (key === "clientHeight" || key === "offsetHeight") {
          return meta.kind === "canvas" ? kept.get("height") : 720;
        }
        if (key === "getBoundingClientRect") {
          return () => {
            const w = meta.kind === "canvas" ? Number(kept.get("width")) || 300 : 1280;
            const h = meta.kind === "canvas" ? Number(kept.get("height")) || 150 : 720;
            return { x: 0, y: 0, left: 0, top: 0, right: w, bottom: h, width: w, height: h };
          };
        }
        if (key === "getAttribute") {
          return (attr) => meta.attrs.get(String(attr || "").toLowerCase()) ?? null;
        }
        if (key === "hasAttribute") {
          return (attr) => meta.attrs.has(String(attr || "").toLowerCase());
        }
        if (key === "removeAttribute") {
          return (attr) => {
            const lower = String(attr || "").toLowerCase();
            meta.attrs.delete(lower);
            if (lower === "id") {
              const oldId = meta.id;
              meta.id = "";
              syncIdIndex(proxy, oldId, "");
            } else if (lower === "class") {
              meta.classes.clear();
            } else if (lower === "hidden") {
              meta.visible = true;
            } else if (lower === "style") {
              meta.styleHidden = false;
              meta.inlineVisibility = parseVisibilityDecls("");
            }
          };
        }
        if (key === "setAttribute") {
          return (attr, val) => {
            if (typeof attr === "string") {
              const strVal = String(val ?? "");
              assertOfflineUrl(attr, strVal);
              const lower = attr.toLowerCase();
              meta.attrs.set(lower, strVal);
              if (lower === "id") {
                const oldId = meta.id;
                meta.id = strVal;
                syncIdIndex(proxy, oldId, strVal);
              } else if (lower === "class") {
                meta.classes.clear();
                for (const tok of strVal.split(/\s+/)) if (tok) meta.classes.add(tok);
              } else if (lower === "hidden") {
                meta.visible = false;
              } else if (lower === "style") {
                meta.styleHidden = parseStyleHidden(strVal);
                meta.inlineVisibility = parseVisibilityDecls(strVal);
              } else if (meta.kind === "canvas" && (lower === "width" || lower === "height")) {
                const parsed = Number.parseFloat(strVal);
                if (Number.isFinite(parsed) && parsed >= 0) kept.set(lower, parsed);
              }
            }
          };
        }
        if (key === "setAttributeNS") {
          return (_ns, attr, val) => {
            if (typeof attr === "string") {
              const strVal = String(val ?? "");
              assertOfflineUrl(attr, strVal);
              meta.attrs.set(attr.toLowerCase(), strVal);
            }
          };
        }
        if (key === "matches") return (selector) => matchesSelector(proxy, selector);
        if (key === "closest") {
          return (selector) => {
            let cur = proxy;
            while (cur) {
              const m = elementMeta.get(cur);
              if (isElementMeta(m) && matchesSelector(cur, selector)) return cur;
              cur = m ? m.parent : null;
            }
            return null;
          };
        }
        if (key === "remove") return () => detachNode(proxy);
        if (key === "before" || key === "after") {
          return (...nodes) => {
            if (!meta.parent) return;
            const pMeta = elementMeta.get(meta.parent);
            const idx = pMeta ? pMeta.children.indexOf(proxy) : -1;
            const ref =
              key === "before"
                ? proxy
                : pMeta && idx >= 0 && idx + 1 < pMeta.children.length
                  ? pMeta.children[idx + 1]
                  : null;
            for (const n of nodes) {
              if (n && (typeof n === "object" || typeof n === "function") && elementMeta.has(n)) {
                attachChild(meta.parent, n, { before: ref });
              }
            }
          };
        }
        if (key === "replaceWith") {
          return (...nodes) => {
            const parent = meta.parent;
            if (!parent) return;
            for (const n of nodes) {
              if (n && (typeof n === "object" || typeof n === "function") && elementMeta.has(n)) {
                attachChild(parent, n, { before: proxy });
              }
            }
            detachNode(proxy);
          };
        }
        if (key === "insertAdjacentElement") {
          return (position, node) => {
            const pos = String(position || "").toLowerCase();
            if (pos === "afterbegin") attachChild(proxy, node, { prepend: true });
            else if (pos === "beforeend") attachChild(proxy, node);
            else if ((pos === "beforebegin" || pos === "afterend") && meta.parent) {
              const pMeta = elementMeta.get(meta.parent);
              const idx = pMeta ? pMeta.children.indexOf(proxy) : -1;
              const ref =
                pos === "beforebegin"
                  ? proxy
                  : pMeta && idx >= 0 && idx + 1 < pMeta.children.length
                    ? pMeta.children[idx + 1]
                    : null;
              attachChild(meta.parent, node, { before: ref });
            }
            return node;
          };
        }
        if (key === "cloneNode") {
          return () =>
            makeElement({
              tag: meta.tag,
              ns: meta.ns,
              id: meta.id,
              classes: [...meta.classes],
              attrs: Object.fromEntries(meta.attrs),
              mounted: false,
              visible: meta.visible,
            });
        }
      }

      if (meta.kind === "text") {
        if (key === "nodeType") return 3;
        if (key === "nodeName") return "#text";
        if (key === "nodeValue" || key === "data" || key === "textContent") {
          return meta.textValue ?? "";
        }
        if (key === "isConnected") return Boolean(meta.mounted);
        if (key === "parentNode" || key === "parentElement") return meta.parent ?? null;
        if (key === "remove") return () => detachNode(proxy);
      }

      if (meta.kind === "document") {
        if (key === "getElementById") {
          return (id) => elementsById.get(String(id)) ?? null;
        }
        if (key === "createElement") {
          return (tagName) =>
            makeElement({
              tag: String(tagName || "div").toLowerCase(),
              ns: "html",
              mounted: false,
              visible: true,
            });
        }
        if (key === "createElementNS") {
          return (ns, tagName) => {
            const nsStr = String(ns || "");
            const tag = String(tagName || "div").toLowerCase();
            const resolvedNs = nsStr.includes("svg")
              ? "svg"
              : nsStr === "" || nsStr === "http://www.w3.org/1999/xhtml"
                ? "html"
                : "xml";
            return makeElement({
              tag,
              ns: resolvedNs,
              mounted: false,
              visible: true,
            });
          };
        }
        if (key === "createDocumentFragment") {
          return () =>
            standIn({
              kind: "fragment",
              tag: "#document-fragment",
              ns: "html",
              mounted: false,
              visible: true,
              parent: null,
              children: [],
            });
        }
        if (key === "createTextNode") {
          return (text) => {
            const textStr = String(text ?? "");
            return standIn({
              kind: "text",
              tag: "#text",
              ns: "html",
              mounted: false,
              visible: true,
              parent: null,
              children: [],
              textValue: textStr,
              textLen: textStr.trim().length,
            });
          };
        }
        if (key === "createComment") {
          return () => standIn("generic");
        }
      }

      if (key === "length" || key === "size") return 0;
      if (key === "addEventListener") return hear;
      if (key === "setAttribute") {
        return (attr, val) => {
          if (typeof attr === "string") assertOfflineUrl(attr, val);
        };
      }
      if (key === "setAttributeNS") {
        return (_ns, attr, val) => {
          if (typeof attr === "string") assertOfflineUrl(attr, val);
        };
      }
      if (key === "toString" || key === "toFixed" || key === "toJSON") return () => "1";
      if (key === "valueOf") return () => 1;
      const made = NO.test(key) ? () => false : standIn("generic");
      kept.set(key, made);
      return made;
    },
    set(_, key, value) {
      if (typeof key === "string") {
        assertOfflineUrl(key, value);
        if (key.startsWith("on") && typeof value === "function") later.push(value);
        if (meta.kind === "text") {
          if (key === "nodeValue" || key === "data" || key === "textContent") {
            const textStr = String(value ?? "");
            meta.textValue = textStr;
            meta.textLen = textStr.trim().length;
          }
        }
        if (isElementMeta(meta)) {
          if (key === "id") {
            const oldId = meta.id;
            meta.id = String(value ?? "");
            meta.attrs.set("id", meta.id);
            syncIdIndex(proxy, oldId, meta.id);
            return true;
          }
          if (key === "className") {
            meta.classes.clear();
            const text = String(value ?? "");
            meta.attrs.set("class", text);
            for (const tok of text.split(/\s+/)) if (tok) meta.classes.add(tok);
            return true;
          }
          if (key === "hidden") {
            meta.visible = !value;
            return true;
          }
          if (key === "innerHTML") {
            populateFromInnerHTML(proxy, value);
            kept.set(key, String(value ?? ""));
            return true;
          }
          if (key === "textContent" || key === "innerText") {
            for (const child of [...meta.children]) {
              detachNode(child);
            }
            const textStr = String(value ?? "");
            meta.textLen = textStr.trim().length;
            kept.set(key, textStr);
            return true;
          }
        }
      }
      kept.set(key, value);
      return true;
    },
    has: () => true,
    apply: () => standIn("generic"),
    construct: () => standIn("generic"),
    deleteProperty: () => true,
    ownKeys: () => [],
    getOwnPropertyDescriptor: () => undefined,
  });

  elementMeta.set(proxy, meta);
  return proxy;
}

// Build the real DOM tree from parsed fragment elements (or fallback ID lists).
const docProxy = standIn({
  kind: "document",
  tag: "#document",
  ns: "html",
  mounted: true,
  visible: true,
  parent: null,
  children: [],
});
const docElProxy = makeElement({ tag: "html", ns: "html", mounted: true, visible: true });
const headProxy = makeElement({ tag: "head", ns: "html", mounted: true, visible: true });
const bodyProxy = makeElement({ tag: "body", ns: "html", mounted: true, visible: true });
attachChild(docProxy, docElProxy);
attachChild(docElProxy, headProxy);
attachChild(docElProxy, bodyProxy);
docProxy.documentElement = docElProxy;
docProxy.head = headProxy;
docProxy.body = bodyProxy;

if (manifestElements !== null) {
  const created = [];
  for (const entry of manifestElements) {
    const inTemplate = Boolean(entry.inTemplate);
    const el = makeElement({
      tag: entry.tag,
      ns: entry.inSvg ? "svg" : "html",
      id: entry.id || "",
      classes: Array.isArray(entry.classes) ? entry.classes : [],
      attrs: entry.attrs && typeof entry.attrs === "object" ? entry.attrs : {},
      mounted: !inTemplate,
      visible: Boolean(entry.visible),
      textLen: typeof entry.textLen === "number" ? entry.textLen : 0,
      hasVisual: Boolean(entry.hasVisual),
    });
    created.push(el);
    if (!inTemplate) {
      const parentIdx = typeof entry.parentIndex === "number" ? entry.parentIndex : -1;
      const parentNode = parentIdx >= 0 && parentIdx < created.length ? created[parentIdx] : bodyProxy;
      attachChild(parentNode, el);
    }
  }
} else {
  // Backwards-compatible synthesis when dry_run_scripts() is called directly without parsed HTML.
  const seen = new Set();
  for (const cid of canvasIdSet) {
    seen.add(cid);
    attachChild(
      bodyProxy,
      makeElement({ tag: "canvas", ns: "html", id: cid, mounted: true, visible: true })
    );
  }
  for (const id of elementIds) {
    if (seen.has(id)) continue;
    seen.add(id);
    attachChild(
      bodyProxy,
      makeElement({ tag: "div", ns: "html", id, mounted: true, visible: true })
    );
  }
}

function makeConstructorStub(ctorName, matcher, constructFactory = null) {
  const proto = Object.create(null);
  const ctor = new Proxy(function () {}, {
    get(_target, key) {
      if (key === Symbol.hasInstance) {
        return (instance) => {
          if (instance == null || (typeof instance !== "object" && typeof instance !== "function")) {
            return false;
          }
          const meta = elementMeta.get(instance);
          if (meta === undefined) return false;
          if (matcher === null) return true;
          return matcher(meta);
        };
      }
      if (key === "prototype") return proto;
      if (key === "name") return ctorName;
      if (typeof key === "symbol") return undefined;
      return standIn("generic");
    },
    construct(_target, args) {
      if (constructFactory) return constructFactory(...args);
      if (ctorName.endsWith("Event")) return standIn("event");
      return standIn("generic");
    },
    apply() {
      return standIn("generic");
    },
  });
  return ctor;
}

const OFFERED = `navigator location history localStorage sessionStorage screen
  visualViewport crypto caches indexedDB speechSynthesis customElements alert confirm
  prompt open close focus blur print stop postMessage getComputedStyle matchMedia getSelection
  scrollTo scrollBy scroll createImageBitmap reportError removeEventListener dispatchEvent
  structuredClone atob btoa frames external frameElement event`.split(/\s+/);

const DOM_CONSTRUCTORS = {
  HTMLCanvasElement: [(m) => m.kind === "canvas"],
  OffscreenCanvas: [
    (m) => m.kind === "offscreen-canvas",
    (w = 300, h = 150) => {
      const attrs = new Map([
        ["width", String(w)],
        ["height", String(h)],
      ]);
      return standIn({ kind: "offscreen-canvas", mounted: false, visible: true, attrs });
    },
  ],
  HTMLElement: [(m) => m.kind === "canvas" || m.kind === "html-element"],
  HTMLDivElement: [(m) => m.kind === "html-element" && m.tag === "div"],
  HTMLSpanElement: [(m) => m.kind === "html-element" && m.tag === "span"],
  HTMLButtonElement: [(m) => m.kind === "html-element" && m.tag === "button"],
  HTMLInputElement: [(m) => m.kind === "html-element" && m.tag === "input"],
  HTMLImageElement: [(m) => m.kind === "html-element" && m.tag === "img"],
  Image: [
    (m) => m.kind === "html-element" && m.tag === "img",
    () => makeElement({ tag: "img", ns: "html", mounted: false, visible: true }),
  ],
  Option: [
    (m) => m.kind === "html-element" && m.tag === "option",
    () => makeElement({ tag: "option", ns: "html", mounted: false, visible: true }),
  ],
  Audio: [
    (m) => m.kind === "html-element" && m.tag === "audio",
    () => makeElement({ tag: "audio", ns: "html", mounted: false, visible: true }),
  ],
  HTMLSelectElement: [(m) => m.kind === "html-element" && m.tag === "select"],
  HTMLFormElement: [(m) => m.kind === "html-element" && m.tag === "form"],
  HTMLAnchorElement: [(m) => m.kind === "html-element" && m.tag === "a"],
  HTMLVideoElement: [(m) => m.kind === "html-element" && m.tag === "video"],
  HTMLAudioElement: [(m) => m.kind === "html-element" && m.tag === "audio"],
  HTMLTemplateElement: [(m) => m.kind === "html-element" && m.tag === "template"],
  SVGElement: [(m) => m.kind === "svg-element"],
  SVGSVGElement: [(m) => m.kind === "svg-element" && m.tag === "svg"],
  Element: [(m) => isElementMeta(m)],
  Node: [(m) => isNodeMeta(m)],
  EventTarget: [(m) => isNodeMeta(m) || m.kind === "window"],
  Document: [(m) => m.kind === "document"],
  DocumentFragment: [(m) => m.kind === "fragment"],
  Window: [(m) => m.kind === "window"],
  NodeList: [(m) => m.kind === "nodelist"],
  HTMLCollection: [(m) => m.kind === "htmlcollection"],
  DOMTokenList: [(m) => m.kind === "domtokenlist"],
  CSSStyleDeclaration: [(m) => m.kind === "style"],
  CanvasRenderingContext2D: [(m) => m.kind === "ctx2d"],
  WebGLRenderingContext: [(m) => m.kind === "webgl"],
  WebGL2RenderingContext: [(m) => m.kind === "webgl2"],
  ImageBitmapRenderingContext: [(m) => m.kind === "bitmaprenderer"],
  Event: [(m) => m.kind === "event"],
  CustomEvent: [(m) => m.kind === "event"],
  MouseEvent: [(m) => m.kind === "event"],
  PointerEvent: [(m) => m.kind === "event"],
  KeyboardEvent: [(m) => m.kind === "event"],
  WheelEvent: [(m) => m.kind === "event"],
  TouchEvent: [(m) => m.kind === "event"],
  InputEvent: [(m) => m.kind === "event"],
  FocusEvent: [(m) => m.kind === "event"],
};

const GENERIC_BROWSER_CONSTRUCTORS = `Path2D ResizeObserver IntersectionObserver
  MutationObserver DOMParser DOMMatrix DOMRect DOMPoint AudioContext webkitAudioContext ImageData
  XMLSerializer Range NodeFilter CSS FileReader Blob URL URLSearchParams TextEncoder TextDecoder
  AbortController PerformanceObserver FontFace SpeechSynthesisUtterance Response Request Headers`.split(
  /\s+/
);

let ticks = 0;
const queue = (run) => {
  if (typeof run === "function") later.push(run);
  return later.length;
};
const quiet = () => {};

function offlineFetch(input) {
  const raw =
    typeof input === "string"
      ? input
      : input && typeof input === "object" && typeof input.url === "string"
        ? input.url
        : "";
  const trimmed = String(raw).trim();
  if (/^(?:data|blob):/i.test(trimmed)) {
    return Promise.resolve(standIn("generic"));
  }
  throw new Error("network request via fetch() is not allowed (canvas must be offline)");
}

function blockedNetworkCtor(name) {
  return function blocked() {
    throw new Error(`network request via ${name} is not allowed (canvas must be offline)`);
  };
}

const sandbox = Object.assign(Object.create(null), {
  innerWidth: 1280,
  innerHeight: 720,
  outerWidth: 1280,
  outerHeight: 720,
  devicePixelRatio: 1,
  scrollX: 0,
  scrollY: 0,
  pageXOffset: 0,
  pageYOffset: 0,
  name: "",
  origin: "null",
  closed: false,
  isSecureContext: true,
  status: "",
  document: docProxy,
  performance: Object.assign(Object.create(null), {
    now: () => (ticks += 16),
    mark: quiet,
    measure: quiet,
    timeOrigin: 0,
  }),
  console: Object.assign(Object.create(null), {
    log: quiet,
    warn: quiet,
    error: quiet,
    info: quiet,
    debug: quiet,
    table: quiet,
    assert: quiet,
  }),
  setTimeout: queue,
  setInterval: queue,
  requestAnimationFrame: queue,
  requestIdleCallback: queue,
  queueMicrotask: queue,
  clearTimeout: quiet,
  clearInterval: quiet,
  cancelAnimationFrame: quiet,
  cancelIdleCallback: quiet,
  addEventListener: hearWindow,
  fetch: offlineFetch,
  XMLHttpRequest: blockedNetworkCtor("XMLHttpRequest"),
  WebSocket: blockedNetworkCtor("WebSocket"),
  EventSource: blockedNetworkCtor("EventSource"),
  importScripts: blockedNetworkCtor("importScripts"),
});

for (const name of OFFERED) sandbox[name] = standIn("generic");
for (const [name, spec] of Object.entries(DOM_CONSTRUCTORS)) {
  sandbox[name] = makeConstructorStub(name, spec[0], spec[1] ?? null);
}
for (const name of GENERIC_BROWSER_CONSTRUCTORS) {
  if (!(name in sandbox)) sandbox[name] = makeConstructorStub(name, null);
}
for (const name of elementIds) {
  const existing = elementsById.get(name);
  if (existing !== undefined) {
    sandbox[name] ??= existing;
  }
}
for (const name of ["window", "self", "globalThis", "top", "parent"]) sandbox[name] = sandbox;
Object.defineProperty(sandbox, "onmessage", {
  configurable: false,
  enumerable: true,
  get() {
    return null;
  },
  set(handler) {
    if (typeof handler === "function") {
      throw new Error(MESSAGE_LISTENER_ERROR);
    }
  },
});
elementMeta.set(sandbox, { kind: "window" });

// Disallow string-based code generation (eval / new Function) and wasm inside the sandbox
// context, matching the offline CSP and blocking constructor.constructor escape vectors.
const context = vm.createContext(sandbox, {
  codeGeneration: { strings: false, wasm: false },
});
const vmGlobal = vm.runInContext("Object.freeze(Function.prototype); globalThis;", context, {
  timeout: 500,
});
elementMeta.set(vmGlobal, { kind: "window" });

function formatError(error) {
  if (error && typeof error === "object") {
    const name = typeof error.name === "string" && error.name ? error.name : "Error";
    const message = typeof error.message === "string" ? error.message : String(error);
    const stack = typeof error.stack === "string" ? error.stack : "";
    const where = (stack.match(/canvas-\d+\.m?js:(\d+)/) || [])[1];
    return `${name}: ${message}${where ? ` (line ${where})` : ""}`.slice(0, 300);
  }
  return `Error: ${String(error)}`.slice(0, 300);
}

let failed = false;
function fail(error) {
  if (failed) return;
  failed = true;
  writeStderr(`${formatError(error)}\n`);
  exitProcess(3);
}

process.on("unhandledRejection", (reason) => fail(reason));
process.on("uncaughtException", (error) => fail(error));

const rejectDynamicImport = () => {
  throw new Error("dynamic import() is not allowed (canvas must be offline)");
};

async function drainLater(invoker, event, startCount) {
  let done = startCount;
  while (later.length && done < BUDGET) {
    done += 1;
    const made = invoker(later.shift(), event);
    if (made && typeof made.then === "function") {
      await made;
    }
  }
  return done;
}

function hasMountedCanvasDraw() {
  for (const canvas of drawnCanvases) {
    const meta = elementMeta.get(canvas);
    if (meta && meta.kind === "canvas" && meta.mounted && !isElementHidden(canvas, meta)) {
      return true;
    }
  }
  return false;
}

const manifestHadVisible =
  manifestElements !== null &&
  manifestElements.some(
    (entry) =>
      Boolean(entry.visible) &&
      !entry.inTemplate &&
      ((typeof entry.textLen === "number" && entry.textLen > 0) || Boolean(entry.hasVisual))
  );

const NON_VISIBLE_CONTAINERS = new Set(["template", "defs", "style", "script", "title", "desc"]);

function hasMountedVisibleContent(node) {
  const meta = elementMeta.get(node);
  if (!meta || !meta.children) return false;
  for (const child of meta.children) {
    const childMeta = elementMeta.get(child);
    if (childMeta && childMeta.kind === "text") {
      if (childMeta.mounted && (childMeta.textLen || 0) > 0) return true;
      continue;
    }
    if (!isElementMeta(childMeta)) continue;
    if (!childMeta.mounted || isElementHidden(child, childMeta)) continue;
    if (NON_VISIBLE_CONTAINERS.has(childMeta.tag)) continue;
    if ((childMeta.textLen || 0) > 0) return true;
    if (childMeta.kind === "canvas" && drawnCanvases.has(child)) return true;
    if (childMeta.tag === "img") {
      const src = String(childMeta.attrs.get("src") || "").trim().toLowerCase();
      if (src.startsWith("data:") || src.startsWith("blob:")) return true;
    }
    if (childMeta.ns === "svg" && SVG_PRIMITIVE_TAGS.has(childMeta.tag)) return true;
    if (
      childMeta.hasVisual &&
      childMeta.kind !== "canvas" &&
      childMeta.tag !== "text" &&
      childMeta.tag !== "tspan"
    ) {
      return true;
    }
    if (hasMountedVisibleContent(child)) return true;
  }
  return false;
}

try {
  // Match Chromium execution order: classic inline <script> blocks run first in document order,
  // followed by deferred <script type="module"> blocks in document order.
  const orderedScripts = [
    ...scriptEntries.filter((entry) => !entry.isModule),
    ...scriptEntries.filter((entry) => entry.isModule),
  ];
  for (const entry of orderedScripts) {
    if (entry.isModule) {
      if (typeof vm.SourceTextModule !== "function") {
        writeStderr("ValidatorError: vm.SourceTextModule is unavailable\n");
        exitProcess(2);
      }
      const mod = new vm.SourceTextModule(entry.source, {
        context,
        identifier: entry.filename,
        importModuleDynamically: rejectDynamicImport,
      });
      await mod.link((specifier) => {
        throw new Error(
          `external or unresolved module import "${specifier}" is not allowed (canvas must be offline)`
        );
      });
      await mod.evaluate({ timeout: 1500 });
    } else {
      vm.runInContext(entry.source, context, {
        filename: entry.filename,
        timeout: 1500,
        importModuleDynamically: rejectDynamicImport,
      });
    }
  }

  const event = standIn("event");
  const invoker = vm.runInContext("(run, event) => run.call(window, event)", context, {
    timeout: 1500,
  });
  let ranCount = await drainLater(invoker, event, 0);

  if (typeof sandbox.__lectureCue === "function") {
    for (let step = 0; step <= lastStep; step += 1) {
      const cueResult = invoker(
        () => sandbox.__lectureCue(step, { mode: "step", step }),
        event
      );
      if (cueResult && typeof cueResult.then === "function") {
        await cueResult;
      }
      ranCount = await drainLater(invoker, event, ranCount);
      for (let round = 0; round < 2; round += 1) {
        await new Promise((resolve) => hostSetImmediate(resolve));
      }
      ranCount = await drainLater(invoker, event, ranCount);
      if (manifestHadVisible && !hasMountedVisibleContent(bodyProxy)) {
        fail(
          new Error(
            `canvas script left no visible mounted content at step ${step} during dry-run`
          )
        );
      }
    }
    const allResult = invoker(
      () => sandbox.__lectureCue(lastStep, { mode: "all" }),
      event
    );
    if (allResult && typeof allResult.then === "function") {
      await allResult;
    }
    ranCount = await drainLater(invoker, event, ranCount);
    for (let round = 0; round < 2; round += 1) {
      await new Promise((resolve) => hostSetImmediate(resolve));
    }
    ranCount = await drainLater(invoker, event, ranCount);
    if (manifestHadVisible && !hasMountedVisibleContent(bodyProxy)) {
      fail(
        new Error("canvas script left no visible mounted content in mode='all' during dry-run")
      );
    }
  }

  // Yield several microtask and macrotask turns so Node emits unhandledRejection for any
  // unawaited Promise chains started during boot or queued callbacks before exiting.
  for (let round = 0; round < 5; round += 1) {
    await new Promise((resolve) => hostSetImmediate(resolve));
  }
  await new Promise((resolve) => hostSetTimeout(resolve, 25));
  ranCount = await drainLater(invoker, event, ranCount);
  for (let round = 0; round < 3; round += 1) {
    await new Promise((resolve) => hostSetImmediate(resolve));
  }

  if (requireCanvasDraw && !hasMountedCanvasDraw()) {
    fail(
      new Error("no mounted page <canvas> element was drawn to during dry-run (empty blank canvas)")
    );
  }
  if (manifestHadVisible && !hasMountedVisibleContent(bodyProxy)) {
    fail(
      new Error("canvas script hid or removed all visible mounted content during dry-run")
    );
  }
} catch (error) {
  fail(error);
}
if (!failed) {
  exitProcess(0);
}
