/** Browser command client. STATUS and registered files use the host's read-only channel. */
export class StatusFormatError extends Error {
  constructor(message) {
    super(message);
    this.name = "StatusFormatError";
  }
}

const STATUS_BLOCKS = ["session", "requests", "planItem", "configuration", "items", "actions", "renderboard"];

const PAGE_ITEMS = /<script[^>]*id="interax-page-items"[^>]*>([\s\S]*?)<\/script>/i;
const PAGE_HEAD = /<head[^>]*>([\s\S]*?)<\/head>/i;

function pageItem(value, index) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new StatusFormatError(`Page item ${index} must be an object`);
  }
  if (typeof value.item_id !== "string" || !value.item_id) {
    throw new StatusFormatError(`Page item ${index} requires item_id`);
  }
  if (typeof value.title !== "string") throw new StatusFormatError(`Page item ${value.item_id} requires title`);
  if (!Number.isInteger(value.revision) && typeof value.revision !== "string") {
    throw new StatusFormatError(`Page item ${value.item_id} requires revision`);
  }
  if (typeof value.html !== "string") throw new StatusFormatError(`Page item ${value.item_id} requires html`);
  if (typeof value.hidden !== "boolean") throw new StatusFormatError(`Page item ${value.item_id} requires hidden`);
  if (!Number.isFinite(value.z_index)) throw new StatusFormatError(`Page item ${value.item_id} requires z_index`);
  if (value.bounds !== null && (typeof value.bounds !== "object" || Array.isArray(value.bounds))) {
    throw new StatusFormatError(`Page item ${value.item_id} requires bounds or null`);
  }
  if (typeof value.auto_focus !== "boolean") {
    throw new StatusFormatError(`Page item ${value.item_id} requires auto_focus`);
  }
  return value;
}

/** Parse the complete page and component state carried by ``page.html``. */
export function parsePageHtml(html) {
  const metadata = String(html).match(PAGE_ITEMS);
  if (!metadata) throw new StatusFormatError("Page HTML lacks interax-page-items metadata");
  let state;
  try {
    state = JSON.parse(metadata[1]);
  } catch (error) {
    throw new StatusFormatError(`Invalid Page metadata: ${error.message}`);
  }
  if (!Number.isInteger(state.page_id)) throw new StatusFormatError("Page metadata requires page_id");
  if (!Array.isArray(state.items)) throw new StatusFormatError("Page metadata requires items");
  if (state.canvas !== null && (typeof state.canvas !== "object" || Array.isArray(state.canvas))) {
    throw new StatusFormatError("Page metadata requires canvas or null");
  }
  const head = String(html).match(PAGE_HEAD);
  return {
    page_id: state.page_id,
    canvas: state.canvas,
    items: state.items.map(pageItem),
    signature: head ? head[1] : "",
  };
}

/** Apply a local Item revision preview without changing the source page metadata. */
export function preparePageUpdate(html, preview) {
  const page = parsePageHtml(html);
  page.items = page.items.map((item) => ({ ...item }));
  if (!preview) return page;
  if (typeof preview.item_id !== "string" || typeof preview.revision !== "number") {
    throw new StatusFormatError("Page preview requires item_id and revision");
  }
  let item = page.items.find((entry) => entry.item_id === preview.item_id);
  if (!item) {
    item = {
      item_id: preview.item_id,
      title: preview.title ?? preview.item_id,
      bounds: preview.bounds ?? null,
      hidden: false,
      z_index: preview.z_index ?? 0,
      auto_focus: preview.auto_focus ?? false,
    };
    page.items.push(item);
  }
  if (typeof preview.content !== "string") {
    throw new StatusFormatError(`Item ${preview.item_id} preview requires content`);
  }
  item.html = preview.content;
  item.revision = `preview:${preview.revision}`;
  item.hidden = false;
  return page;
}

/** Render one STATUS Page and apply Item revisions incrementally in its isolated frame. */
export class PageRenderer {
  constructor(frame, { timeoutMs = 5000 } = {}) {
    if (!frame || typeof frame !== "object"
        || typeof frame.contentWindow?.postMessage !== "function") {
      throw new TypeError("PageRenderer requires an iframe element");
    }
    this.frame = frame;
    this.timeoutMs = timeoutMs;
    this.identity = "";
    this.signature = "";
    this.loading = null;
    this.cancelLoad = null;
    this.cancelUpdate = null;
    this.sequence = 0;
    this.assetBase = null;
    this.download = this.download.bind(this);
  }

  clear() {
    this.sequence += 1;
    this.cancelLoad?.();
    this.cancelUpdate?.();
    this.cancelLoad = null;
    this.assetBase = null;
    globalThis.window?.removeEventListener?.("message", this.download);
    this.identity = "";
    this.signature = "";
    this.loading = null;
    this.frame.onload = null;
    this.frame.onerror = null;
    this.frame.removeAttribute("srcdoc");
  }

  download(event) {
    if (event.source !== this.frame.contentWindow
        || event.data?.type !== "interax-download-request"
        || typeof event.data.url !== "string") return;
    const base = this.assetBase
      ? new URL(this.assetBase, globalThis.location?.href ?? "http://localhost/") : null;
    const url = new URL(event.data.url, globalThis.location?.href ?? "http://localhost/");
    const prefix = base ? (base.pathname.endsWith("/") ? base.pathname : `${base.pathname}/`) : "";
    if (!base || url.origin !== base.origin || !url.pathname.startsWith(prefix)) return;
    const anchor = document.createElement("a");
    anchor.href = url.href;
    anchor.download = typeof event.data.filename === "string" && event.data.filename
      ? event.data.filename : url.pathname.split("/").filter(Boolean).at(-1) ?? "download";
    anchor.rel = "noopener";
    anchor.hidden = true;
    document.body.append(anchor);
    anchor.click();
    anchor.remove();
  }

  async render({ identity, html, preview, assetBase }) {
    let source = String(html);
    let resolvedAssetBase = null;
    if (assetBase) {
      const base = new URL(assetBase, globalThis.location?.href ?? "http://localhost/").href;
      const href = base.endsWith("/") ? base : `${base}/`;
      resolvedAssetBase = href;
      const tag = `<base href="${href.replaceAll("&", "&amp;").replaceAll('"', "&quot;")}">`;
      source = source.includes("<head>")
        ? source.replace("<head>", `<head>${tag}`)
        : tag + source;
    }
    const page = preparePageUpdate(source, preview);
    const sequence = ++this.sequence;
    this.cancelUpdate?.();
    this.assetBase = resolvedAssetBase;
    globalThis.window?.addEventListener?.("message", this.download);
    if (!this.loading || identity !== this.identity || page.signature !== this.signature) {
      // Same-shell updates share the load. Only a new document replaces its handlers.
      this.cancelLoad?.();
      this.identity = identity;
      this.signature = page.signature;
      this.loading = new Promise((resolve, reject) => {
        this.cancelLoad = resolve;
        this.frame.onload = resolve;
        this.frame.onerror = () => reject(new Error("Page frame failed to load"));
        this.frame.srcdoc = source;
      });
    }
    try {
      await this.loading;
    } catch (error) {
      if (sequence !== this.sequence) return;
      this.clear();
      throw error;
    }
    if (sequence !== this.sequence) return;
    this.cancelLoad = null;
    this.frame.onload = null;
    this.frame.onerror = null;
    const token = crypto.randomUUID();
    await new Promise((resolve, reject) => {
      const finish = (error) => {
        clearTimeout(timeout);
        window.removeEventListener("message", receive);
        this.cancelUpdate = null;
        if (error) reject(error);
        else resolve();
      };
      const receive = (event) => {
        if (event.source === this.frame.contentWindow
            && event.data?.type === "interax-page-updated"
            && event.data.token === token) finish();
      };
      const timeout = setTimeout(() => {
        finish(new Error("Page component update timed out"));
      }, this.timeoutMs);
      this.cancelUpdate = () => finish();
      window.addEventListener("message", receive);
      try {
        this.frame.contentWindow.postMessage({
          ...page, type: "interax-page-update", token, assetBase: resolvedAssetBase,
        }, "*");
      } catch (error) {
        finish(error);
      }
    });
  }
}

/** Scale a fixed Page canvas into its host while preserving aspect ratio. */
export function scaleCanvas(frame, canvas) {
  const host = frame.parentElement;
  if (!host) throw new TypeError("Canvas frame requires a parent element");
  if (!canvas) {
    Object.assign(frame.style, { width: "100%", height: "100%", transform: "translate(-50%, -50%)" });
    return;
  }
  const scale = Math.min(host.clientWidth / canvas.width, host.clientHeight / canvas.height);
  Object.assign(frame.style, { width: `${canvas.width}px`, height: `${canvas.height}px`,
    transform: `translate(-50%, -50%) scale(${scale})` });
}

/** Select one Item-local revision as an explicit, page-renderable preview. */
export function revisionPreview(item, revision) {
  const selected = item.revisions.find((entry) => entry.revision === revision);
  if (!selected) throw new RangeError(`Item ${item.id} has no revision ${revision}`);
  if (typeof selected.item_id !== "string" || typeof selected.pageid !== "number") {
    throw new StatusFormatError(`Revision ${revision} of ${item.id} lacks Page Item identity`);
  }
  return Object.freeze({
    id: item.id,
    item_id: selected.item_id,
    pageid: selected.pageid,
    revision: selected.revision,
    title: item.title,
    abstract: selected.abstract,
    content: selected.content,
    hidden: item.hidden,
    deleted: item.deleted,
    bounds: item.bounds ?? null,
    z_index: item.z_index ?? 0,
    auto_focus: item.auto_focus ?? false,
  });
}

/** Parse the complete STATUS.md data plane without reading any workspace file. */
export function parseStatus(text) {
  const sections = new Map();
  const pattern = /^<!-- interax:([A-Za-z]+):begin -->\n## ([^\n]+)\n```json\n([\s\S]*?)\n```\n<!-- interax:\1:end -->$/gm;
  for (const match of text.matchAll(pattern)) {
    if (sections.has(match[1])) throw new StatusFormatError(`Duplicate STATUS block: ${match[1]}`);
    try {
      sections.set(match[1], JSON.parse(match[3]));
    } catch (error) {
      throw new StatusFormatError(`Invalid JSON in STATUS block ${match[1]}: ${error.message}`);
    }
  }
  const missing = STATUS_BLOCKS.filter((name) => !sections.has(name));
  if (missing.length) throw new StatusFormatError(`Missing STATUS blocks: ${missing.join(", ")}`);
  const session = sections.get("session");
  if (session.schema_version !== 3) {
    throw new StatusFormatError(`Unsupported STATUS schema: ${session.schema_version}`);
  }
  return {
    session,
    status_seq: session.status_seq,
    requests: sections.get("requests"),
    plan_items: sections.get("planItem"),
    configuration: sections.get("configuration"),
    items: sections.get("items"),
    actions: sections.get("actions"),
    renderboard: sections.get("renderboard"),
  };
}

export class InteraxError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "InteraxError";
    this.status = status;
  }
}

export class InteraxClient {
  constructor({ baseUrl = "", fetch: fetcher = globalThis.fetch, headers = {} } = {}) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.fetch = (url, options) => fetcher(url, options);
    this.headers = headers;
  }

  async command(path, body, { signal, method = "POST" } = {}) {
    const response = await this.fetch(`${this.baseUrl}${path}`, {
      method, signal, headers: { ...this.headers, "Content-Type": "application/json" },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
    });
    if (!response.ok) {
      throw new InteraxError(`Interax command failed (${response.status})`, response.status);
    }
    return response;
  }

  async createSession({ skill, agentType, application } = {}, options = {}) {
    const response = await this.command(
      "/v1/sessions", { skill, agentType, application }, options,
    );
    return this.session((await response.json()).sessionId);
  }

  async applications(options = {}) {
    const response = await this.command("/v1/applications", undefined, {
      ...options, method: "GET",
    });
    return (await response.json()).applications;
  }

  session(sessionId) {
    return new SessionControl(this, sessionId);
  }

  async listSessions(options = {}) {
    const response = await this.command("/v1/sessions", undefined, { ...options, method: "GET" });
    return (await response.json()).sessions.map((entry) => {
      const session = this.session(entry.sessionId);
      return { ...entry, statusUrl: session.statusUrl, filesUrl: `${this.baseUrl}${session.path}/files/` };
    });
  }

  async openSession(sessionId, options = {}) {
    const session = this.session(sessionId);
    await this.command(`${session.path}/open`, undefined, options);
    return session;
  }

  async quickSession(goal, { signal, onEvent = () => {}, application } = {}) {
    const response = await this.command(
      "/v1/quick-session", { goal, ...(application ? { application } : {}) }, { signal },
    );
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let output;
    const consume = async (line) => {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.type === "error") throw new InteraxError(event.message, 502);
      if (event.type === "completed") output = event.output;
      await onEvent(event);
    };
    try {
      while (true) {
        const { done, value } = await reader.read();
        buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
        let newline;
        while ((newline = buffer.indexOf("\n")) >= 0) {
          const line = buffer.slice(0, newline);
          buffer = buffer.slice(newline + 1);
          await consume(line);
        }
        if (done) break;
      }
      await consume(buffer);
      if (output === undefined) throw new InteraxError("Quick stream ended before completion", 502);
      return output;
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }
}

export class SessionControl {
  constructor(client, sessionId) {
    if (typeof sessionId !== "string" || !/^[A-Za-z0-9_-]+$/.test(sessionId)) {
      throw new TypeError("Session id requires a path-safe identifier");
    }
    this.client = client;
    this.sessionId = sessionId;
    this.path = `/v1/sessions/${encodeURIComponent(sessionId)}`;
    this.statusUrl = `${client.baseUrl}${this.path}/STATUS.md`;
    this.filesUrl = `${client.baseUrl}${this.path}/files/`;
    this.renderboard = {
      rollbackItem: async (pageId, itemId, revision, options = {}) => {
        const response = await client.command(`${this.path}/renderboard/restore`, {
          pageId, itemId, revision,
        }, options);
        return response.json();
      },
    };
  }

  async restoreItem(itemId, revision, options = {}) {
    const response = await this.client.command(`${this.path}/renderboard/restore`, {
      itemId, revision,
    }, options);
    return response.json();
  }

  fileUrl(relativePath) {
    const parts = relativePath.split("/");
    if (!relativePath || parts.some((part) => !part || part === "." || part === "..") || /[\\:]/.test(relativePath)) {
      throw new TypeError("File path requires normalized workspace-relative segments");
    }
    return `${this.client.baseUrl}${this.path}/files/${parts.map(encodeURIComponent).join("/")}`;
  }

  async delegate(goal, options = {}) {
    return (await this.client.command(`${this.path}/delegations`, { goal }, options)).json();
  }

  async close(options = {}) {
    await this.client.command(this.path, undefined, { ...options, method: "DELETE" });
  }
}
