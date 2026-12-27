/** Versioned renderable HTML collections, independent of the voice transport and DOM. */
export interface HtmlPage {
  id: string;
  title: string;
  html: string;
  /** Digest of `html`: the server sends a page's HTML once and names it by this afterwards. */
  htmlKey?: string;
  baseUri?: string;
  viewport?: { width: number; height: number };
  actions?: unknown[];
}

export function fitViewport(
  viewport: HtmlPage["viewport"],
  hostWidth: number,
  hostHeight: number,
): { width: number; height: number } {
  return viewport ?? {
    width: Math.max(hostWidth, 1280),
    height: Math.max(hostHeight, 720),
  };
}

export interface HtmlPageLocation {
  agent: string;
  htmlId: string;
  pageId: string;
  title: string;
}

export interface HtmlCollection {
  htmlId: string;
  htmlVersion: number;
  pages: HtmlPage[];
}

export interface HtmlUpdate {
  agent: string;
  taskId: string;
  artifactId: string;
  data: HtmlCollection;
}

export interface HtmlDisplay extends HtmlUpdate {
  selected: string | null;
}

/**
 * Page HTML by the key the server names it with. The server sends each page's HTML once per
 * connection; later updates of the collection carry the key alone.
 */
export class PageCache {
  private readonly pages = new Map<string, string>();
  private readonly capacity: number;

  constructor(capacity = 400) {
    this.capacity = capacity;
  }

  /** Reject incomplete snapshots before they can replace the last complete display. */
  restore(update: HtmlUpdate): HtmlUpdate {
    const pages: HtmlPage[] = [];
    for (const page of update.data.pages) {
      const key = page.htmlKey;
      if (typeof page.html === "string") {
        if (key) this.keep(key, page.html);
        pages.push(page);
      } else if (key && this.pages.has(key)) {
        pages.push({ ...page, html: this.pages.get(key)! });
      }
    }
    if (pages.length !== update.data.pages.length) {
      throw new Error("Missing HTML for a page in this update");
    }
    return { ...update, data: { ...update.data, pages } };
  }

  private keep(key: string, html: string): void {
    this.pages.delete(key);
    this.pages.set(key, html);
    for (const oldest of this.pages.keys()) {
      if (this.pages.size <= this.capacity) break;
      this.pages.delete(oldest);
    }
  }
}

/** Compare JSON objects independently of object key order, preserving array order. */
export function canonical(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  if (value !== null && typeof value === "object") {
    const object = value as Record<string, unknown>;
    return `{${Object.keys(object).sort().map((k) => `${JSON.stringify(k)}:${canonical(object[k])}`).join(",")}}`;
  }
  return JSON.stringify(value) ?? "null";
}

export function displayKey(agent: string, htmlId: string): string {
  return JSON.stringify([agent, htmlId]);
}

/** Keep version tombstones for empty collections and selection across snapshot replacements. */
export class HtmlDisplays {
  readonly entries = new Map<string, HtmlDisplay>();
  active: string | null = null;

  update(update: HtmlUpdate): boolean {
    const { data } = update;
    const key = displayKey(update.agent, data.htmlId);
    const previous = this.entries.get(key);
    if (previous && data.htmlVersion < previous.data.htmlVersion) return false;
    if (previous && data.htmlVersion === previous.data.htmlVersion) {
      if (canonical(data) !== canonical(previous.data)) throw new Error("Conflicting HTML at the same version");
      return false;
    }
    const selected = data.pages.find((page) => page.id === previous?.selected)?.id
      ?? data.pages[0]?.id ?? null;
    this.entries.set(key, { ...structuredClone(update), selected });
    if (!this.current?.data.pages.length) {
      const available = this.collections[0];
      if (available) this.active = displayKey(available.agent, available.data.htmlId);
    }
    return true;
  }

  get current(): HtmlDisplay | undefined {
    return this.active === null ? undefined : this.entries.get(this.active);
  }

  get collections(): HtmlDisplay[] {
    return Array.from(this.entries.values()).filter((entry) => entry.data.pages.length > 0);
  }

  get hasPages(): boolean {
    return this.currentPage() !== null;
  }

  currentPage(): HtmlPageLocation | null {
    const entry = this.current;
    return entry?.selected == null ? null : this.findPage(entry.agent, entry.data.htmlId, entry.selected);
  }

  findPage(agent: string, htmlId: string, pageId: string): HtmlPageLocation | null {
    const page = this.entries.get(displayKey(agent, htmlId))?.data.pages.find((p) => p.id === pageId);
    return page ? { agent, htmlId, pageId, title: page.title } : null;
  }

  selectCollection(agent: string, htmlId: string): boolean {
    const key = displayKey(agent, htmlId);
    if (!this.entries.get(key)?.data.pages.length) return false;
    this.active = key;
    return true;
  }

  selectPage(id: string): boolean {
    const entry = this.current;
    if (!entry?.data.pages.some((p) => p.id === id)) return false;
    entry.selected = id;
    return true;
  }

  /** Select an available page across collections. */
  follow(agent: string, htmlId: string, pageId: string): boolean {
    const key = displayKey(agent, htmlId);
    const entry = this.entries.get(key);
    if (!entry?.data.pages.some((page) => page.id === pageId)) return false;
    this.active = key;
    entry.selected = pageId;
    return true;
  }

  clear(): void {
    this.entries.clear();
    this.active = null;
  }
}

function httpUrl(value: string, base?: string): string | undefined {
  try {
    const url = new URL(value, base);
    if (url.protocol === "http:" || url.protocol === "https:") return url.href;
  } catch (error) {
    if (!(error instanceof TypeError)) throw error;
  }
  return undefined;
}

/** Resolve an authored base before falling back to the artifact's resource base. */
export function resourceBase(authored: string | null, fallback?: string): string {
  const safeFallback = fallback === undefined ? undefined : httpUrl(fallback);
  return (authored === null ? undefined : httpUrl(authored, safeFallback)) ?? safeFallback ?? "about:blank";
}

/** Preserve an iframe instance when only its title, order or another page changes. */
export function pageRenderKey(agent: string, htmlId: string, page: HtmlPage): string {
  return canonical([agent, htmlId, page.id, page.html, page.baseUri ?? null, page.viewport ?? null]);
}

