import {
  displayKey, fitViewport, HtmlDisplays, PageCache, pageRenderKey, resourceBase,
  type HtmlPage, type HtmlPageLocation, type HtmlUpdate,
} from "./renderable-html";
import type { mountVoiceShell } from "./shell/shell-view";

// Outlives a cleared display: the server names HTML it sent earlier on this connection.
const pageCache = new PageCache();

type Shell = ReturnType<typeof mountVoiceShell>;
export interface HtmlDisplayHost {
  elements: Pick<Shell["elements"],
    "board" | "canvas" | "pageTitle" | "collections" | "pages" | "pagePosition" |
    "previousPage" | "nextPage" | "boardNotice" | "collectionToggle">;
  dispatch: Shell["dispatch"];
  getState: Shell["getState"];
  setCollectionCount: Shell["setCollectionCount"];
}

export interface HtmlPageChange {
  /** Collection and page are user actions. Receive includes every accepted snapshot. */
  reason: "collection" | "page" | "follow" | "receive" | "clear";
  page: HtmlPageLocation | null;
  hasPages: boolean;
}

type PageMarker = (page: HtmlPageLocation) => string | null | undefined;

export interface HtmlDisplayOptions {
  enabled?: boolean;
  onPageChange?: (change: HtmlPageChange) => void;
  onFrameMessage?: (data: unknown, page: HtmlPageLocation) => void;
  /** Reapply any app state after the current frame loads. */
  onFrameLoad?: (page: HtmlPageLocation) => void;
}

/** Mount a sandboxed page viewer in a shell, or in the legacy standalone panel. */
export function mountHtmlDisplay(
  target: HtmlDisplayHost | HTMLElement,
  config: HtmlDisplayOptions | boolean = {},
) {
  const shell = "elements" in target ? target : null;
  const root = "elements" in target ? target.elements.board : target;
  const options = typeof config === "boolean" ? {} : config;
  const enabled = shell?.getState().boardEnabled !== false &&
    (typeof config === "boolean" ? config : options.enabled !== false);
  const document = root.ownerDocument;
  const window = document.defaultView;
  if (!window) throw new Error("HTML display requires a browsing context");
  const events = new window.AbortController();
  const parser = new window.DOMParser();
  const state = new HtmlDisplays();

  function find<T extends HTMLElement>(selector: string): T {
    const element = root.querySelector<T>(selector);
    if (!element) throw new Error(`Missing HTML display element: ${selector}`);
    return element;
  }

  const collections = shell?.elements.collections ?? find<HTMLElement>("[data-collections]");
  const tabs = shell?.elements.pages ?? find<HTMLElement>("[data-pages]");
  const host = shell?.elements.canvas ?? find<HTMLElement>("[data-canvas]");
  const title = shell?.elements.pageTitle ?? find<HTMLElement>("[data-title]");
  const position = shell?.elements.pagePosition ?? find<HTMLElement>("[data-position]");
  const empty = find<HTMLElement>("[data-empty]");
  const notice = shell?.elements.boardNotice ?? find<HTMLElement>("[data-notice]");
  const previous = shell?.elements.previousPage ?? find<HTMLButtonElement>("[data-previous]");
  const next = shell?.elements.nextPage ?? find<HTMLButtonElement>("[data-next]");
  let frame: HTMLIFrameElement | null = null;
  let renderKey = "";
  let markerFor: PageMarker = () => undefined;

  function navigation(
    container: HTMLElement,
    items: { key: string; title: string; marker?: string | null }[],
    selected: string | null,
    select: (key: string) => void,
  ): void {
    const focused = container.querySelector<HTMLButtonElement>("button:focus")?.dataset.key;
    const { scrollLeft, scrollTop } = container;
    const buttons = items.map((item, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.key = item.key;
      button.title = `${index + 1}. ${item.title}`;
      button.setAttribute("aria-pressed", String(item.key === selected));
      const number = document.createElement("span");
      number.className = "html-nav-number";
      number.textContent = String(index + 1).padStart(2, "0");
      const label = document.createElement("span");
      label.className = "html-nav-label";
      label.textContent = item.title;
      button.append(number, document.createTextNode(" "), label);
      if (item.marker) {
        const marker = document.createElement("span");
        marker.className = "html-nav-marker";
        marker.textContent = item.marker;
        button.append(document.createTextNode(" "), marker);
      }
      button.onclick = () => select(item.key);
      return button;
    });
    if (!shell) container.hidden = items.length < 2;
    container.replaceChildren(...buttons);
    container.scrollLeft = scrollLeft;
    container.scrollTop = scrollTop;
    if (!container.hidden) {
      buttons.find((button) => button.dataset.key === focused)?.focus({ preventScroll: true });
    }
  }

  function revealSelectedPage(): void {
    const selected = tabs.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!selected || tabs.hidden || shell) return;
    const bounds = tabs.getBoundingClientRect();
    const button = selected.getBoundingClientRect();
    if (button.left < bounds.left) tabs.scrollLeft += button.left - bounds.left;
    else if (button.right > bounds.right) tabs.scrollLeft += button.right - bounds.right;
  }

  function scale(): void {
    const hostWidth = host.clientWidth;
    const hostHeight = host.clientHeight;
    if (!frame || !hostWidth || !hostHeight) return;
    const current = state.current;
    const page = current?.data.pages.find((p) => p.id === current.selected);
    const { width, height } = fitViewport(page?.viewport, hostWidth, hostHeight);
    const ratio = Math.min(hostWidth / width, hostHeight / height);
    frame.style.width = `${width}px`;
    frame.style.height = `${height}px`;
    frame.style.transform = `translate(-50%, -50%) scale(${ratio})`;
  }

  function showNotice(text: string): void {
    if (!enabled) return;
    notice.textContent = text;
    notice.hidden = !text || Boolean(shell && !state.hasPages);
    if (!shell && text) root.hidden = false;
    if (shell && text && !state.hasPages) {
      shell.dispatch({
        type: "toast",
        toast: { id: "html-board", tone: "error", text, dismissible: true },
      });
    } else if (shell?.getState().toast?.id === "html-board") {
      shell.dispatch({ type: "toast", toast: null });
    }
  }

  function renderPages(): void {
    const current = state.current;
    const pages = current ? current.data.pages.map((page) => ({
      key: page.id,
      title: page.title || "未命名页面",
      marker: markerFor({
        agent: current.agent, htmlId: current.data.htmlId, pageId: page.id, title: page.title,
      }),
    })) : [];
    navigation(tabs, pages, current?.selected ?? null, (pageId) => {
      if (!state.selectPage(pageId)) return;
      render("page");
      shell?.dispatch({ type: "panel", panel: "pagePicker", open: false });
      if (shell) position.focus();
    });
  }

  function renderFrame(currentPage: HtmlPageLocation | null, page: HtmlPage | undefined): void {
    if (!page || !currentPage) {
      frame?.remove();
      frame = null;
      renderKey = "";
      return;
    }

    const key = pageRenderKey(currentPage.agent, currentPage.htmlId, page);
    if (!frame || renderKey !== key) {
      frame?.remove();
      frame = null;
      renderKey = "";
      try {
        // DOMParser creates an inert document; only the sandbox executes its scripts.
        const doc = parser.parseFromString(page.html, "text/html");
        const authored = doc.querySelector("base[href]")?.getAttribute("href") ?? null;
        const base = doc.createElement("base");
        base.href = resourceBase(authored, page.baseUri);
        const fragments = doc.createElement("script");
        fragments.textContent = `document.addEventListener("click", event => {
          const link = event.target instanceof Element
            ? event.target.closest('a[href^="#"], area[href^="#"]')
            : null;
          if (!link) return;
          event.preventDefault();
          const raw = link.getAttribute("href").slice(1);
          let fragment = raw;
          try { fragment = decodeURIComponent(raw); } catch { /* Match a literal percent sign. */ }
          if (!fragment) {
            window.scrollTo(0, 0);
            return;
          }
          const target = document.getElementById(fragment)
            || document.getElementsByName(fragment)[0];
          target?.scrollIntoView();
        }, true);`;
        doc.head.prepend(fragments, base);

        const replacement = document.createElement("iframe");
        replacement.setAttribute("sandbox", "allow-scripts");
        replacement.referrerPolicy = "no-referrer";
        replacement.title = page.title;
        replacement.addEventListener("load", () => {
          if (replacement !== frame) return;
          const loadedPage = state.currentPage();
          if (loadedPage) options.onFrameLoad?.(loadedPage);
        });
        replacement.srcdoc = `<!doctype html>\n${doc.documentElement.outerHTML}`;
        host.prepend(replacement);
        frame = replacement;
        renderKey = key;
      } catch (error) {
        showNotice(error instanceof Error ? error.message : String(error));
        return;
      }
    }
    frame.title = page.title;
    scale();
  }

  function render(reason: HtmlPageChange["reason"]): void {
    const current = state.current;
    const activePage = state.currentPage();
    const hasPages = activePage !== null;
    const available = state.collections;
    const currentTitle = current?.data.pages[0]?.title || "未命名内容";
    const index = current?.data.pages.findIndex((page) => page.id === current.selected) ?? -1;
    const total = current?.data.pages.length ?? 0;
    if (shell) {
      shell.dispatch({ type: "pages", hasPages });
      shell.setCollectionCount(available.length);
    } else {
      root.hidden = reason === "clear" || !current;
    }
    navigation(collections, available.map((entry) => ({
      key: displayKey(entry.agent, entry.data.htmlId),
      title: entry.data.pages[0]?.title || "未命名内容",
    })), state.active, (key) => {
      const entry = state.entries.get(key);
      if (!entry || !state.selectCollection(entry.agent, entry.data.htmlId)) return;
      render("collection");
      revealSelectedPage();
      if (shell) {
        shell.dispatch({ type: "panel", panel: "collectionMenu", open: false });
        shell.elements.collectionToggle.focus();
      }
    });
    previous.disabled = index <= 0;
    next.disabled = index < 0 || index >= total - 1;
    title.textContent = shell && hasPages ? currentTitle : activePage?.title || "页面预览";
    title.title = title.textContent;
    position.textContent = hasPages ? `${index + 1} / ${total}` : "";
    position.setAttribute("aria-label", hasPages
      ? `第 ${index + 1} 页，共 ${total} 页${shell ? "，打开页面目录" : ""}`
      : "页面目录");
    if (shell) shell.elements.pagePosition.disabled = !hasPages;
    empty.hidden = hasPages;
    renderPages();
    renderFrame(activePage, current?.data.pages[index]);
    options.onPageChange?.({ reason, page: activePage, hasPages });
  }

  function step(offset: number): void {
    const current = state.current;
    const index = current?.data.pages.findIndex((page) => page.id === current.selected) ?? -1;
    const page = current?.data.pages[index + offset];
    if (!page || !state.selectPage(page.id)) return;
    render("page");
    revealSelectedPage();
  }

  const { signal } = events;
  previous.addEventListener("click", () => step(-1), { signal });
  next.addEventListener("click", () => step(1), { signal });
  if (options.onFrameMessage) {
    window.addEventListener("message", (event) => {
      const sender = frame?.contentWindow;
      if (!sender || event.source !== sender) return;
      const page = state.currentPage();
      if (page) options.onFrameMessage?.(event.data, page);
    }, { signal });
  }
  const resize = new window.ResizeObserver(scale);
  resize.observe(host);

  return {
    receive(message: Record<string, unknown>): void {
      if (!enabled) return;
      if (message.type === "renderable_html_error") {
        showNotice(String(message.message));
        return;
      }
      let changed: boolean;
      try {
        changed = state.update(pageCache.restore(message as unknown as HtmlUpdate));
      } catch (error) {
        showNotice(error instanceof Error ? error.message : String(error));
        return;
      }
      showNotice("");
      if (changed) render("receive");
    },
    clear(): void {
      state.clear();
      showNotice("");
      render("clear");
    },
    currentPage: (): HtmlPageLocation | null => state.currentPage(),
    follow(agent: string, htmlId: string, pageId: string): boolean {
      if (!enabled || !state.follow(agent, htmlId, pageId)) return false;
      render("follow");
      revealSelectedPage();
      return true;
    },
    showNotice,
    postToFrame(message: unknown): boolean {
      const receiver = frame?.contentWindow;
      if (!receiver) return false;
      // A frame without allow-same-origin has an opaque origin.
      receiver.postMessage(message, "*");
      return true;
    },
    setPageMarkers(marker?: PageMarker): void {
      markerFor = marker ?? (() => undefined);
      renderPages();
    },
    dispose(): void {
      resize.disconnect();
      events.abort();
      frame?.remove();
      frame = null;
      collections.replaceChildren();
      tabs.replaceChildren();
    },
  };
}
