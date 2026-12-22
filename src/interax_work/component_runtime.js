(() => {
  const metadata = document.getElementById("interax-page-items");
  const state = JSON.parse(metadata.textContent);
  const container = document.querySelector("#renderboard-page") ?? document.querySelector("main");
  const values = new Map();
  const frames = () => [...container.querySelectorAll("iframe[data-item-id]")];
  const focusItem = (frame) => {
    if (frame.dataset.autoFocus === "true" && !frame.hidden
        && frame.style.display !== "none") frame.focus();
  };
  const replay = (frame, loaded) => {
    frame.onload = () => {
      values.forEach((value) => frame.contentWindow.postMessage(value, "*"));
      loaded?.();
      focusItem(frame);
    };
  };
  frames().forEach((frame) => replay(frame));
  window.addEventListener("message", (event) => {
    const update = event.data;
    const sourceFrame = frames().find((frame) => frame.contentWindow === event.source);
    if (sourceFrame) {
      if (update?.type === "interax-download" && typeof update.url === "string") {
        try {
          const url = new URL(update.url, document.baseURI);
          parent.postMessage({
            type: "interax-download-request", pageId: state.page_id, url: url.href,
            filename: typeof update.filename === "string" ? update.filename : undefined,
          }, "*");
        } catch {}
        return;
      }
      if (update?.type === "interax-component-event" && typeof update.topic === "string") {
        values.set(update.topic, update);
        frames().forEach((frame) => {
          if (frame !== sourceFrame) frame.contentWindow.postMessage(update, "*");
        });
        // The host hears it too, e.g. the choice a learner picked on a quiz page.
        parent.postMessage({ ...update, pageId: state.page_id }, "*");
      }
      return;
    }
    if (event.source === parent && update?.type === "interax-component-event"
        && typeof update.topic === "string") {
      // The host addresses every component, e.g. to cue the step a lecture has reached.
      values.set(update.topic, update);
      frames().forEach((frame) => frame.contentWindow.postMessage(update, "*"));
      return;
    }
    if (event.source !== parent || update?.type !== "interax-page-update"
        || update.page_id !== state.page_id || !Array.isArray(update.items)) return;
    const existing = new Map(frames().map((frame) => [frame.dataset.itemId, frame]));
    const loads = [];
    const retained = new Set(update.items.map((item) => item.item_id));
    existing.forEach((frame, identity) => { if (!retained.has(identity)) frame.remove(); });
    update.items.forEach((item) => {
      let frame = existing.get(item.item_id);
      const changed = !frame || frame.dataset.itemRevision !== String(item.revision);
      if (!frame) {
        frame = document.createElement("iframe");
        frame.setAttribute("sandbox", "allow-scripts allow-downloads");
        frame.setAttribute("allow", "autoplay; fullscreen");
        frame.dataset.itemId = item.item_id;
        container.append(frame);
      }
      frame.dataset.autoFocus = String(Boolean(item.auto_focus));
      if (item.auto_focus) frame.tabIndex = 0;
      else frame.removeAttribute("tabindex");
      const bounds = item.bounds;
      frame.style.display = item.hidden ? "none" : "block";
      frame.style.zIndex = item.z_index ?? 0;
      if (bounds) Object.assign(frame.style, { position: "absolute", left: `${bounds.x}px`, top: `${bounds.y}px`,
        width: `${bounds.width}px`, height: `${bounds.height}px` });
      else Object.assign(frame.style, { position: "relative", width: "100%", height: "100%" });
      if (changed) {
        frame.title = item.title;
        frame.dataset.itemRevision = item.revision;
        loads.push(new Promise((resolve) => replay(frame, resolve)));
        const base = update.assetBase
          ? `<base href="${String(update.assetBase).replaceAll("&", "&amp;").replaceAll('"', "&quot;")}">`
          : "";
        frame.srcdoc = base + item.html;
      } else if (item.auto_focus) {
        focusItem(frame);
      }
    });
    metadata.textContent = JSON.stringify({ page_id: state.page_id, canvas: update.canvas, items: update.items });
    Promise.all(loads).then(() => {
      parent.postMessage({ type: "interax-page-updated", token: update.token }, "*");
    });
  });
})();
