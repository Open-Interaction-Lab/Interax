# Interax Work Browser SDK

English | [中文](README.zh-CN.md)

The browser SDK is an ES module client for the Interax Work HTTP API. It supports standalone Work user interfaces and web applications. The TypeScript declarations are in `interax.d.ts`.

## Minimal Example

Start Work and the Demo in separate terminals with `./scripts/start-work.sh` and `./scripts/start-demo.sh`. The Demo forwards `/interax/` to Work on port 8765. Run this module on a page with the same proxy and an `<iframe id="canvas"></iframe>` inside a sized container.

```js
import { InteraxClient, PageRenderer, parseStatus, scaleCanvas } from "/interax/sdk/interax.js";

const client = new InteraxClient({ baseUrl: "/interax" });
const session = await client.createSession({ application: "live-slides" });
await session.delegate("Create two slides about the solar system.");

const frame = document.getElementById("canvas");
const renderer = new PageRenderer(frame);
for (let attempt = 0; attempt < 120; attempt++) {
  const response = await fetch(session.statusUrl, { cache: "no-store" });
  if (!response.ok) throw new Error("STATUS: " + response.status);
  const status = parseStatus(await response.text());
  const page = status.renderboard.pages.find((entry) => entry.status === "active" && entry.html);
  if (page) {
    scaleCanvas(frame, page.canvas);
    await renderer.render({
      identity: `${session.sessionId}:${page.pageid}`,
      html: page.html,
      assetBase: session.filesUrl,
    });
    break;
  }
  await new Promise((resolve) => setTimeout(resolve, 500));
}
```

`delegate()` returns when the server accepts the request. The example polls STATUS for the first page for about a minute. For continuous updates, deduplicate by `status.status_seq` and reuse the renderer.

For a separate development server at `http://127.0.0.1:5173`, start Work with the exact frontend origin using the command below. Import the SDK from `http://127.0.0.1:8765/sdk/interax.js` and set `baseUrl` to `http://127.0.0.1:8765`. Use the proxy for authenticated deployments to keep tokens on the server.

```bash
.venv/bin/python -m interax_work.harness --origin http://127.0.0.1:5173
```

## API Surface

- `InteraxClient.createSession()` creates a persistent session; `applications()` lists the deployments enabled by the backend.
- `listSessions()` discovers persisted session history; `openSession(id)` reloads the original Agent and workspace. `session(id)` creates a control handle for an existing session.
- `SessionControl.delegate()` submits a request. `close()` releases runtime resources while preserving history.
- `SessionControl.statusUrl` reads the public STATUS contract; `filesUrl` resolves registered assets.
- `parseStatus()` validates the STATUS blocks and returns requests, plans, configuration, items, actions, and Renderboard pages.
- `PageRenderer`, `parsePageHtml()`, `preparePageUpdate()`, and `scaleCanvas()` render pages and incremental updates.
- `revisionPreview()` previews a historical Item revision; `restoreItem()` asks the backend to restore it.
- `quickSession()` performs a one-turn request and streams events through `onEvent`.

## Sessions

`createSession({ skill?, application?, agentType? })` creates a persistent root Agent. The default agent type is `streaming`, and an omitted application selects the deployment's `default` application. `applications()` lists the applications enabled by the backend.

`listSessions()` reads the persisted session directory. `openSession(id)` restores the original Agent and workspace, while `session(id)` creates a control handle for an existing session. `delegate(goal)` returns a `delegationId` for the request recorded in STATUS. `restoreItem(itemId, revision)` restores an Item-local revision. `renderboard.rollbackItem(pageId, itemId, revision)` remains available for older callers that supply a Page ID. `fileUrl(path)` creates a read-only diagnostic URL for a registered file. `close()` releases runtime resources while retaining the workspace and history.

## STATUS

`parseStatus(text)` validates the seven STATUS blocks, duplicate blocks, and `schema_version=3`. Fetch the Markdown from `session.statusUrl`. The parsed result exposes the sequence number, request history and answers, plans and dependencies, configuration, Items and their local revisions, ordered actions, and Renderboard pages.

## Page rendering

Page HTML includes `interax-page-items` metadata. `parsePageHtml(html)` validates Page and Item identity, revisions, visibility, stacking order, and optional bounds. `preparePageUpdate(html, preview?)` applies an Item preview while preserving the other Items' state. `PageRenderer(frame, { timeoutMs? })` requires an iframe and defaults to a 5000 ms update timeout. Its `render()` reloads `srcdoc` when the Page identity or shell changes, then sends an `interax-page-update` and waits for the matching `interax-page-updated` token. Unchanged components keep their iframe and interactive state.

Pass `session.filesUrl` as `assetBase` to resolve relative assets. The SDK inserts a `<base>` element into the Page and nested Item iframes. Download links are handled by the host and restricted to same-origin files below the current asset base. `clear()` releases the document, its asset base, and pending event listeners.

Await the latest `render()` before showing terminal status. Replacing the document or calling `clear()` resolves superseded calls without waiting for a load or update acknowledgement. Updates to the same Page shell share a pending load. Only the latest update waits for its matching token. A load failure or update timeout rejects the active call, which you can retry.

`scaleCanvas(frame, canvas)` fits a fixed canvas to its parent while preserving aspect ratio. Page IDs are numeric, while Item identity is `renderboard:<pageid>:<item_id>`. Restore an Item by its own revision, since Pages have no independent revision history.

`revisionPreview(item, revision)` returns a historical Item projection without changing Work state. After user confirmation, call `restoreItem()` to append a new revision.

## Quick stream

`quickSession(goal, { application?, onEvent?, signal? })` runs a single streamed request without persistent session context and returns the final text. `onEvent` receives events such as `text_delta`, `tool_called`, `completed`, and `error`. The SDK decodes UTF-8 across arbitrary network chunks and accepts a final NDJSON line without a trailing newline. A stream that ends before a `completed` event throws `InteraxError("Quick stream ended before completion", 502)`. HTTP failures preserve the response status, while an in-stream `error` event maps to status `502`.

The SDK reads only public STATUS data and issues API commands. Session workspace internals remain private to the backend. See the [runtime data flow](../../docs/data-flow.md) and [A2A adapter](../a2a_adapters/README.md).
