# Interax Work A2A Adapter

English | [中文](README.zh-CN.md)

The adapter exposes Interax Work sessions through A2A 1.0. A2A clients submit messages, observe or cancel tasks, and receive artifacts over JSON-RPC and SSE. Packaged Skills fall back to `interax_work/skills_builtin` when the configured directory is missing. The adapter runs beside `SessionService` and projects its structured status and registered files into A2A resources.

## Quick start

On a fresh checkout, run `./scripts/install.sh --profile backend` from the repository root. This creates `.venv` and copies [the backend preset](../../config/presets/backend-a2a.toml) if `interax.toml` is absent. Export `DEEPSEEK_API_KEY` and start the adapter with `.venv/bin/python -m a2a_adapters --config interax.toml`. This profile requires neither Node.js nor a GPU.

Configure the root `interax.toml` and provider credentials. From the repository root, install the A2A extra and start the adapter:

```bash
uv pip install --python .venv/bin/python -e '.[a2a]'
.venv/bin/python -m a2a_adapters --config interax.toml
```

The service listens on `http://127.0.0.1:8766` by default. Check the Agent Card and health endpoint:

```bash
curl -s http://127.0.0.1:8766/.well-known/agent-card.json | python -m json.tool
curl -s http://127.0.0.1:8766/health
```

Run `.venv/bin/python -m a2a_adapters --help` for host, workspace, Skills, and application options. The CLI reads the Bearer token only from the `INTERAX_TOKEN` environment variable. Binding outside loopback requires both `INTERAX_TOKEN` and `--public-url`. The Agent Card lists the persistent applications registered for this deployment and any enabled optional capabilities.

In another terminal, stream a task and follow up in the same context, or let an OpenAI-compatible model call the adapter through the bridge.

```bash
.venv/bin/python demo/a2a_client.py --skill live-slides --query "Make two slides on gravity" --followup "Add a numerical example"
.venv/bin/python demo/llm_a2a_bridge.py --prompt "Create two slides explaining Bayes' theorem"
```

## Calling the adapter

### Message routing

Each Context can have at most one active Task. Use separate Contexts for parallel work.

| Message identifiers | Behavior |
| --- | --- |
| None | Create a Context, Session, and Task |
| `contextId` only | Steer its active Task, or create a Task if none is active |
| `taskId` | Steer that active Task. If `contextId` is also supplied, they must match |
| Unknown `contextId` or completed `taskId` | Return an error. A completed Task is not reopened. Continue by sending only its `contextId` |

A Task completes when its latest accepted delegation completes. Replacing an earlier request keeps the Task active until the latest request finishes.

### Input and application selection

Messages can contain one or more `text/plain` TextParts, which are concatenated, or exactly one `application/json` Data Part. JSON accepts only these fields:

| Field | Required | Meaning |
| --- | --- | --- |
| `query` | Yes | Request text, 1–20,000 characters |
| `skill_hint` | No | Agent Card skill ID for the persistent application, or `quick-answer` when that capability is enabled |

`Message.metadata.skill` is an alternative to `skill_hint`. If both are supplied, they must match. Optional `Message.metadata.conversation_language` carries a BCP 47 tag (such as `en` or `zh`) to align task status updates, notifications, default completion replies and Interax Work planning defaults with the caller's locked session language; omitted values fall back to request text, while malformed tags are rejected. New Contexts use `--application` when set, otherwise the message's skill selection, and otherwise the `default` application. When application selection is enabled, Interax Voice may choose a skill for each new Context. The selected application is stored with the Context. Unknown applications and conflicting selections are rejected.

The Agent Card is built from the application registry at startup. With `--application`, it lists only that persistent application. Without it, registered applications, including custom ones, are listed. `quick-answer` is a separate optional capability controlled by the deployment's `allow_quick_answer` setting. The generic adapter enables it by default. Live Lecture disables it. Requests for a disabled capability are rejected.

Every message needs a unique `messageId`. Retry a request with the same ID and content to get its existing result. Reusing an ID with different content returns an error.

### Operations and streaming

| Operation | Behavior |
| --- | --- |
| `SendMessage` with `returnImmediately: true` | Accept the message, submit its delegation, and return the current Task snapshot |
| `SendMessage` without that option | Wait for the Task to finish |
| `SendStreamingMessage` | Return a Task snapshot, then stream status and artifact updates over SSE |
| `SubscribeToTask` | Send a full current snapshot, then updates, and close when the Task ends |
| `GetTask` / `ListTasks` | Read one Task, including a completed Task, or list Tasks |
| `CancelTask` | Stop execution and clear queued delegations while preserving the workspace and published artifacts |

`ListTasks` accepts a `pageSize` of 1–100 (default 50). Set `includeArtifacts` to `true` to include artifacts. Both `ListTasks` and `GetTask` accept `historyLength` to limit each Task to its most recent messages. Use `0` for no history or omit the field for the full history.

Closing an SSE connection ends the subscription but does not stop the Task. Events missed during disconnection are not replayed individually. A new `GetTask` request or subscription returns the current full snapshot. The server closes subscriptions whose consumers fall too far behind.

### One-off response: `quick-answer`

When enabled, `skill_hint: "quick-answer"` invokes QuickAgent for a single request. It can use registered tools and MCP, then returns one text Message without creating a Session or Task.

- The request must omit `contextId`, `taskId`, and `referenceTaskIds`.
- The adapter waits for the result even when `returnImmediately` is set. Streaming calls send only the final Message, not intermediate model deltas.
- Execution uses a temporary workspace without session memory. Generated files are not published.
- Concurrent calls with the same `messageId` share one execution. Once completed, retries return the saved response, including after a process restart. A failed or interrupted request returns its stored error on retry and does not run tools again.
- Disconnecting the client does not cancel an accepted request.

Use a persistent Task when the result needs follow-up edits.

## Artifacts and extensions

| Artifact | Content and format |
| --- | --- |
| `presentation` | Ordered page collection from the Session Renderboard, published after visible content is ready as `application/json` with the renderable HTML extension |
| `content:<itemId>` | A standalone HTML file as a one-page collection |
| `answer` | The latest delegation's explicit text answer, or a short completion summary based on page delivery |
| `notifications` | NDJSON timeline of acceptance, follow-up requests, plan changes, page readiness, and change summaries |
| `narration` | Page narration organized into reading steps, only when the creating request enabled the narration extension and pages contain narration |

The Agent Card declares optional extensions. Clients request them with the `A2A-Extensions` header. The adapter provides interaction-profile, notification-timeline, and renderable-HTML extensions. Application publishers can add extensions, such as Live Lecture narration. Ordinary workspace files and intermediate worker reports are not automatically published. See the [data flow](../../docs/data-flow.md) and [extension guide](../../docs/extensions.md) for publication and negotiation contracts.

## Configuration and deployment

Run `python -m a2a_adapters [options]`.

| Option | Default | Purpose |
| --- | --- | --- |
| `--config` | `interax.toml` | Shared configuration. The adapter removes `[a2a_frontend]` before validating Work settings |
| `--host` | `127.0.0.1` | Listen address |
| `--port` | `8766` | Listen port |
| `--public-url` | `http://{host}:{port}` | Client-visible service URL for the Agent Card and files |
| `--application` | unset | Fix the application for new Contexts |
| `--workspaces` | `workspaces` | Parent directory for Session workspaces |
| `--database` | `{workspaces}/.a2a/state.sqlite3` | SQLite database for adapter state |
| `--skills` | `skills` | Skill directory, falling back to packaged framework Skills if absent |

Set `INTERAX_TOKEN` to enable Bearer authentication. When binding outside loopback, configure both `INTERAX_TOKEN` and `--public-url`. Put production deployments behind an HTTPS reverse proxy. All callers using the same token can access every Context, so use it only behind a trusted access layer. A workspace directory and its database must be owned by one service process. Use a separate `--workspaces` path for development instances.

## Source map

| File | Purpose |
| --- | --- |
| `__main__.py` | CLI, configuration loading, and `SessionService` creation |
| `server.py` | Agent Card, Bearer authentication, routes, and registered-file reads |
| `handler.py` | A2A SDK request-handler operations |
| `runtime.py` | Routing, steering, cancellation, structured status observation, and subscriptions |
| `inputs.py` | Text and JSON input validation |
| `store.py` | SQLite task state, ID mapping, message deduplication, and cross-Task HTML versions |
| `source.py`, `artifacts.py` | Session status projection and artifact readiness |
| `notifications.py` | Notification timeline |

Live Lecture publishes narration artifacts through `publisher.py` and `artifacts.py` in `examples/live-lecture/src/interax_live_lecture/`.

Applications can publish notifications through the runtime. Artifact references must point to artifacts saved for that Task, and completed Tasks cannot receive new notifications.

## Development and tests

Install development and A2A dependencies, then run the adapter contract tests:

```bash
uv pip install --python .venv/bin/python -e '.[dev,a2a]'
.venv/bin/python -m pytest -q tests/test_a2a_adapter.py tests/test_a2a_source.py
```

Tests use the official A2A client over local TCP. A controlled model drives Work execution, while SQLite and workspaces are temporary. Coverage includes routing, steering, idempotency, cancellation, notification ordering, page updates and deletions, cross-Task versions, restart recovery, and artifact/notification ordering.

## Inspect with A2A Inspector

[A2A Inspector](https://github.com/a2aproject/a2a-inspector) can inspect the Agent Card, send messages, subscribe to events, and read Tasks and Artifacts. It requires Go 1.26 or later. Start the adapter in one terminal, then configure Inspector with `http://127.0.0.1:8766` and enable the extensions required by your test.

## Current limitations

- Only one active Task is supported per Context.
- SSE does not replay individual events after a disconnect. Reconnect to receive the current snapshot.
- All callers share Context access when using a single Bearer token.
- Workspace and database paths cannot be shared by multiple adapter processes.
- A2A has no standard notification operation, so notification timeline updates are exposed through an optional extension.

See the [A2A 1.0 specification](https://a2a-protocol.org/v1.0.0/specification/) and the [runtime data flow](../../docs/data-flow.md) for protocol and lifecycle details.
