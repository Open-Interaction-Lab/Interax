# Backend clients and consumers

English | [中文](README.zh-CN.md)

The backend package connects voice sessions to A2A agents. `BackendInterface` owns discovery, operations, task snapshots, and event subscriptions. `NotificationTimeline` validates and stores notification records. `RenderableHtml` projects HTML page collections. `BackendTaskProcessor` integrates these consumers with Pipecat model tools. `RtviBackendBridge` forwards task, connection, and HTML updates to the browser.

## Configure

Install the `voice` and `a2a` extras and run the adapter.

```bash
python -m a2a_adapters --port 8766
```

```toml
[a2a.agents.interax]
url = "http://127.0.0.1:8766"
```

`BackendInterface.send_message` accepts text or a standard A2A Message dictionary, including parts and metadata. Message IDs must agree with any separately supplied context or task ID.

The model tools are `send_message`, `get_task`, and `cancel_task`. The optional `skill` argument becomes `Message.metadata.skill`.

## Recover a delayed submission

`send_message` uses a stable A2A `messageId`, including when the Context is still unknown.
Callers can supply `message_id` for text or set `messageId` in a Message. This ID identifies the
wire request. `operation_id` correlates local events and application tool callbacks.

After a send times out, the client makes one recovery call with the same Message and ID if
the Agent Card advertises `urn:interax:a2a:message-idempotency:v1`. The recovery call has a
three-second deadline. A recovered Task follows the usual tracking path, including
`OperationResolved` and `on_a2a_message`, and returns an `accepted` tool result with the Task
and Context IDs. A delegation from the main model also invokes `on_task_result`.
A delegation with `application_origin=True` delivers its result through the tool's result
callback and skips `on_task_call` and `on_task_result`.

If acceptance remains unknown, including when recovery returns a server internal error,
the caller receives `SendMessageTimeoutError.message_id`.
The model tool returns an error with the same ID in `request_id`. Agents without the
idempotency capability receive a single send. A caller that retries later should confirm
the capability and reuse the original Message, including its ID and metadata.

## Context tracking scope

`BackendInterface(contexts=None)` tracks all returned tasks. An empty list starts without tracked contexts. New work submitted through the instance automatically enrolls its returned context. Sends, queries, and cancellations with explicit context or task IDs do not expand the scope. Use `track_context(agent, context_id)` to enroll explicitly, then query to load tasks. Scope controls local caching, subscriptions, and consumption; it is not backend authorization.

`BackendTaskProcessor` can maintain its own context scope over a shared interface. Consumers enroll independently and can replay retained tasks and notifications when joining an existing context. Tasks are addressed by agent and task ID; an optional `context_id` verifies membership, and mismatched returned identities raise errors.

## Lifecycle and events

Use `BackendInterface` as an async context manager or close it explicitly. Start consumers before reading their state. Close subscriptions and consumers before the underlying backend. Subscriptions expose `flush()` and `close()`.

Events include `TaskUpdated`, `ArtifactUpdated`, `AgentsUpdated`, `ConnectionUpdated`, and `OperationResolved`. Each subscription has an independent delivery queue. Callback failures are retried with a 0.25-second delay.

`BackendTaskProcessor` accepts the backend, timeline, HTML consumer, local work callbacks, and model notice callbacks. Its prompt is assembled under `harness/prompt/backend.py`.

## Browser delivery

`RtviBackendBridge` emits `a2a_agents`, `a2a_task`, `a2a_submission`, `a2a_connection`, `renderable_html`, and `renderable_html_error`. Operation IDs travel in `toolCallId`. HTML content is sent once per connection, with later messages referencing `htmlKey`.

Application consumers can subscribe to their own artifacts through `BackendInterface`.

See the [voice frontend](../README.md) for pipeline assembly.
