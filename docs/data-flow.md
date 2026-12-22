# Runtime Data Flow

English | [中文](data-flow.zh-CN.md)

This guide follows requests through the Work backend, A2A adapter, Voice session, and browser. It targets developers debugging latency, event ordering, or persistence. It covers the reference runtime; application-specific steps are described in [extension guide](extensions.md).

## Work task lifecycle

1. The client sends a request to the native HTTP API or an A2A endpoint. The A2A adapter validates the message, supported content modes, skill hint, and deployment policy.
2. `AdapterRuntime` creates or resumes a `SessionService` session and records the task-to-session relationship. Duplicate message IDs are checked against durable receipts before execution.
3. The agent runtime loads its configured Skill context and tools, then streams model output and executes requested tools. Workspace writes and structured status updates are persisted by the service.
4. The adapter monitors session events and workspace snapshots. It emits A2A status updates, notifications, and artifact updates as the observable state changes.
5. On completion, the adapter records final task state and artifacts. Reconnecting clients can fetch the task and subscribe to subsequent updates.

The adapter serializes short state transitions but does not hold its global lock over model execution or event consumption. Artifact publishers receive snapshots and per-run baselines so that application projections can be computed without owning the model loop.

## Voice turn lifecycle

The voice client opens a WebSocket-backed session. The server creates transport, provider clients, a per-session `BackendInterface`, application extension state, trace observers, and optional memory and recording stores. Resource ownership is scoped to the session and closed when the connection ends.

The core audio path is ordered as follows:

```text
browser microphone
  → transport input and client messages
  → VAD
  → configured ASR
  → user transcript aggregation
  → optional memory recall
  → application before_llm processors
  → LLM and registered function tools
  → action-tag processing and tool fillers
  → configured TTS
  → transport output
  → application after_output processors
  → backend task observer
  → assistant transcript aggregation
  → browser RTVI events and audio
```

Turn detection selects the next user turn boundary and barge-in behavior. The selected schemes may combine local SmartTurn rules with the optional VoxTurn service. An unavailable VoxTurn endpoint falls back according to the configured scheme. The connection receives status messages when optional memory audio or recording layers finish initialization.

## Frontend and backend synchronization

`BackendInterface` is session-scoped. It connects to configured A2A agents, stores detached snapshots, increments a local revision when task/artifact state changes, and publishes typed events to subscribers. Consumers can subscribe with replay to receive the current baseline followed by live events.

Application consumers use the same operations and events as framework consumers. They should not create independent A2A clients for the same session because that splits ordering, connection status, and deduplication. The browser receives projected application messages through the frontend protocol; backend credentials remain server-side.

## Artifact publication

The adapter projects standard work state and invokes each registered `ArtifactPublisher` with a status snapshot, initialized baseline, session ID, accepted requests, completion state, and already-published keys. A publisher returns A2A `Artifact` values. The runtime fingerprints artifacts and sends updates only when their serialized content changes.

Consumers should treat artifact IDs as stable identities and revisions as updates to those identities. Final artifacts are associated with the terminal task state. Application publishers should avoid embedding credentials or untrusted raw HTML without an explicit rendering policy.

## Persistence and recovery

Backend workspace state, task receipts, adapter metadata, conversations, memory, and recordings use separate stores because they have different retention and ownership. A task receipt prevents an identical A2A message from starting duplicate work. Conversation persistence restores frontend turns and application state for a resumed conversation. Application recovery hooks restore external state after the framework has rebuilt the session.

When debugging a lost update, identify the owning store first. Check the client event stream, frontend revision, backend task/artifact snapshot, and durable receipt separately. A browser reconnect does not imply that model work is restarted.

## Failure propagation

Configuration and validation errors fail at process or request boundaries. Provider failures are emitted through the owning frontend or backend event path. A failed model call must not be converted into a successful empty response. Optional subsystems such as memory can report unavailable status while the core voice interaction continues, but required ASR, LLM, and TTS failures affect the corresponding turn.

For a practical diagnosis, first check process readiness and configured endpoint health, then follow one request ID or task ID across logs and event payloads. Keep secrets out of captured logs and issue reports.
