# Framework Architecture

English | [中文](architecture.zh-CN.md)

This reference explains the framework components, their boundaries, and how applications extend them. It is intended for developers who need to change runtime behavior rather than only configure a deployment. Runtime event ordering is described separately in [data flow](data-flow.md).

## System layers

Interax has three cooperating layers. The UI owns presentation and interaction. A frontend owns the user session, input/output devices, model orchestration, and backend connections. A backend owns planning, tool execution, durable work state, and artifacts. The layers communicate through explicit HTTP, WebSocket, and A2A contracts.

```text
UI / browser
    │ WebSocket, HTTP, browser SDK
    ▼
Frontend application
    │ BackendInterface
    ├── A2A agents
    └── local ASR / TTS / turn services
             ▲
             │ A2A tasks, events, artifacts
             ▼
Backend runtime
    ├── Agent / model provider
    ├── Skills and tools
    ├── workspace and STATUS state
    └── artifact publishers
```

The diagram describes ownership rather than deployment topology. A process can host several components, while model servers can run on separate machines. Network addresses and credentials belong in `interax.toml` or the deployment environment, not in application source.

## Framework components

### Agent runtime

`src/interax_work/` implements model calls, agent turns, tool dispatch, handoffs, streaming, workspace management, and persistence. `interax_work.harness` assembles a runtime `SessionService` and exposes a native HTTP API. The service resolves configuration through `interax_work.config.InteraxConfig` and receives its Skill root at startup.

Skills provide domain instructions and resource files. Python tools provide executable capabilities. The runtime reads Skills from the configured Skill directory; applications can supply a private directory without changing the framework catalog. Tool registration and permission checks remain runtime responsibilities.

### A2A adapter

`src/a2a_adapters/` adapts backend sessions to the A2A server protocol. `AdapterRuntime` owns task/session association, task state transitions, event subscriptions, and durable adapter metadata. `a2a_adapters.server` exposes the HTTP routes. `ArtifactPublisher` is the application extension point for projecting additional domain artifacts.

The adapter is not a second agent runtime. It delegates execution to `SessionService`, observes structured status and workspace changes, then maps them to A2A Tasks, updates, notifications, and Artifacts. The Agent Card advertises only enabled operations and application extensions.

### Voice frontend

`src/interax_voice/` creates one voice session per browser connection. `VoiceConfig` composes ASR, TTS, LLM, turn detection, recording, memory, and backend-agent configuration. Provider selection is validated by typed configuration models in `services.py`. `BackendInterface` presents A2A tasks, artifacts, operations, and connection events to independent session consumers.

`VoiceApplication` and `SessionExtension` let an application contribute a prompt, function tools, frame processors, task projections, routes, lifecycle hooks, and session recovery behavior. Framework code does not import Live Lecture modules. Application factories are assembled at the server boundary.

### Browser SDK and clients

`src/interax_sdk/` contains the Work browser SDK. `src/interax_voice/web/` implements the reference voice client and consumes backend events. These clients are examples of protocol consumers, not the owner of backend state. A new UI can use the published HTTP and event contracts without importing Python code.

### Model services and memory

`src/omni_serving/` contains optional local GPU ASR, TTS, and VoxTurn servers. Their dependency environment and checkpoint management are separate from the framework's CPU runtime. `src/voice_mem/` contains optional long-term memory integration and the selected vendored VoiceMem runtime. Both are optional features, not requirements for generic Work applications.

## Extension ownership

| Concern | Framework contract | Application responsibility |
|---|---|---|
| ASR, TTS, and LLM | Typed provider interfaces, lifecycle, frames | Add provider adapter and configuration when the shared contract is insufficient |
| A2A access | `BackendInterface`, operations, snapshots, events | Compose session consumers and handle domain meaning |
| A2A output | Task and standard artifacts | Implement `ArtifactPublisher` for application-specific artifacts |
| Agent behavior | Agent runtime, tool API, Skill loading | Add Skills and tools in the appropriate catalog or application package |
| Voice session | `VoiceApplication`, `VoiceSession`, `SessionExtension` | Supply prompts, tools, processors, routes, and lifecycle hooks |
| Browser UI | HTTP/WebSocket contracts and reference clients | Implement presentation and reconnect behavior |
| Example application | Reusable extension seams | Own its dependencies, browser, Skill, configuration, and launch scripts |

Put a behavior in the framework only when it is domain-neutral and useful to more than one application. Keep application-specific policy and data formats under `examples/<name>/`.

## Configuration boundary

`interax.example.toml` is the single template for Work providers, agents, Voice providers, frontend settings, and model-service endpoints. Each runtime parses only its own top-level sections and validates those sections strictly. This allows processes to share the file without treating unrelated settings as runtime options. See [runtime configuration](runtime.md) for section ownership and startup commands.

## Reliability and security boundaries

The frontend owns browser connections and should not expose provider credentials to the browser. Backend access tokens are supplied by the frontend server. Backend agents own workspace files and structured task state. Adapter persistence owns A2A identifiers and notification state. GPU model servers should remain on trusted networks unless deployment adds authentication and TLS.

Application extension callbacks run in the owning process. Keep callbacks bounded, asynchronous where they perform I/O, and explicit about cleanup. Session state must be per connection unless the application deliberately persists it.

Work owns delivery snapshot construction and resolves registered workspace content through `SessionService.delivery_snapshot`. The A2A adapter maps this public snapshot into tasks, events, and artifacts.
