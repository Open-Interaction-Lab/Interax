# Interax Documentation

English | [中文](README.zh-CN.md)

This documentation describes the framework architecture, runtime data flow, extension points, and contribution workflow. It is for framework developers and coding agents familiar with Python, TypeScript, HTTP, and asynchronous programming. It does not replace provider or model-specific operating instructions.

## Start here

| Goal | Read |
|---|---|
| Understand the complete framework | [Architecture](architecture.md) |
| Trace a request from browser to backend | [Runtime data flow](data-flow.md) |
| Add a frontend model or A2A artifact, extend Skills/tools, or build an application | [Extension guide](extensions.md) |
| Give a coding agent repository context | [Coding Agent guide](coding-agents.md) |
| Prepare and submit a focused change | [Pull request guide](pull-requests.md) |
| Install services and configure endpoints | [Runtime and deployment](runtime.md) |
| Select a Voice frontend model | [Voice model configuration](voice-models.md) |

## Repository map

| Path | Responsibility |
|---|---|
| `src/interax_work/` | Agent runtime, tools, workspaces, persistence, and native HTTP service |
| `src/a2a_adapters/` | A2A server, task/session translation, and artifact projection |
| `src/interax_voice/` | Realtime voice frontend, provider interfaces, session pipeline, and browser client |
| `src/interax_sdk/` | Browser SDK distributed by the Work server |
| `src/omni_serving/` | Optional local GPU ASR, TTS, and VoxTurn servers |
| `src/voice_mem/` | Optional persistent voice memory and vendored VoiceMem adapter |
| `skills/` | Framework-level Skills available to generic Work deployments |
| `examples/` | Independent applications built on framework extension seams |
| `tests/` | Framework, provider-contract, and launcher tests |
| `interax.example.toml` | Shared backend, voice, and local-service configuration template |

## Development entry points

Install the complete framework and inspect available launchers:

```bash
./scripts/install.sh
./scripts/start-interax.sh --help
./scripts/start-demo.sh --help
```

The CPU installer verifies the configured ASR health endpoint. The full installer prepares local GPU services when NVIDIA tooling is available. See [runtime and deployment](runtime.md) before exposing services or changing endpoint addresses.

## Design boundaries

The framework owns reusable protocols and runtime services. Applications provide domain prompts, tools, middleware, routes, and artifact publishers through explicit extension APIs. Application Skills belong to the application package and are not implicitly added to the framework catalog. The [architecture](architecture.md) and [extension guide](extensions.md) define these boundaries in detail.
