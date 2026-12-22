# Extension Guide

English | [中文](extensions.zh-CN.md)

This guide shows where to add frontend models, A2A artifacts, backend Skills and tools, and complete applications. It is for developers changing behavior beyond TOML configuration. Before adding a framework extension, confirm that the behavior is reusable across applications; domain-specific work belongs under `examples/`.

## Add a frontend model provider

Voice providers are selected by a discriminated `provider` field in `src/interax_voice/services.py`. A provider configuration owns validation and constructs the Pipecat service used by the pipeline. The audio transport and session lifecycle remain framework-owned.

1. Find the provider contract and the closest implementation in `src/interax_voice/services.py`.
2. Add a typed configuration model with `extra="forbid"`; include only fields required by the provider.
3. Implement the service factory so credentials remain server-side and provider errors propagate.
4. Add the new variant to the appropriate ASR, TTS, or LLM union and update its default/factory dispatch.
5. Add mocked contract tests for configuration, health checks, request payloads, streaming behavior, and failure handling.
6. Document required TOML fields and environment-variable names in the provider reference and shared example config.

Keep provider-specific behavior inside the adapter. Do not add vendor conditionals to generic pipeline processors unless the protocol itself requires them.

## Publish a new A2A artifact

The adapter accepts application publishers through the `artifact_publishers` argument to `a2a_adapters.__main__.main` and `AdapterRuntime`. Each publisher implements `ArtifactPublisher` from `src/a2a_adapters/extensions.py`.

```python
from collections.abc import Sequence

from a2a.types import Artifact
from a2a_adapters.__main__ import main
from interax_work.status_view import StatusSnapshot


class ReportPublisher:
    uri = "urn:interax:reports:v1"
    description = "Publishes application reports"
    media_type = "application/json"

    def initialize(self, snapshot: StatusSnapshot) -> object:
        return frozenset(path for item in snapshot.plan_items for path in item.files)

    def project(
        self,
        snapshot: StatusSnapshot,
        baseline: object,
        *,
        session_id: str,
        requests: Sequence[str],
        complete: bool,
        published: frozenset[str],
    ) -> Sequence[Artifact]:
        return ()


if __name__ == "__main__":
    main(artifact_publishers=(ReportPublisher(),))
```

Replace the empty projection with deterministic artifacts whose IDs remain stable between revisions. Register the publisher in the application backend entry point, and advertise any extension URI only when the server actually handles it. Add tests for initial state, updates, final state, duplicate publication, and serialization.

## Add a backend Skill and tool

Use a Skill for model-facing instructions, references, and workflow guidance. Add it to `skills/<skill-name>/` for generic framework use, or to `examples/<application>/skills/` for application-only use. The Skill directory needs a `SKILL.md` with a concise description and explicit trigger conditions. Keep instructions grounded in tools the runtime actually exposes.

Use a Python tool for an operation that needs typed input, controlled side effects, or a stable machine contract. Register it with the Agent or application that owns the operation. Validate inputs at the boundary, scope file access to the intended workspace, and return a useful error instead of a fabricated success. Do not duplicate ordinary reasoning in a tool.

For each Skill or tool, add tests that prove it is loaded only in the intended deployment and that unauthorized or malformed calls cannot perform side effects. Keep private application Skills out of the root framework catalog.

## Build a frontend application

`VoiceApplication` is the session composition seam. A factory returns application data and a session callback that can attach processors, tools, backend projections, recovery, and cleanup.

```python
from collections.abc import Mapping

from interax_voice.application import SessionExtension, VoiceApplication, VoiceSession


def create_application(query: Mapping[str, str]) -> VoiceApplication:
    def create_session(session: VoiceSession) -> SessionExtension:
        async def close() -> None:
            return None

        return SessionExtension(close=close)

    return VoiceApplication(create_session=create_session, prompt="Application instructions")
```

Pass `application=create_application` to `interax_voice.server.create_app` alongside the config and routers. Voice passes the WebSocket query parameters to the factory for each connection. Keep configuration typed, and derive per-connection state inside `create_session`; never store a mutable session object in a process-global singleton. If application state must survive reconnection, persist a versioned namespace through the conversation recorder and implement `recover`.

## Build an independent example

Create `examples/<name>/` with a separately installable package, `src/<package>/`, private `skills/`, `scripts/`, tests, and English/Chinese README files. Depend on the root framework rather than copying framework internals. Keep domain prompts, routes, browser assets, model-specific contracts, and artifact publishers inside the example.

An application backend that accepts only one Skill must pass an explicit application name and Skill root to the A2A adapter. Add a deployment test that inspects the Agent Card and rejects other Skill hints. The Live Lecture implementation in `examples/live-lecture/` is the reference for application ownership and bundled Skill lookup.

Expose only supported startup scripts. The example installer should call the root installer, install the application package, build its browser if needed, and reuse the shared root `interax.toml`. Test installation idempotency and ensure it does not overwrite user configuration.

## Verify the change

Run focused tests first, then the owning subsystem suite. For a new model service, test network contracts without requiring live credentials. For an application, test the package install, its isolated Skill catalog, startup/readiness, browser assets, shutdown, and at least one end-to-end user path. Update both language versions of affected documentation and run the repository link and style checks.
