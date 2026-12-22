---
name: interax-build-app
description: Develop a real-time Interax application or reusable Work Skill, from the first user interaction through voice integration, artifact delivery and offline tests.
---

# Build a real-time Interax application

Respond in the user's language. Read [architecture](../../../docs/architecture.md), [data flow](../../../docs/data-flow.md) and [extension contracts](../../../docs/extensions.md). Use [Live Lecture](../../../examples/live-lecture/) as a working example.

## Define the first user path

Ask for missing details in one short exchange. Who uses the app and what should happen after one request? Clarify voice or text input, interruption and resume behavior, what Work should deliver (board, interactive HTML, files or structured data), whether it needs a private Skill and whether the existing browser is enough. Agree on one observable end-to-end result and a failure case.

## Choose the smallest extension

- For reusable instructions and resources with existing tools and UI, add `skills/<name>/SKILL.md` with a clear trigger. Test catalog discovery and update any explicit framework catalog expectations. Use a typed tool only for operations requiring validated inputs or controlled effects.
- For private behavior, custom artifacts, voice callbacks or a dedicated browser, create an installable `examples/<app>/` package with `pyproject.toml`, `src/<package>/`, private `skills/`, `scripts/`, tests and bilingual READMEs. Keep domain logic out of framework modules. Never register private Skills under root `skills/` or the coding-agent catalog.

## Deliver one complete interaction

Use the following order for an independent app. Follow only the seams the interaction needs.

1. Define a request, stable artifact ID, update and terminal result. Write a failing offline test. Wire the private Skill to Work and A2A with the same explicit Skill root and application name. Follow `examples/live-lecture/src/interax_live_lecture/backend.py` for installed Skill lookup and `scripts/start.sh` inside that example for launcher arguments.
2. Use built-in file or HTML delivery where sufficient. For domain data, implement `ArtifactPublisher` from `src/a2a_adapters/extensions.py`. Follow the example's `publisher.py` to initialize a baseline and project deterministic revisions. Register via `artifact_publishers`. Advertise only implemented capabilities and handle duplicate updates.
3. For custom Voice behavior, pass `application=create_application` to `interax_voice.server.create_app`. Check the example's `server.py` and `application.py`. Validate query parameters in `create_application(query)`, return a `VoiceApplication`, then allocate mutable state and subscriptions inside `create_session(session)`. Use the session backend and return a `SessionExtension` with cleanup. For resume, persist versioned state under the app's own namespace and implement recovery. Never share mutable state between connections.
4. Render the first artifact with the existing client or an app-owned browser shell. Keep credentials server-side. Add installation and startup scripts that reuse the shared root `interax.toml`, preserve it across reinstalls and stop child processes on failure. Use temporary configs for tests. For a new TOML namespace, update the owning strict model and both shared-section filters.

## Prove the boundary

- Install from the workspace into a test environment. Verify package imports, bundled Skill discovery and unchanged user config on a second install. Inspect the actual `/.well-known/agent-card.json` using a test server. Assert exactly the intended Skills, reject unrelated hints and confirm the framework catalog is unchanged for a private app.
- Mock external services. Cover initial, repeated and final publication, two simultaneous sessions, interruption, disconnect cleanup, readiness and shutdown. Exercise the first user path with fake model responses.
- Run `.venv/bin/python -m pytest -m 'not integration and not voice_live' tests/test_a2a_adapter.py tests/test_repository_layout.py examples/<app>/tests` after replacing the app path. For a generic Skill, run `tests/test_skills.py` and `tests/test_skill_runtime.py` instead of app tests. Run `node --test tests/sdk.test.mjs` and the app's browser tests. For a shell following Live Lecture, run `npm ci && npm run typecheck && npm test && npm run build` in its web directory.
- Document setup, configuration, start/stop commands and one example request in English and Chinese. Follow the [coding agent checks](../../../docs/coding-agents.md#run-focused-checks) and report what was tested offline and what still requires live services.
