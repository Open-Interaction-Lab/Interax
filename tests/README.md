# Tests

English | [中文](README.zh-CN.md)

The test suite covers framework contracts, persistence, API behavior, browser SDK behavior, and the Live Lecture application. Framework tests live under `tests/`; application-specific tests live beside the application under `examples/<application>/tests/`.

## Run

For browser tests, install Chromium and both web workspaces from the repository root. On Linux, use `install --with-deps chromium` if system libraries are missing. The end-to-end voice tests also require the optional Voice dependencies.

```bash
.venv/bin/python -m playwright install chromium
(cd examples/live-lecture/src/interax_live_lecture/web && npm ci)
(cd src/interax_voice/web && npm ci)
```

After a full install, run the CPU checks below from the repository root. For a fresh environment, use the [locked installation](../README.md#reproducible-installation-and-package-imports) first. Reserve `uv sync --locked --extra dev` for a separate minimal environment. It can remove optional dependencies and the installed example package, causing tests to skip.

```bash
.venv/bin/python -m pytest -m 'not integration and not voice_live'
node --test tests/sdk.test.mjs examples/live-lecture/tests/demo_lecture.test.mjs
git ls-files -z '*.sh' | xargs -0 -n1 bash -n
bash tests/scripts/test-start-interax.sh
bash tests/scripts/test-live-lecture-start.sh
```

The pytest command excludes tests marked `integration` and `voice_live`. Node tests and shell checks run without model credentials, running services, or a GPU. The two launcher contract tests use mocks and temporary files.

Tests marked `integration` require provider credentials and the relevant model services. Tests marked `voice_live` require a running Voice frontend and the configured endpoints. GPU model-server startup acceptance requires a compatible GPU host. On CPU hosts, the model-service suite checks command construction and Python syntax only.

## Live behavior checks

The following checks use real application workflows and browser behavior. Application-specific tests remain under their application's test directory.

| Test | Coverage |
| --- | --- |
| `test_harness_live.py` | HTTP and Chromium delivery for `live-slides`, multi-topic pagination and execution during planning |
| `test_adaptive_live.py` | Generic Streaming/Coding file generation, rendering, follow-up questions, existing files, edits, and mixed goals |
| `test_demo_live.py` | Workbench static routes and application asset isolation |
| `test_quick_live.py` | Real tool reads and writes, NDJSON events, first-text timing, final answers, and temporary-workspace cleanup |
| `test_session_agents_live.py` | Root Agent types, independent STATUS data, nested CodingAgent file delivery, application replacement, and hidden-content recovery |
| `test_capabilities_live.py` | Real stdio MCP discovery and calls, browser navigation/input/screenshots, source restrictions, and model tool selection |
| `test_web_research_live.py` | Search/Fetch providers, research delivery, CodingAgent and Quick answers, and first-plan/first-visible timing |
| `test_lecture_live.py` | Narration readiness, slide timing, progressive workbench display, narration-following pages, and manual page changes |
| `live_support.py` | Temporary HTTP servers, prefix proxies, Chromium discovery and mouse input on scaled frames |
| `voice/test_live_e2e.py` | Browser voice conversations, multiple turns, interruptions, delegation progress, and recovery. Requires a Voice frontend and Qwen3-TTS CustomVoice with built-in `Vivian`. Start TTS with `./scripts/start-tts.sh <gpu>`. Set `INTERAX_VOICE_E2E_URL` and `INTERAX_VOICE_E2E_TTS_URL`; failure cases also need `INTERAX_VOICE_E2E_FAILING_URL`. Set `INTERAX_VOICE_E2E_RECORD_DIR` to save session events. This suite is marked `voice_live`, so `-m integration` does not run it. |

Live checks distinguish the first readable intermediate result from the final delivered components. Browser scenarios use real input and generated content.

## Protocol regression

`test_a2a_source.py` checks structured-state delivery filtering for placeholders, direct content, prior output during updates, internal research files, and explicit text answers. `test_a2a_adapter.py` covers A2A Task, artifact, and notification semantics, including Agent Card capabilities for fixed, selectable, and custom applications. `voice/test_interaction.py` checks that Skill IDs, descriptions, examples, and input/output types from the live Agent Card reach the frontend.

| Test files | Coverage |
| --- | --- |
| `test_adaptive_answers.py`, `test_provider_thinking.py` | On-demand boards, source permissions, raw delegation, tool scope, direct answers, and thinking-field mapping for DeepSeek, Qwen, OpenAI, and unknown gateways |
| `test_session_agents.py` | Agent class policies, cloning, subspace ownership, handoff, cancellation, read-only child observation, and regular STATUS updates |
| `test_session_history.py` | History discovery, static reads, identity-preserving restore, pages and revisions, concurrent opens, and corrupt records |
| `test_harness_service.py`, `test_harness_http.py` | Lifecycle, queues, in-flight delegations, tools/MCP, authentication, read-only resources, and path boundaries |
| `test_planning_stream.py` | Arbitrary token chunks, item admission, dependency ordering, per-Item revision serialization, pagination, plan correction, and preservation of admitted work |
| `test_generated_content.py` | Early components, exact and empty patches, bounded correction, source-version conflicts, tool results, and actual failure causes |
| `test_components.py`, `test_renderboard.py` | Canvas, capacity, isolation, templates, revisions, visibility, application replacement, focus, and restore conflicts |
| `test_agent_workspaces.py`, `test_workspace.py`, `test_scheduler.py` | File declarations, concurrency/resource locks, diffs, cancellation/retry, request dependencies, and indexing |
| `test_plans_status.py`, `test_status_contracts.py` | STATUS schema, read-only projection, component allowlists, public/private persistence, summaries, and Item-local revisions |
| `test_skill_runtime.py`, `test_skills.py`, `test_config_examples.py`, `test_config_runtime.py` | Skill loading and lifecycle, public configuration templates, providers, Agent parameters, factories, and inference defaults |
| `test_interactions.py`, `test_workflows.py` | Single-call streaming, retries, classification, workflow routing and policy restoration |
| `test_tools_extra.py`, `test_web_tools.py` | External tools, Search/Fetch authentication and retries, truncation, visible errors, source research, concurrency, and Coding/Quick integration |
| `test_agent_runtime_integration.py` | Streaming Agent/Runner execution, tools, guardrails, cancellation, and plan validation |
| `test_slide_plan_policy.py`, `test_lecture.py`, `demo_lecture.test.mjs` | Page ownership and titles, lecture records and layouts, narration steps, and workbench playback |
| `sdk.test.mjs` | Browser commands, fetch binding, chunked UTF-8, STATUS parsing, previews, and errors |

`helpers.py` provides controlled protocol fixtures and `__init__.py` enables package-relative imports. Add offline regression tests beside protocol changes and real API/browser scenarios for domain behavior changes.

## Optional video capabilities


## Voice delegation and clarification

| Test | Offline coverage |
| --- | --- |
| `voice/test_extension_examples.py` | Publisher and session factory examples in both extension guides |
| `voice/test_backend_interface.py`, `voice/test_interaction.py` | Backend subscriptions, extensions, A2A snapshots, notifications, scheduling and interruption |
| `voice/test_pipeline.py` | Audio and tool calls against a controlled A2A backend, speech before tool arguments, delegation and mixed tools, prompt ordering with and without search, Job cards and one-time reminders after reconnect |
| `voice/test_jobs.py` | Job validation, reminder identity, persistence and recovery |
| `voice/test_action_tags.py`, `voice/test_tts.py` | Fragmented action tags, multiple Job starts, suppression of tool and DSML markup, continued replies, streaming PCM and newline flushing |
| `voice/test_renderable_html.py`, `voice/test_server.py` | HTML validation, model references, delivery during speech, HTTP routes and removal of the native proxy |
| `voice/test_clarification_eval.py` | Fixtures and scoring for the [evaluation runner](../src/interax_voice/eval/README.md) |
| `voice/test_live_a2a.py` | Agent and Task isolation, terminal states and page matching in `voice/live_a2a.py` for live acceptance |
| `../src/interax_voice/web/test/` | Cross-Task versions, empty collection tombstones, selection and asset resolution |

`voice/test_live_browser.py` runs browser callbacks with a mocked RTVI client. Use `voice/test_live_e2e.py` for live speech checks.
