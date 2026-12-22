# Pull Request Guide

English | [中文](pull-requests.zh-CN.md)

This guide explains how to propose framework changes by extension type. It is for contributors who have a working implementation and need to prepare a reviewable change. Repository-wide test commands and architecture boundaries are in the [Coding Agent guide](coding-agents.md) and [architecture reference](architecture.md).

## Scope the proposal

Describe the user-visible behavior, the owning framework layer, and why the change belongs in the framework rather than an example. Keep one primary concern per pull request. Separate mechanical file moves from behavior changes when that makes review safer. Link a tracked issue when it defines compatibility or a production defect.

## Prepare model-provider changes

Include typed configuration, factory registration, error mapping, and tests for valid and invalid settings. Tests should mock HTTP or WebSocket boundaries and cover response parsing, timeouts, authentication header construction, and streaming termination. Never put real credentials or live service dependencies in CI.

Document provider defaults, required endpoint paths, health-check behavior, and environment variable names. If the provider changes audio format, sample rate, or streaming semantics, explain the conversion boundary and test it.

## Prepare A2A and artifact changes

State the protocol impact and compatibility behavior. For new artifacts, specify media type, stable ID strategy, update semantics, completion behavior, and how clients discover the extension. Test repeated submissions, artifact changes, final publication, and reconnect/resume behavior where applicable.

Do not expose a capability in the Agent Card unless the deployment accepts and implements it. Keep generic A2A behavior backward-compatible unless the PR explicitly introduces a versioned contract.

## Prepare Skills and tool changes

Include the Skill's trigger description, supported workflow, and required tools. For tools, document the input/output schema and side effects. Add tests proving the intended Skill catalog and tool permissions. Keep examples and fixtures minimal, and do not include user data, credentials, or model-generated private content.

## Prepare an application example

Keep application code, Skill files, browser assets, package metadata, and launch scripts under `examples/<name>/`. Provide an English README and Chinese counterpart with installation, configuration, start, health check, and shutdown instructions. Test isolated Skill discovery, package installation, frontend build, startup/readiness, and cleanup.

## Review checklist

- The implementation follows the existing extension boundary and has a focused diff.
- Tests cover the changed behavior and relevant failure paths.
- Public configuration, endpoints, and API contracts are documented in both languages.
- Script paths, permissions, checkpoint locations, and user config preservation are correct.
- No generated output, credentials, local cache, or unrelated cleanup is included.
- License and attribution requirements for copied or vendored material are preserved.
- CI-relevant CPU tests, type checks, lint, shell syntax, and browser checks pass, or limitations are stated.

## Submit and follow up

Use a title that names the behavior changed. The PR description should explain the problem, design choice, test commands, and any compatibility or deployment impact. For a model or GPU change, distinguish mock validation from real hardware validation. Respond to review comments with focused commits and update both language versions when the public contract changes.
