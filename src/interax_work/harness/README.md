# Interax Work HTTP Service

English | [中文](README.zh-CN.md)

This package implements the Interax Work HTTP API and session orchestration.

- `service.py` owns session lifetimes, command queues, recovery, read-only resources, and quick calls.
- `catalog.py` discovers existing workspaces and validates persisted identities.
- `http.py` exposes session commands, STATUS, registered files, authentication, CORS, SDK distribution, and NDJSON streams.
- `quick.py` runs one-turn agents in temporary workspaces.
- `__main__.py` starts the service with `python -m interax_work.harness`.

The browser SDK lives in [`src/interax_sdk/`](../../interax_sdk/README.md). See the [extension guide](../../../docs/extensions.md) and [runtime data flow](../../../docs/data-flow.md).
