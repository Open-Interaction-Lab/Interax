# Sandbox sessions and lifecycle

English | [中文](README.zh-CN.md)

The session layer applies manifests and capabilities to execution backends and manages connections, mounts, snapshots, and archives.

- `base_sandbox_session.py`, `sandbox_session.py`, and `sandbox_client.py` define sessions and clients.
- `manager.py`, `sandbox_session_state.py`, and `events.py` manage state and events.
- `manifest_application.py` and `manifest_ops.py` apply manifests.
- `mount_lifecycle.py` and `snapshot_lifecycle.py` manage mounts and snapshots.
- `archive_ops.py`, `archive_extraction.py`, and `tar_workspace.py` transfer archives.
- `workspace_payloads.py` and `bounded_read.py` handle workspace payloads and bounded reads.
- `pty_types.py`, `pty_output.py`, and `sinks.py` handle terminal output.
- `runtime_helpers.py`, `dependencies.py`, `utils.py`, and `__init__.py` provide runtime support and exports.

Work HTTP queues and durable conversation history are implemented in `interax_work/harness/`.
