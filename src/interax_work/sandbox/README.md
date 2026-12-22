# Sandbox runtime

English | [中文](README.zh-CN.md)

SandboxAgent and host integrations use this execution layer. Work session permissions and workspaces are managed by `workspace.py` and `session.py` in the parent package.

- `sandbox_agent.py`, `runtime.py`, and `runtime_agent_preparation.py` assemble agents and execution environments.
- `config.py`, `types.py`, and `errors.py` define configuration, records, and errors.
- `manifest.py`, `manifest_render.py`, and `materialization.py` handle resource manifests.
- `files.py`, `workspace_paths.py`, and `apply_patch.py` handle files and patches.
- `snapshot.py`, `snapshot_defaults.py`, and `runtime_session_manager.py` manage snapshots and sessions.
- `remote_mount_policy.py` and `_mount_security.py` validate remote mounts.
- `capabilities/` provides filesystem, shell, memory, and tool capabilities.
- `entries/` defines manifest resources and remote storage mounts.
- `instructions/` contains runtime prompt assets.
- `memory/` extracts, consolidates, and stores memories.
- `sandboxes/` contains Docker and Unix-local backends.
- `session/` manages connections, mounts, snapshots, and archives.
- `util/` provides I/O, archive, and retry operations.

Preserve applicable license and copyright notices when distributing this runtime.
