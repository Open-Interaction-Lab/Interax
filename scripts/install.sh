#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required. Install it from https://docs.astral.sh/uv/ before continuing." >&2
  exit 1
fi

unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
find_python_312() {
  (cd /tmp && env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv python find 3.12 2>/dev/null)
}
if ! python_312="$(find_python_312)"; then
  echo "Python 3.12 was not found; installing it with uv." >&2
  (cd /tmp && env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv python install 3.12)
  python_312="$(find_python_312)"
fi
venv_python="$root/.venv/bin/python"
venv_python_version=""
if [[ -x "$venv_python" ]]; then
  venv_python_version="$("$venv_python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
fi
if [[ "$venv_python_version" != 3.12 ]]; then
  echo "Creating the framework Python 3.12 environment at $root/.venv."
  uv venv --clear --python "$python_312" "$root/.venv"
fi

echo "Installing Interax framework, voice frontend, and development dependencies."
UV_PROJECT_ENVIRONMENT="$root/.venv" uv sync --project "$root" --python "$python_312" --locked \
  --extra dev --extra voice --extra a2a --extra lecture --extra voice-mem --extra voice-mem-audio
if command -v npm >/dev/null 2>&1; then
  (cd src/interax_voice/web && npm ci && npm run build)
else
  echo "npm is required to build the Voice browser. Install Node.js and npm." >&2
  exit 1
fi
if [[ ! -e "interax.toml" ]]; then
  cp "interax.example.toml" "interax.toml"
fi
echo "Installation complete. Configure interax.toml, then run ./scripts/start-interax.sh and ./scripts/start-demo.sh."
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected. Preparing all local ASR, TTS, and VoxTurn services."
  "$root/scripts/install-gpu.sh" all
else
  echo "No NVIDIA GPU detected. Configure ASR, TTS, and VoxTurn endpoints in interax.toml."
fi
