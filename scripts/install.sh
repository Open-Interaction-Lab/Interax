#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

profile="full"
usage() {
  cat <<'EOF'
Usage: scripts/install.sh [--profile backend|voice-api|full]

Install Interax Python and frontend dependencies into .venv.
  --profile backend    Install only Work backend and A2A adapter (--extra a2a). No Node.js or GPU needed.
  --profile voice-api  Install Work, A2A, and Voice frontend for cloud API speech (skips VoiceMem/Torch and GPU).
  --profile full       Install all framework extras, VoiceMem, and local GPU services if nvidia-smi is present (default).
EOF
}

while (($# > 0)); do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --profile)
      if (($# < 2)); then
        echo "Missing value for --profile." >&2
        usage >&2
        exit 2
      fi
      profile="$2"
      shift 2
      ;;
    --profile=*)
      profile="${1#*=}"
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$profile" in
  backend|voice-api|full) ;;
  *)
    echo "Unsupported profile: $profile (expected backend, voice-api, or full)." >&2
    exit 2
    ;;
esac

if ! command -v uv >/dev/null 2>&1; then
  echo "Install uv without system pip using: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi
if ! uv --version | grep -Eq '^uv 0\.(11\.([7-9]|[1-9][0-9]+)|1[2-4]\.[0-9]+)([[:space:]]|$)'; then
  echo "This repository supports uv 0.11.7 through 0.14.x. Install one with: uv self update 0.14.0" >&2
  exit 1
fi
if [[ "$profile" != backend ]]; then
  if ! command -v node >/dev/null 2>&1 || ! node -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 22 || (major === 22 && minor >= 18) ? 0 : 1)'; then
    echo "Node.js 22.18+ is required. Install it with nvm, fnm, or the Node.js Linux binary." >&2
    exit 1
  fi
  if ! command -v npm >/dev/null 2>&1; then
    echo "npm is required with Node.js 22.18+. Install the matching Node.js release." >&2
    exit 1
  fi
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

case "$profile" in
  backend)
    extras=(--extra a2a)
    echo "Installing Interax Work backend and A2A adapter (--profile backend)."
    ;;
  voice-api)
    extras=(--extra voice --extra a2a)
    echo "Installing Interax framework and Voice frontend for API speech (--profile voice-api)."
    ;;
  full)
    extras=(--extra dev --extra voice --extra a2a --extra lecture --extra voice-mem --extra voice-mem-audio)
    echo "Installing Interax framework, voice frontend, and development dependencies."
    ;;
esac

UV_PROJECT_ENVIRONMENT="$root/.venv" uv sync --project "$root" --python "$python_312" --locked "${extras[@]}"

if [[ "$profile" != backend ]]; then
  (cd src/interax_voice/web && npm ci && npm run build)
fi

if [[ ! -e "interax.toml" ]]; then
  if [[ "$profile" == backend && -f "config/presets/backend-a2a.toml" ]]; then
    cp "config/presets/backend-a2a.toml" "interax.toml"
  elif [[ "$profile" == voice-api && -f "config/presets/voice-api-bailian.toml" ]]; then
    cp "config/presets/voice-api-bailian.toml" "interax.toml"
  else
    cp "interax.example.toml" "interax.toml"
  fi
fi

if [[ "$profile" == backend ]]; then
  echo "Backend installation complete. Export the provider key named by api_key_env, then run .venv/bin/python -m a2a_adapters --config interax.toml."
  exit 0
fi

if [[ "$profile" == voice-api ]]; then
  echo "API voice installation complete. Export the provider keys named by api_key_env in interax.toml, then run ./scripts/start-interax.sh."
  exit 0
fi

echo "Installation complete. Configure interax.toml, then run ./scripts/start-interax.sh and ./scripts/start-demo.sh."
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected. Preparing all local ASR, TTS, and VoxTurn services."
  "$root/scripts/install-gpu.sh" all
else
  echo "No NVIDIA GPU detected. Configure ASR, TTS, and VoxTurn endpoints in interax.toml."
fi
