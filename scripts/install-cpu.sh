#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

skip_memory=0
usage() {
  cat <<'EOF'
Usage: scripts/install-cpu.sh [--skip-memory]

Install the CPU framework and Voice frontend for use with remote or cloud model services.
  --skip-memory  Skip VoiceMem/Torch extras and Hugging Face audio checkpoint downloads.
EOF
}

while (($# > 0)); do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --skip-memory)
      skip_memory=1
      shift
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

for command in node npm uv ffmpeg curl; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "Missing command: $command. Install Python 3.12, Node.js 22.18+, and uv first." >&2
    exit 1
  fi
done
if ! uv --version | grep -Eq '^uv 0\.(11\.([7-9]|[1-9][0-9]+)|1[2-4]\.[0-9]+)([[:space:]]|$)'; then
  echo "This repository supports uv 0.11.7 through 0.14.x. Install one with: uv self update 0.14.0" >&2
  exit 1
fi
if ! node -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 22 || (major === 22 && minor >= 18) ? 0 : 1)'; then
  echo "Node.js 22.18+ is required. Install it with nvm, fnm, or the Node.js Linux binary." >&2
  exit 1
fi
if [[ "$(uname -s)" == Linux ]]; then
  if ! ldconfig -p 2>/dev/null | grep 'libsndfile\.so' >/dev/null; then
    echo "libsndfile is missing. On Debian or Ubuntu, install libsndfile1." >&2
    exit 1
  fi
fi
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
export HF_HOME="${HF_HOME:-$root/.checkpoints/huggingface}"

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
  echo "Creating the CPU Python 3.12 environment at $root/.venv."
  uv venv --clear --python "$python_312" "$root/.venv"
fi
if [[ "$skip_memory" == 1 ]]; then
  extras=(--extra dev --extra voice --extra a2a --extra lecture)
else
  extras=(--extra dev --extra voice --extra a2a --extra lecture --extra voice-mem --extra voice-mem-audio)
fi
UV_PROJECT_ENVIRONMENT="$root/.venv" uv sync --project "$root" --python "$python_312" --locked "${extras[@]}"
if [[ ! -x "$root/.venv/bin/python" ]]; then
  echo "The CPU environment was not created: $root/.venv/bin/python is not executable." >&2
  exit 1
fi
(cd src/interax_voice/web && npm ci && npm run build)
if [[ ! -e "interax.toml" ]]; then
  cp "interax.example.toml" "interax.toml"
fi
config="${INTERAX_CONFIG:-$root/interax.toml}"

if [[ "$skip_memory" == 0 ]]; then
  echo "Downloading VoiceMem and audio checkpoints into $HF_HOME."
  HF_HUB_OFFLINE=0 .venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download, snapshot_download
from voice_mem.audio import SENSEVOICE_REPO, SPEAKER_MODEL, SPEAKER_REPO
from voice_mem.store import E5_ALLOWED_FILES, E5_REPO

snapshot_download(E5_REPO, allow_patterns=E5_ALLOWED_FILES)
print("Downloading VoiceMem audio checkpoints: SenseVoice and 3D-Speaker", flush=True)
for filename in ("model.int8.onnx", "tokens.txt"):
    hf_hub_download(SENSEVOICE_REPO, filename)
hf_hub_download(SPEAKER_REPO, SPEAKER_MODEL)
PY
else
  echo "Skipping VoiceMem extras and checkpoint downloads (--skip-memory)."
fi

echo "Checking the ASR endpoint configured in interax.toml."
.venv/bin/python - "$config" <<'PY'
import os
import subprocess
import sys
from urllib.parse import urlsplit, urlunsplit
from urllib.error import URLError
from urllib.request import Request, urlopen
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

config = tomllib.loads(Path(sys.argv[1]).read_text())
llm = config.get("llm", {})
if llm.get("provider") == "openai_live" and llm.get("use_external_asr") is False:
    print("OpenAI Live provides native transcripts. Skipping external ASR check.")
    raise SystemExit(0)
asr = config["asr"]
if asr.get("provider") == "bailian":
    subprocess.run(
        [sys.executable, "-m", "interax_voice", "--config", sys.argv[1], "--check-asr"],
        check=True,
    )
    raise SystemExit(0)
url = asr.get("health_url")
if not url:
    endpoint = asr.get("base_url") or asr.get("url", "")
    parsed = urlsplit(endpoint)
    scheme = {"ws": "http", "wss": "https"}.get(parsed.scheme, parsed.scheme)
    url = urlunsplit((scheme, parsed.netloc, "/health", "", "")) if parsed.netloc else ""
if not url:
    raise SystemExit("interax.toml [asr] must define health_url or base_url")
headers = {}
if api_key := os.environ.get("INF_API_KEY"):
    headers["Authorization"] = f"Bearer {api_key}"
try:
    with urlopen(Request(url, headers=headers), timeout=10) as response:
        if response.status != 200:
            raise SystemExit(f"ASR health check failed: expected HTTP 200 from {url}")
except (OSError, URLError) as error:
    raise SystemExit(f"ASR health check failed for {url}: {error}") from error
print(f"ASR is reachable: {url}")
PY

cat <<'EOF'
The CPU environment is ready. Next:
  1. Verify endpoints in interax.toml and export the configured API key variables.
  2. Run ./scripts/start-interax.sh to start the Work, A2A, and Voice services.
See docs/README.md for configuration and deployment details.
EOF
