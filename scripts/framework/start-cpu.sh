#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
export HF_HOME="${HF_HOME:-$root/.checkpoints/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
python="${INTERAX_PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
  echo "CPU environment missing: run ./scripts/install-cpu.sh first" >&2
  exit 1
fi
config="${INTERAX_CONFIG:-$root/interax.toml}"
if [[ ! -f "$config" ]]; then
  echo "interax.toml missing; copy interax.example.toml and configure service URLs" >&2
  exit 1
fi

adapter_pid=""
voice_pid=""
cleanup() {
  for pid in "$voice_pid" "$adapter_pid"; do
    if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
  done
  wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ "${START_A2A_ADAPTER:-1}" == 1 ]]; then
  a2a_port="$("$python" - "$config" <<'PY'
import sys
import tomllib
from urllib.parse import urlsplit

with open(sys.argv[1], "rb") as stream:
    data = tomllib.load(stream)
agent_url = data.get("a2a", {}).get("agents", {}).get("interax", {}).get(
    "url", "http://127.0.0.1:8766"
)
parsed = urlsplit(agent_url)
default_port = 443 if parsed.scheme == "https" else 80 if parsed.scheme == "http" else 8766
print(parsed.port or default_port)
PY
)"
  adapter_card="http://127.0.0.1:$a2a_port/.well-known/agent-card.json"
  if curl -fsS --max-time 2 "$adapter_card" >/dev/null 2>&1; then
    echo "Port $a2a_port already serves an Agent Card; stop the existing adapter or set START_A2A_ADAPTER=0." >&2
    exit 1
  fi
  "$python" -m a2a_adapters --config "$config" --port "$a2a_port" &
  adapter_pid=$!
  deadline=$((SECONDS + 90))
  until curl -fsS --max-time 2 "$adapter_card" >/dev/null 2>&1; do
    if ! kill -0 "$adapter_pid" 2>/dev/null || (( SECONDS >= deadline )); then
      echo "Local A2A Adapter failed to become ready on port $a2a_port; check its startup log." >&2
      exit 1
    fi
    sleep 1
  done
  echo "Local A2A Adapter is ready on port $a2a_port (pid $adapter_pid)"
else
  exec "$python" -m interax_voice --config "$config"
fi
"$python" -m interax_voice --config "$config" &
voice_pid=$!
if wait -n "$adapter_pid" "$voice_pid"; then
  echo "A local Interax service stopped; shutting down the other service." >&2
fi
