#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

if [[ "${1:-}" == --help ]]; then
  cat <<'EOF'
Usage: scripts/framework/start-interax.sh

Starts the Work backend, A2A adapter, and Voice frontend. Configure service URLs and
credentials in interax.toml. Set INTERAX_CONFIG to use another configuration file.
EOF
  exit 0
fi
if (($# > 0)); then
  echo "Usage: scripts/framework/start-interax.sh" >&2
  exit 2
fi

python="${INTERAX_PYTHON:-$root/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
  echo "Framework environment missing: run ./scripts/install.sh first." >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "Missing command: curl." >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1; then
  echo "Warning: node not found in PATH; demo/animation JS smoke checks will be skipped." >&2
fi

config="${INTERAX_CONFIG:-$root/interax.toml}"
if [[ ! -f "$config" ]]; then
  echo "interax.toml missing; run ./scripts/install.sh to create it." >&2
  exit 1
fi
voice_config="${INTERAX_VOICE_CONFIG:-$config}"

work_port="${INTERAX_WORK_PORT:-8765}"
workspaces="${INTERAX_WORKSPACES:-$root/workspaces}"
config_ports="$("$python" - "$config" "$voice_config" <<'PY'
import sys
from urllib.parse import urlsplit

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

with open(sys.argv[1], "rb") as backend_file:
    backend_config = tomllib.load(backend_file)
with open(sys.argv[2], "rb") as voice_file:
    voice_config = tomllib.load(voice_file)
agent_url = backend_config.get("a2a", {}).get("agents", {}).get("interax", {}).get(
    "url", "http://127.0.0.1:8766"
)
parsed_url = urlsplit(agent_url)
default_a2a_port = 443 if parsed_url.scheme == "https" else 80 if parsed_url.scheme == "http" else 8766
print(voice_config.get("server", {}).get("port", 8081))
print(parsed_url.port or default_a2a_port)
PY
)"
voice_config_port="${config_ports%%$'\n'*}"
a2a_port="${config_ports#*$'\n'}"
voice_port="${INTERAX_VOICE_PORT:-${INTERAX_VOICE_SERVER_PORT:-$voice_config_port}}"
work_health="http://127.0.0.1:$work_port/health"
a2a_card="http://127.0.0.1:$a2a_port/.well-known/agent-card.json"
voice_home="http://127.0.0.1:$voice_port/"

for endpoint in "$work_health" "$a2a_card" "$voice_home"; do
  if curl -sS --max-time 2 "$endpoint" >/dev/null 2>&1; then
    echo "A service is already responding at $endpoint; stop it before starting Interax." >&2
    exit 1
  fi
done

service_pids=()
cleanup() {
  local pid
  for pid in "${service_pids[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in "${service_pids[@]}"; do
    wait "$pid" 2>/dev/null || true
  done
}
wait_for_service() {
  local pid="$1"
  local endpoint="$2"
  local name="$3"
  local deadline=$((SECONDS + 90))
  until curl -fsS --max-time 2 "$endpoint" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null || ((SECONDS >= deadline)); then
      echo "$name did not become ready at $endpoint." >&2
      return 1
    fi
    sleep 1
  done
  echo "$name is ready at $endpoint"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$python" -m interax_work.harness --config "$config" --workspaces "$workspaces" --port "$work_port" &
work_pid=$!
service_pids+=("$work_pid")
wait_for_service "$work_pid" "$work_health" "Work backend"

"$python" -m a2a_adapters --config "$config" --workspaces "$workspaces" --port "$a2a_port" &
a2a_pid=$!
service_pids+=("$a2a_pid")
wait_for_service "$a2a_pid" "$a2a_card" "A2A adapter"

voice_args=(--config "$voice_config" --port "$voice_port")
if [[ -n "${INTERAX_VOICE_HOST:-}" ]]; then
  voice_args+=(--host "$INTERAX_VOICE_HOST")
fi
"$python" -m interax_voice "${voice_args[@]}" &
voice_pid=$!
service_pids+=("$voice_pid")
wait_for_service "$voice_pid" "$voice_home" "Voice frontend"

echo "Interax services are ready. Voice frontend: $voice_home"
echo "Start the Work browser with ./scripts/framework/start-demo.sh."
wait -n "${service_pids[@]}"
echo "An Interax service stopped; shutting down the remaining services." >&2
exit 1
