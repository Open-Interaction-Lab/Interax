#!/usr/bin/env bash
set -euo pipefail

app_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
project_root="$(cd "$app_root/../.." && pwd)"
cd "$project_root"

if [[ "${1:-}" == --help ]]; then
  cat <<'EOF'
Usage: examples/live-lecture/scripts/start.sh

Starts the Live Lecture Work backend, A2A backend, Voice frontend, and browser demo.
Configure model endpoints and credentials in the root interax.toml first.
EOF
  exit 0
fi
if (($# > 0)); then
  echo "Usage: examples/live-lecture/scripts/start.sh" >&2
  exit 2
fi

python="${INTERAX_PYTHON:-$project_root/.venv/bin/python}"
if [[ ! -x "$python" ]]; then
  echo "Framework environment missing: run examples/live-lecture/scripts/install.sh first." >&2
  exit 1
fi
if ! command -v curl >/dev/null 2>&1; then
  echo "Missing command: curl." >&2
  exit 1
fi

config="${INTERAX_CONFIG:-$project_root/interax.toml}"
if [[ ! -f "$config" ]]; then
  echo "interax.toml missing; run examples/live-lecture/scripts/install.sh first." >&2
  exit 1
fi
voice_config="${INTERAX_VOICE_CONFIG:-$config}"

host="${INTERAX_HOST:-127.0.0.1}"
check_host="$host"
case "$check_host" in
  0.0.0.0) check_host=127.0.0.1 ;;
  ::) check_host='[::1]' ;;
  *:*) check_host="[$check_host]" ;;
esac
work_port="${INTERAX_PORT:-8765}"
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
demo_host="${INTERAX_DEMO_HOST:-127.0.0.1}"
demo_port="${INTERAX_DEMO_PORT:-8080}"
workspaces="${INTERAX_WORKSPACES:-$app_root/workspaces}"
export INTERAX_BACKEND_URL="${INTERAX_BACKEND_URL:-http://$check_host:$work_port}"

endpoints=(
  "http://$check_host:$work_port/health"
  "http://$check_host:$a2a_port/.well-known/agent-card.json"
  "http://127.0.0.1:$voice_port/"
  "http://127.0.0.1:$demo_port/"
)
for endpoint in "${endpoints[@]}"; do
  if curl -sS --max-time 2 "$endpoint" >/dev/null 2>&1; then
    echo "A service is already responding at $endpoint; stop it before starting Live Lecture." >&2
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

"$python" -m interax_work.harness \
  --config "$config" \
  --skills "$app_root/skills" \
  --workspaces "$workspaces" \
  --host "$host" \
  --port "$work_port" &
work_pid=$!
service_pids+=("$work_pid")
wait_for_service "$work_pid" "http://$check_host:$work_port/health" "Work backend"

a2a_args=(
  --config "$config"
  --skills "$app_root/skills"
  --application live-lecture
  --workspaces "$workspaces"
  --host "$host"
  --port "$a2a_port"
)
if [[ -n "${INTERAX_A2A_PUBLIC_URL:-}" ]]; then
  a2a_args+=(--public-url "$INTERAX_A2A_PUBLIC_URL")
fi
"$python" -m interax_live_lecture.backend "${a2a_args[@]}" &
a2a_pid=$!
service_pids+=("$a2a_pid")
wait_for_service "$a2a_pid" "http://$check_host:$a2a_port/.well-known/agent-card.json" "A2A backend"

voice_args=(--config "$voice_config" --port "$voice_port")
if [[ -n "${INTERAX_VOICE_HOST:-}" ]]; then
  voice_args+=(--host "$INTERAX_VOICE_HOST")
fi
"$python" -m interax_live_lecture "${voice_args[@]}" &
voice_pid=$!
service_pids+=("$voice_pid")
wait_for_service "$voice_pid" "http://127.0.0.1:$voice_port/" "Voice frontend"

"$project_root/scripts/framework/start-demo.sh" \
  --backend "$INTERAX_BACKEND_URL" \
  --voice-backend "http://127.0.0.1:$voice_port" \
  --host "$demo_host" \
  --port "$demo_port" &
demo_pid=$!
service_pids+=("$demo_pid")
wait_for_service "$demo_pid" "http://127.0.0.1:$demo_port/" "Browser demo"

echo "Live Lecture is ready at http://127.0.0.1:$demo_port and http://127.0.0.1:$voice_port."
wait -n "${service_pids[@]}"
echo "A Live Lecture service stopped; shutting down the remaining services." >&2
exit 1
