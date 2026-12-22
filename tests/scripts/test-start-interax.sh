#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
test_dir="$(mktemp -d)"
launcher_pid=""
cleanup() {
  if [[ -n "$launcher_pid" ]]; then
    kill "$launcher_pid" 2>/dev/null || true
    wait "$launcher_pid" 2>/dev/null || true
  fi
  if [[ -f "$test_dir/children" ]]; then
    while read -r pid; do
      kill "$pid" 2>/dev/null || true
    done < "$test_dir/children"
  fi
  rm -r "$test_dir"
}
trap cleanup EXIT

mkdir -p "$test_dir/bin"
cat > "$test_dir/bin/python" <<'EOF'
#!/usr/bin/env bash
if [[ "${1:-}" == - ]]; then
  printf '%s' "$START_INTERAX_CONFIG_PORTS"
  exit 0
fi
printf '%s %s\n' "$$" "$*" >> "$START_INTERAX_LOG"
exec sleep 60
EOF
cat > "$test_dir/bin/curl" <<'EOF'
#!/usr/bin/env bash
count="$(<"$START_INTERAX_CURL_COUNT")"
count=$((count + 1))
printf '%s' "$count" > "$START_INTERAX_CURL_COUNT"
((count > 3))
EOF
chmod +x "$test_dir/bin/python" "$test_dir/bin/curl"
: > "$test_dir/children"
: > "$test_dir/launches"
printf '0' > "$test_dir/curl-count"
: > "$test_dir/config.toml"
: > "$test_dir/voice-config.toml"

START_INTERAX_LOG="$test_dir/launches" \
START_INTERAX_CURL_COUNT="$test_dir/curl-count" \
START_INTERAX_CONFIG_PORTS=$'18082\n18766' \
INTERAX_PYTHON="$test_dir/bin/python" \
INTERAX_CONFIG="$test_dir/config.toml" \
INTERAX_VOICE_CONFIG="$test_dir/voice-config.toml" \
PATH="$test_dir/bin:$PATH" \
  "$root/scripts/start-interax.sh" > "$test_dir/output" 2>&1 &
launcher_pid=$!

deadline=$((SECONDS + 10))
until [[ "$(wc -l < "$test_dir/launches")" -eq 3 ]]; do
  if ! kill -0 "$launcher_pid" 2>/dev/null || ((SECONDS >= deadline)); then
    cat "$test_dir/output" >&2
    echo "start-interax did not launch all three services." >&2
    exit 1
  fi
  sleep 0.1
done

for service in interax_work.harness a2a_adapters interax_voice; do
  if ! rg -q -- "-m $service" "$test_dir/launches"; then
    echo "start-interax did not launch $service." >&2
    exit 1
  fi
done
if ! rg -q -- 'interax_voice --config .*voice-config.toml --port 18082' "$test_dir/launches"; then
  echo "start-interax ignored INTERAX_VOICE_CONFIG." >&2
  exit 1
fi
awk '{ print $1 }' "$test_dir/launches" > "$test_dir/children"

kill -TERM "$launcher_pid"
launcher_status=0
wait "$launcher_pid" || launcher_status=$?
launcher_pid=""
if [[ "$launcher_status" -ne 143 ]]; then
  echo "start-interax exited with $launcher_status after SIGTERM." >&2
  exit 1
fi

while read -r pid; do
  if kill -0 "$pid" 2>/dev/null; then
    echo "start-interax left service process $pid running." >&2
    exit 1
  fi
done < "$test_dir/children"
