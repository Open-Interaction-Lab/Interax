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
  printf '8081\n8766\n'
  exit 0
fi
printf '%s %s\n' "$$" "$*" >> "$START_LIVE_LECTURE_LOG"
exec sleep 60
EOF
cat > "$test_dir/bin/curl" <<'EOF'
#!/usr/bin/env bash
count="$(<"$START_LIVE_LECTURE_CURL_COUNT")"
count=$((count + 1))
printf '%s' "$count" > "$START_LIVE_LECTURE_CURL_COUNT"
((count > 4))
EOF
chmod +x "$test_dir/bin/python" "$test_dir/bin/curl"
: > "$test_dir/children"
: > "$test_dir/launches"
printf '0' > "$test_dir/curl-count"
: > "$test_dir/config.toml"

START_LIVE_LECTURE_LOG="$test_dir/launches" \
START_LIVE_LECTURE_CURL_COUNT="$test_dir/curl-count" \
INTERAX_PYTHON="$test_dir/bin/python" \
INTERAX_CONFIG="$test_dir/config.toml" \
PATH="$test_dir/bin:$PATH" \
  "$root/examples/live-lecture/scripts/start.sh" > "$test_dir/output" 2>&1 &
launcher_pid=$!

deadline=$((SECONDS + 10))
until [[ "$(wc -l < "$test_dir/launches")" -eq 4 ]]; do
  if ! kill -0 "$launcher_pid" 2>/dev/null || ((SECONDS >= deadline)); then
    cat "$test_dir/output" >&2
    echo "Live Lecture did not launch all four services." >&2
    exit 1
  fi
  sleep 0.1
done

for service in interax_work.harness interax_live_lecture.backend interax_live_lecture demo/server.py; do
  if ! rg -q -- "$service" "$test_dir/launches"; then
    echo "Live Lecture did not launch $service." >&2
    exit 1
  fi
done
if ! rg -q -- '--voice-backend http://127.0.0.1:8081' "$test_dir/launches"; then
  echo "Live Lecture did not connect the workbench to its Voice material service." >&2
  exit 1
fi
awk '{ print $1 }' "$test_dir/launches" > "$test_dir/children"

kill -TERM "$launcher_pid"
launcher_status=0
wait "$launcher_pid" || launcher_status=$?
launcher_pid=""
if [[ "$launcher_status" -ne 143 ]]; then
  echo "Live Lecture exited with $launcher_status after SIGTERM." >&2
  exit 1
fi

while read -r pid; do
  if kill -0 "$pid" 2>/dev/null; then
    echo "Live Lecture left service process $pid running." >&2
    exit 1
  fi
done < "$test_dir/children"
