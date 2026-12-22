#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
python="${INTERAX_PYTHON:-$root/.venv/bin/python}"
backend="${INTERAX_BACKEND_URL:-http://127.0.0.1:${INTERAX_WORK_PORT:-8765}}"
exec "$python" "$root/demo/server.py" --backend "$backend" "$@"
