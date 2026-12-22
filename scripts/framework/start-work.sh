#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
python="${INTERAX_PYTHON:-$root/.venv/bin/python}"
exec "$python" -m interax_work.harness "$@"
