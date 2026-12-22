#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_312="$(cd /tmp && env UV_PROJECT_ENVIRONMENT="$root/.venv" VIRTUAL_ENV="$root/.venv" bash -c 'unset UV_PROJECT_ENVIRONMENT VIRTUAL_ENV; uv python find 3.12')"
if [[ ! -x "$python_312" ]]; then
  echo "Python discovery returned a non-executable interpreter: $python_312" >&2
  exit 1
fi
if [[ "$python_312" == "$root/.venv/"* || "$python_312" == "$root/.venv-omni/"* ]]; then
  echo "Python discovery incorrectly selected a project environment: $python_312" >&2
  exit 1
fi
printf 'Isolated Python discovery passed: %s\n' "$python_312"
