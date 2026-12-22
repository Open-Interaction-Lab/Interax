#!/usr/bin/env bash
set -euo pipefail

app_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
project_root="$(cd "$app_root/../.." && pwd)"

echo "Installing the Interax framework and live-lecture dependencies."
"$project_root/scripts/install.sh"
echo "Installing the voice runtime and Live Lecture application package."
uv pip install --python "$project_root/.venv/bin/python" --no-deps -e "$app_root"
echo "Building the Live Lecture voice browser client."
(cd "$app_root/src/interax_live_lecture/web" && npm ci && npm run build)
echo "Live Lecture is installed. Configure the root interax.toml before starting the application."
