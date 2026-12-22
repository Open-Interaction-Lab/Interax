#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
gpu="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
python="${OMNI_PYTHON:-$root/.venv-omni/bin/python}"
source "$root/scripts/model-services/omni-serving/models.sh"
ensure_gpu_models voxturn \
  Qwen/Qwen3-ASR-0.6B-hf 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c \
  AustinXiao/voxturn fe3d4a319c4e74279544188bd0e8292325852dbc
source "$root/scripts/model-services/omni-serving/env.sh" "$gpu"
echo "Starting VoxTurn on GPU $gpu; output will be written to this terminal"
export PYTHONUNBUFFERED=1
HF_HUB_OFFLINE=1 exec "$python" "$root/src/omni_serving/voxturn_server.py" \
  --host "${OMNI_HOST:-0.0.0.0}" --port "${OMNI_VOXTURN_PORT:-8007}"
