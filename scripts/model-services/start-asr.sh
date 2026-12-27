#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
gpu="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
python="${OMNI_PYTHON:-$root/.venv-omni/bin/python}"
source "$root/scripts/model-services/omni-serving/models.sh"
ensure_gpu_models asr Qwen/Qwen3-ASR-1.7B 7278e1e70fe206f11671096ffdd38061171dd6e5
source "$root/scripts/model-services/omni-serving/env.sh" "$gpu"
echo "Starting ASR on GPU $gpu; output will be written to this terminal"
export PYTHONUNBUFFERED=1
asr_config="${OMNI_ASR_CONFIG:-$root/src/omni_serving/configs/qwen3_asr.yaml}"
"$python" "$root/src/omni_serving/asr.py" serve --config "$asr_config" \
  --enable-realtime --host 127.0.0.1 --port "${OMNI_ASR_BACKEND_PORT:-8002}" &
asr_pid=$!
cleanup() {
  kill "$asr_pid" 2>/dev/null || true
  wait "$asr_pid" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
"$python" "$root/src/omni_serving/asr_sse.py"
