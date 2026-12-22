#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"
gpu="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
python="${OMNI_PYTHON:-$root/.venv-omni/bin/python}"
source "$root/scripts/model-services/omni-serving/models.sh"
ensure_gpu_models tts Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice 0c0e3051f131929182e2c023b9537f8b1c68adfe
source "$root/scripts/model-services/omni-serving/env.sh" "$gpu"
echo "Starting TTS CustomVoice on GPU $gpu; output will be written to this terminal"
export PYTHONUNBUFFERED=1
tts_model_snapshot="$HF_HOME/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-CustomVoice/snapshots/0c0e3051f131929182e2c023b9537f8b1c68adfe"
exec "$python" -m sglang_omni.cli serve \
  --config "$root/src/omni_serving/configs/qwen3_tts_customvoice.yaml" \
  --model-path "$tts_model_snapshot" \
  --host "${OMNI_HOST:-0.0.0.0}" --port "${OMNI_TTS_PORT:-8006}"
