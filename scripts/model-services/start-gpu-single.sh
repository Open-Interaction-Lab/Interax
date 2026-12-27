#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

gpu="${CUDA_VISIBLE_DEVICES:-0}"
with_voxturn=0

usage() {
  cat <<'EOF'
Usage: scripts/model-services/start-gpu-single.sh [gpu_index] [--with-voxturn]

Start local Qwen3-ASR (0.3 static VRAM fraction) and Qwen3-TTS CustomVoice on a single GPU.
Recommended hardware:
  - 24 GB GPU (e.g. RTX 4090 / L4): ASR + TTS CustomVoice (default; set eot="smartturn", barge_in="lexicon")
  - 48-80 GB GPU (e.g. L40 / A800 / A100): add --with-voxturn to run ASR + TTS CustomVoice + VoxTurn on one GPU

Options:
  gpu_index        CUDA device index (default: CUDA_VISIBLE_DEVICES or 0)
  --with-voxturn   Also launch VoxTurn on the same GPU (adds ~4.3 GB VRAM and ~60s CUDA graph warmup)
  --help, -h       Show this help message
EOF
}

gpu_set=0
while (($# > 0)); do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --with-voxturn)
      with_voxturn=1
      shift
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ "$gpu_set" == 1 ]]; then
        echo "Unexpected positional argument: $1" >&2
        usage >&2
        exit 2
      fi
      gpu="$1"
      gpu_set=1
      shift
      ;;
  esac
done

if ! command -v curl >/dev/null 2>&1; then
  echo "Missing command: curl." >&2
  exit 1
fi

asr_port="${OMNI_ASR_PORT:-8000}"
tts_port="${OMNI_TTS_PORT:-8006}"
voxturn_port="${OMNI_VOXTURN_PORT:-8007}"
single_asr_config="${OMNI_ASR_CONFIG:-$root/src/omni_serving/configs/qwen3_asr_single_gpu.yaml}"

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
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

wait_for_health() {
  local pid="$1" url="$2" name="$3" timeout_s="$4"
  local deadline=$((SECONDS + timeout_s))
  until curl -fsS --max-time 2 "$url" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null || ((SECONDS >= deadline)); then
      echo "$name did not become ready at $url within ${timeout_s}s." >&2
      return 1
    fi
    sleep 1
  done
  echo "$name is ready at $url"
}

echo "Starting ASR (single-GPU config) on GPU $gpu..."
OMNI_ASR_CONFIG="$single_asr_config" "$root/scripts/model-services/start-asr.sh" "$gpu" &
asr_pid=$!
service_pids+=("$asr_pid")
wait_for_health "$asr_pid" "http://127.0.0.1:$asr_port/health" "ASR" 180

echo "Starting TTS CustomVoice on GPU $gpu..."
"$root/scripts/model-services/start-tts.sh" "$gpu" &
tts_pid=$!
service_pids+=("$tts_pid")
wait_for_health "$tts_pid" "http://127.0.0.1:$tts_port/health" "TTS CustomVoice" 180

if [[ "$with_voxturn" == 1 ]]; then
  echo "Starting VoxTurn on GPU $gpu (CUDA graph capture takes ~60s)..."
  "$root/scripts/model-services/start-voxturn.sh" "$gpu" &
  vox_pid=$!
  service_pids+=("$vox_pid")
  wait_for_health "$vox_pid" "http://127.0.0.1:$voxturn_port/health" "VoxTurn" 240
fi

echo "Single-GPU model services ready on GPU $gpu: ASR=:$asr_port, TTS=:$tts_port$([[ "$with_voxturn" == 1 ]] && printf ', VoxTurn=:%s' "$voxturn_port")."
if [[ "$with_voxturn" == 0 ]]; then
  echo "Note: VoxTurn is not running; set eot = \"smartturn\" and barge_in = \"lexicon\" under [turn] in interax.toml."
fi
wait
