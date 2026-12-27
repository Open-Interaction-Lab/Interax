#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
service="${1:-all}"
case "$service" in
  --help|-h)
    cat <<'EOF'
Usage: scripts/install-gpu.sh [all|asr|tts|voxturn]

Prepare the isolated .venv-omni CUDA 13 environment and pinned model checkpoints.
Requirements: Linux x86_64, NVIDIA driver >= 580 (CUDA 13), uv, ffmpeg, sox, g++, libsndfile.
Environment:
  MODEL_SOURCE=modelscope       Download Qwen checkpoints from ModelScope instead of Hugging Face.
  INTERAX_SKIP_DRIVER_CHECK=1   Bypass the NVIDIA driver >= 580 preflight check.
EOF
    exit 0
    ;;
  all|asr|tts|voxturn) ;;
  *)
    echo "Usage: $0 [all|asr|tts|voxturn]" >&2
    exit 2
    ;;
esac
cd "$root"

if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
  echo "GPU model serving requires Linux x86_64." >&2
  exit 1
fi
for command in uv nvidia-smi ffmpeg sox g++; do
  if ! command -v "$command" >/dev/null 2>&1; then
    echo "Missing command: $command. Install the NVIDIA driver, uv, ffmpeg, sox, and g++ first." >&2
    exit 1
  fi
done
if [[ "${INTERAX_SKIP_DRIVER_CHECK:-0}" != 1 ]]; then
  driver_version="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader -i "${GPU_INDEX:-0}" | head -n 1 | tr -d '[:space:]')"
  driver_major="${driver_version%%.*}"
  if [[ -z "$driver_major" || ! "$driver_major" =~ ^[0-9]+$ || "$driver_major" -lt 580 ]]; then
    echo "Local GPU serving requires NVIDIA driver >= 580 for CUDA 13 (detected: ${driver_version:-unknown})." >&2
    echo "Upgrade the NVIDIA driver, or use a cloud API preset under config/presets/." >&2
    echo "Set INTERAX_SKIP_DRIVER_CHECK=1 to bypass this check." >&2
    exit 1
  fi
fi
if ! ldconfig -p 2>/dev/null | grep 'libsndfile\.so' >/dev/null; then
  echo "libsndfile is missing. On Debian or Ubuntu, install libsndfile1." >&2
  exit 1
fi

unset VIRTUAL_ENV
unset UV_PROJECT_ENVIRONMENT
export HF_HOME="${HF_HOME:-$root/.checkpoints/huggingface}"
export HF_HUB_OFFLINE=0
model_source="${MODEL_SOURCE:-huggingface}"
source "$root/scripts/model-services/omni-serving/models.sh"
find_python_312() {
  (cd /tmp && env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv python find 3.12 2>/dev/null)
}
if ! python_312="$(find_python_312)"; then
  echo "Python 3.12 was not found; installing it with uv." >&2
  (cd /tmp && env -u UV_PROJECT_ENVIRONMENT -u VIRTUAL_ENV uv python install 3.12)
  python_312="$(find_python_312)"
fi
if [[ ! -x "$root/.venv-omni/bin/python" ]]; then
  echo "The GPU Python environment is missing or invalid; recreating $root/.venv-omni." >&2
  uv venv --clear --python "$python_312" "$root/.venv-omni"
fi
omni_lock="$root/src/omni_serving/uv.lock"
lock_backup="$(mktemp)"
cp "$omni_lock" "$lock_backup"
restore_lock() {
  cp "$lock_backup" "$omni_lock"
  rm -f "$lock_backup"
}
trap restore_lock EXIT
UV_PROJECT_ENVIRONMENT="$root/.venv-omni" uv sync --project "$root/src/omni_serving" --python "$python_312"
if [[ ! -x "$root/.venv-omni/bin/python" ]]; then
  echo "The GPU environment was not created: $root/.venv-omni/bin/python is not executable." >&2
  exit 1
fi

modelscope="$root/.venv-omni/bin/modelscope"
python="$root/.venv-omni/bin/python"
cache_root="$root/.checkpoints/modelscope"
hub_root="$HF_HOME/hub"
downloaded_from_modelscope=0

map_modelscope_snapshot() {
  local repo="$1" revision="$2" folder="$3" repo_key hub_repo
  repo_key="${repo//\//--}"
  hub_repo="$hub_root/models--$repo_key"
  mkdir -p "$hub_repo/snapshots" "$hub_repo/refs"
  ln -sfn "$cache_root/$folder" "$hub_repo/snapshots/$revision"
  set_huggingface_main_revision "$repo" "$revision"
}

download_model() {
  local repo="$1" modelscope_revision="$2" huggingface_revision="$3" folder="$4"
  local target="$cache_root/$folder"
  downloaded_from_modelscope=0
  mkdir -p "$cache_root"
  echo "Downloading model checkpoint $repo@$huggingface_revision into $cache_root/$folder."
  if [[ "$model_source" == modelscope ]] && "$modelscope" download \
    --repo-type model --revision "$modelscope_revision" --local-dir "$target" "$repo"; then
    map_modelscope_snapshot "$repo" "$huggingface_revision" "$folder"
    downloaded_from_modelscope=1
    return
  fi
  echo "Downloading $repo@$huggingface_revision from the configured Hugging Face endpoint." >&2
  HF_HOME="$HF_HOME" "$python" -c \
    'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2])' \
    "$repo" "$huggingface_revision"
  set_huggingface_main_revision "$repo" "$huggingface_revision"
}

if [[ "$service" == all || "$service" == asr ]]; then
  download_model Qwen/Qwen3-ASR-1.7B d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec 7278e1e70fe206f11671096ffdd38061171dd6e5 Qwen3-ASR-1.7B
fi
if [[ "$service" == all || "$service" == tts ]]; then
  download_model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice 54dfa57e196341bfa4994c97ad1f0f874964eeab 0c0e3051f131929182e2c023b9537f8b1c68adfe Qwen3-TTS-12Hz-1.7B-CustomVoice
fi
if [[ "$service" == all || "$service" == voxturn ]]; then
  download_model Qwen/Qwen3-ASR-0.6B-hf c4650525d0d40f32f1517abe624a89be04386bef 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c Qwen3-ASR-0.6B-hf
  if [[ "$downloaded_from_modelscope" == 1 ]]; then
    map_modelscope_snapshot Qwen/Qwen3-ASR-0.6B-hf 7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c Qwen3-ASR-0.6B-hf
  else
    HF_HOME="$HF_HOME" "$python" -c \
      'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3-ASR-0.6B-hf", revision="7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c")'
  fi
  HF_HOME="$HF_HOME" "$python" -c \
    'from huggingface_hub import snapshot_download; snapshot_download("AustinXiao/voxturn", revision="fe3d4a319c4e74279544188bd0e8292325852dbc")'
fi

compute_cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "${GPU_INDEX:-0}" | head -n 1 | tr -d '[:space:]')"
if [[ "$compute_cap" == 8.9 ]]; then
  "$python" -c 'from pathlib import Path; p=Path(".venv-omni/lib/python3.12/site-packages/sglang_omni/utils/predictor_layers.py"); s=p.read_text(); old="NUM_STAGES = 3"; new="NUM_STAGES = 2"; p.write_text(s.replace(old, new) if old in s else s)'
fi

for installed_service in asr tts voxturn; do
  if [[ "$service" == all || "$service" == "$installed_service" ]]; then
    touch "$HF_HOME/.interax-$installed_service-ready"
  fi
done

cat <<EOF
GPU environment is ready: $root/.venv-omni
Model checkpoints: $HF_HOME and $cache_root
Start each service on its assigned GPU:
  scripts/start-asr.sh 0
  scripts/start-tts.sh 1
  scripts/start-voxturn.sh 2
For remote deployment, set OMNI_HOST to a trusted private-network address. Configure ports with OMNI_ASR_PORT, OMNI_TTS_PORT, and OMNI_VOXTURN_PORT.
EOF
