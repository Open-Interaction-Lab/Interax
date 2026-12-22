# Source before starting a model service with its GPU index.
# Any CUDA 12 libcuda (forward-compat, cuInit fails against a 580 driver), cuDNN or runtime on
# LD_LIBRARY_PATH shadows the CUDA 13 libraries the wheels load by rpath, and a CUDA 12
# CUDA_HOME cannot JIT-compile flashinfer kernels. Clear LD_LIBRARY_PATH and use the wheels'
# CUDA 13 toolkit, exposed through a CUDA_HOME of symlinks because the wheel has no lib64/
# and no unversioned libcudart.so.
omni_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
unset VIRTUAL_ENV UV_PROJECT_ENVIRONMENT
omni_python="${OMNI_PYTHON:-$omni_root/.venv-omni/bin/python}"
if [[ ! -x "$omni_python" ]]; then
  echo "GPU environment is missing or not executable: $omni_python; run scripts/install-gpu.sh." >&2
  return 1
fi
export HF_HOME="${HF_HOME:-$omni_root/.checkpoints/huggingface}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
omni_paths="$("$omni_python" -c 'import sys, sysconfig; print(sys.prefix); print(sysconfig.get_path("purelib"))')" || return 1
omni_prefix="${omni_paths%%$'\n'*}"
omni_site_packages="${omni_paths#*$'\n'}"
cu13="$omni_site_packages/nvidia/cu13"
cuda_home="$omni_prefix/cuda-home"
if [[ ! -f "$cu13/lib/libcudart.so.13" ]]; then
  echo "CUDA 13 runtime is missing from $cu13; install the locked omni environment first." >&2
  return 1
fi
if [ ! -e "$cuda_home/lib64/libcudart.so" ]; then
  mkdir -p "$cuda_home/lib64"
  for name in bin include nvvm; do ln -sfn "$cu13/$name" "$cuda_home/$name"; done
  for lib in "$cu13"/lib/*; do ln -sfn "$lib" "$cuda_home/lib64/$(basename "$lib")"; done
  ln -sfn "$cu13/lib/libcudart.so.13" "$cuda_home/lib64/libcudart.so"
fi
unset LD_LIBRARY_PATH
export CUDA_HOME="$cuda_home"
export PATH="$omni_prefix/bin:$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES="${1:-${CUDA_VISIBLE_DEVICES:-0}}"
