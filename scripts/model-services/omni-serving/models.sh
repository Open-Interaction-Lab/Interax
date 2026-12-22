ensure_gpu_models() {
  local service="$1"
  shift
  local repo revision repo_key snapshot_root snapshot_path missing=0
  export HF_HOME="${HF_HOME:-$root/.checkpoints/huggingface}"

  while (($#)); do
    repo="$1"
    revision="$2"
    shift 2
    repo_key="${repo//\//--}"
    snapshot_root="$HF_HOME/hub/models--$repo_key/snapshots"
    snapshot_path="$snapshot_root/$revision"
    if [[ ! -d "$snapshot_path" ]]; then
      missing=1
    else
      set_huggingface_main_revision "$repo" "$revision"
    fi
  done

  if [[ ! -f "$HF_HOME/.interax-$service-ready" ]]; then
    missing=1
  fi

  if [[ "$missing" == 1 ]]; then
    echo "A required model checkpoint is missing; downloading $service checkpoints."
    "$root/scripts/install-gpu.sh" "$service"
  fi
}

set_huggingface_main_revision() {
  local repo="$1" revision="$2" repo_key refs_dir
  repo_key="${repo//\//--}"
  refs_dir="$HF_HOME/hub/models--$repo_key/refs"
  mkdir -p "$refs_dir"
  printf '%s\n' "$revision" > "$refs_dir/main"
}
