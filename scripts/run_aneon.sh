#!/bin/sh
# Launch the tested single-session Qwen3.5-4B HTTP runtime with external caches.
set -eu

repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
project_dir=$(CDPATH= cd -- "$repo_dir/.." && pwd -P)
model_dir=${ANEON_MODEL_DIR:-$project_dir/models/Qwen3.5-4B}
data_dir=${ANEON_DATA_DIR:-$project_dir/cache}
port=${ANEON_PORT:-8088}
context=${ANEON_CONTEXT_TOKENS:-6144}

if [ -n "${ANEON_REQUIRED_VOLUME:-}" ]; then
  if [ ! -d "$ANEON_REQUIRED_VOLUME" ] ||
     [ "$(stat -f %d "$ANEON_REQUIRED_VOLUME")" = "$(stat -f %d /)" ]; then
    echo "ANEon Engine: required external volume is not mounted" >&2
    exit 2
  fi
fi

if [ ! -d "$model_dir" ] || [ ! -f "$model_dir/config.json" ]; then
  echo "ANEon Engine: model directory is unavailable: $model_dir" >&2
  exit 2
fi
if [ ! -d "$repo_dir" ] || [ ! -x "$repo_dir/build/aneon" ]; then
  echo "ANEon Engine: build/aneon is unavailable" >&2
  exit 2
fi

mkdir -p "$data_dir/ane" "$data_dir/tmp" "$data_dir/huggingface"
export ANE_INT8=${ANE_INT8:-1}
export ANE_USE_DIRECT_EVAL=0
export ANE_PREFILL_BATCH=${ANE_PREFILL_BATCH:-16}
export ANE_EXPLICIT_SESSIONS_ONLY=1
export ANE_KV_CACHE_TOKENS=$context
export ANE_CACHE_DIR=$data_dir/ane
export TMPDIR=$data_dir/tmp
export HF_HOME=$data_dir/huggingface
export XDG_CACHE_HOME=$data_dir

set -- "$repo_dir/build/aneon" http --model "$model_dir" \
  --sessions 1 --port "$port" --verbose
if [ "${ANEON_LOG_TO_FILE:-0}" = 1 ]; then
  umask 077
  mkdir -p "$data_dir/logs"
  find "$data_dir/logs" -type f -name 'aneon-*.log' -mtime +14 -delete
  log_file="$data_dir/logs/aneon-$(date +%Y%m%d-%H%M%S).log"
  exec "$@" >> "$log_file" 2>&1
fi
exec "$@"
