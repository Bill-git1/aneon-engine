#!/bin/sh
set -eu

repo_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd -P)
project_dir=$(CDPATH= cd -- "$repo_dir/.." && pwd -P)
model_dir="$project_dir/models/Qwen3.5-4B"

mkdir -p "$project_dir/cache/ane" "$project_dir/cache/tmp" "$project_dir/cache/huggingface"
export ANE_INT8="${ANE_INT8:-1}"
export ANE_USE_DIRECT_EVAL=0
export ANE_PREFILL_BATCH="${ANE_PREFILL_BATCH:-16}"
export ANE_CACHE_DIR="$project_dir/cache/ane"
export TMPDIR="$project_dir/cache/tmp"
export HF_HOME="$project_dir/cache/huggingface"
export XDG_CACHE_HOME="$project_dir/cache"

if [ "${ANE_MODE:-generate}" = "serve" ]; then
  export ANE_EXPLICIT_SESSIONS_ONLY=1
  exec "$repo_dir/build/ane.cpp" serve \
    --model "$model_dir" --sessions 1 --port "${ANE_PORT:-8088}" \
    --temp 0 --top-k 1 --top-p 1 \
    --presence-penalty 0 --repeat-penalty 1 --verbose
fi

if [ "${ANE_MODE:-generate}" = "http" ]; then
  export ANE_EXPLICIT_SESSIONS_ONLY=1
  export ANE_KV_CACHE_TOKENS="${ANE_KV_CACHE_TOKENS:-8192}"
  exec "$repo_dir/build/ane.cpp" http \
    --model "$model_dir" --sessions 1 --port "${ANE_PORT:-8088}" \
    --verbose
fi

exec "$repo_dir/build/ane.cpp" generate \
  --model "$model_dir" \
  --prompt "${1:-Reply with one sentence: What is the capital of France?}" \
  --max-tokens "${2:-48}" \
  --temp 0 --top-k 1 --top-p 1 \
  --presence-penalty 0 --repeat-penalty 1 --verbose
