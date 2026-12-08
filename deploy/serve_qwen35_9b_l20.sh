#!/usr/bin/env bash
# Qwen3.5-9B BF16 on one L20, validated by run-L20-20261206T130222Z-ky4aqb00.
set -euo pipefail

checkout=$(cd -- "$(dirname -- "$BASH_SOURCE")/.." && pwd -P)
python_bin=${RSINFER_PYTHON:-"$checkout/.venv/bin/python"}
model=${RSINFER_MODEL:-/models/Qwen3.5-9B}
gpu=${RSINFER_GPU:-2}
port=${RSINFER_PORT:-30000}

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 EMPTY_RUN_DIR [--dry-run|--detach]" >&2
    exit 2
fi
run_dir=$1
shift
run_dir=$(realpath -m -- "$run_dir")
cd "$checkout"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PATH="$(dirname -- "$python_bin"):$PATH"

exec "$python_bin" deploy/rsinfer.py serve "$model" --source "$checkout" \
    --run "$run_dir" --host 127.0.0.1 --control-host 127.0.0.1 \
    --port "$port" --gpu "$gpu" --served-model-name Qwen3.5-9B \
    --dtype bf16 --max-rows 32 --max-context 6144 --mem-fraction 0.8 \
    --cuda-graph auto --timeout 900 \
    --set alloc.radix_cache=true --set 'plan.graph_buckets=[]' \
    --set sched.max_batch=16 --set sched.overlap=true --set sched.token_budget=2048 "$@"
