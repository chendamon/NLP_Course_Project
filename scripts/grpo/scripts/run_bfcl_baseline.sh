#!/usr/bin/env bash
set -euo pipefail
export PATH="${BFCL_BIN:?Set BFCL_BIN}:$PATH"
export CUDA_VISIBLE_DEVICES="${BFCL_GPU:-1}"
export BFCL_PROJECT_ROOT=${GRPO_ROOT:?Source env.sh}/bfcl_runs/qwen3_1_7b_baseline
mkdir -p "$BFCL_PROJECT_ROOT/logs"
exec 9>"$BFCL_PROJECT_ROOT/run.lock"
flock -n 9 || { echo 'This baseline run is already active.'; exit 1; }
export LOCAL_SERVER_ENDPOINT=127.0.0.1
export LOCAL_SERVER_PORT=1053
# These categories use only local weights and local model inference.
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
export NO_PROXY=localhost,127.0.0.1
export no_proxy="$NO_PROXY"
export PYTHONUNBUFFERED=1
date -u +'%Y-%m-%dT%H:%M:%SZ' > "$BFCL_PROJECT_ROOT/started_at.txt"
echo running > "$BFCL_PROJECT_ROOT/status.txt"
trap 'code=$?; echo "exit_code=$code" > "$BFCL_PROJECT_ROOT/status.txt"' EXIT
cd "${GRPO_ROOT:?Source env.sh}/gorilla/berkeley-function-call-leaderboard"
git rev-parse HEAD > "$BFCL_PROJECT_ROOT/bfcl_commit.txt"
python -m pip freeze > "$BFCL_PROJECT_ROOT/environment.txt"
bfcl generate \
  --model Qwen/Qwen3-1.7B-FC \
  --local-model-path "${GRPO_BASE_MODEL:?Set GRPO_BASE_MODEL}" \
  --backend vllm --num-gpus 1 --gpu-memory-utilization 0.8 \
  --num-threads 1 --temperature 0.001 \
  --test-category simple_python,multiple,irrelevance --include-input-log
bfcl evaluate --model Qwen/Qwen3-1.7B-FC \
  --test-category simple_python,multiple,irrelevance
