#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo 'Usage: bash export.sh RUN/checkpoints/global_step_N/actor NEW_HF_DIRECTORY' >&2
  exit 2
fi
[[ -d "$1" ]] || { echo 'Actor checkpoint directory not found' >&2; exit 1; }
[[ ! -e "$2" ]] || { echo 'Target already exists; choose a new directory' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=''
exec "${TOOLRL_PYTHON:-python3}" -m verl.model_merger merge \
  --backend fsdp --local_dir "$1" --target_dir "$2"
