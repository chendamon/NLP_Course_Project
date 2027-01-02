#!/usr/bin/env bash
set -euo pipefail
DIR=${PROJECT_ROOT:-.}/experiments/qwen3-lora-sft/opd_m4_without
VLLM_PY=${PROJECT_ROOT:-.}/.venv-vllm/bin/python
SFT_PY=${PROJECT_ROOT:-.}/.venv-sft/bin/python

sed 's|sft_v10_1/dev_eval|opd_m4_without/dev_eval|g' ${PROJECT_ROOT:-.}/experiments/qwen3-lora-sft/sft_v10_1/proxy_v10_1.py > "$DIR/proxy_opd.py"

echo "=== [STAGE 1] On-Policy K=4 Rollouts on GPUs 4,5,6,7 ==="
"$VLLM_PY" -u "$DIR/rollout_opd_dpo.py"

echo "=== [STAGE 2] Strong Teacher Judging (qwen3.8-flash) ==="
"$VLLM_PY" -u "$DIR/judge_opd_dpo.py"

echo "=== [STAGE 3] 4-GPU DDP On-Policy DPO Training ==="
CUDA_VISIBLE_DEVICES=4,5,6,7 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$SFT_PY" -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --master-port=29689 --max-restarts=0 "$DIR/train_opd_dpo.py"

echo "=== [STAGE 4] 4-GPU 630-Task Frozen Dev Screening ==="
"$VLLM_PY" -u "$DIR/eval_dev_opd.py"
echo "=== ALL 4 OPD-DPO STAGES COMPLETE ==="
