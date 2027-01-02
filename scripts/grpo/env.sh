# Source this file from the training environment. Keep local paths outside Git.
export GRPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export GRPO_BASE_MODEL="${GRPO_BASE_MODEL:-$GRPO_ROOT/rl_models/Qwen3-1.7B}"
export TOOLRL_PYTHON="${TOOLRL_PYTHON:-$(command -v python3)}"
export RLLA_RUN="${RLLA_RUN:-$GRPO_ROOT/toolRL/runs/structured_v1}"
export GRPO_CONTROL="${GRPO_CONTROL:-$GRPO_ROOT/rl_training/multiturn_v2/runs/control}"
