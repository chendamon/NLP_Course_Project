#!/usr/bin/env bash
set -euo pipefail
TASK_DIR=${GRPO_ROOT:?Source env.sh}/rl_training
TASK_PYTHON="${TOOLRL_PYTHON:-python3}"
export TOOLRL_VERL_CONFIG="$("$TASK_PYTHON" -c 'import verl, pathlib; print(pathlib.Path(verl.__file__).parent / "trainer/config")')"
mkdir -p "$TASK_DIR/checks"
"$TASK_PYTHON" -m unittest discover -s "$TASK_DIR/tests" -v > "$TASK_DIR/checks/unit_tests.log" 2>&1
for config in tool_grpo tool_grpo_smoke; do
  "$TASK_PYTHON" -m verl.trainer.main_ppo \
    --config-path "$TASK_DIR/config" --config-name "$config" \
    --cfg job --resolve > "$TASK_DIR/checks/${config}_resolved.yaml"
done
"$TASK_PYTHON" "$TASK_DIR/validate_setup.py" > "$TASK_DIR/checks/integration.log" 2>&1
cat "$TASK_DIR/checks/validation.json"
