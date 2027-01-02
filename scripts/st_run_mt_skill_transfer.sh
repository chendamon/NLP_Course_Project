#!/usr/bin/env bash
set -euo pipefail
# End-to-end 1-round Multi-Turn Skill-Transfer pipeline:
#   Strong = qwen3.8-flash (DashScope)  -->  Weak = m4 (local vLLM)
#   Dataset = SkillOpt BFCL v4 Multi-Turn split (train_40 + val_32, zero cross-split leakage)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
ST_DIR="${ST_DIR:-$PROJECT_ROOT/Skill-Transfer}"
BFCL_PY="${BFCL_PY:-$PROJECT_ROOT/.venv-bfcl/bin/python}"
ST_PY="${ST_PY:-$PROJECT_ROOT/.venv-skill/bin/python}"
OUT_DIR="${1:-$ST_DIR/runs/mt_round1}"
STRONG_MODEL="${STRONG_MODEL:-qwen3.8-flash}"
WEAK_MODEL="${WEAK_MODEL:-m4}"
STRONG_URL="${STRONG_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
WEAK_URL="${WEAK_URL:-http://127.0.0.1:18960/v1}"
API_KEY_FILE="${API_KEY_FILE:?Please set API_KEY_FILE to your DashScope API key file path}"
SKILL_BASELINE="${SKILL_BASELINE:-$SCRIPT_DIR/mt_tooluse_baseline_SKILL.md}"

PREP_SCRIPT="$SCRIPT_DIR/st_prepare_bfcl_mt_subset.py"
ROLLOUT_SCRIPT="$SCRIPT_DIR/st_run_bfcl_mt_rollout.py"

mkdir -p "$OUT_DIR"

echo "=== [1/6] Prepare balanced train_40 (10/cat) & val_32 (8/cat) ==="
"$BFCL_PY" -u "$PREP_SCRIPT" --split train --per-cat 10 --out-dir "$OUT_DIR/train_40"
"$BFCL_PY" -u "$PREP_SCRIPT" --split val   --per-cat 8  --out-dir "$OUT_DIR/val_32"

echo "=== [2/6] Rollout Strong ($STRONG_MODEL) on train_40 ==="
"$BFCL_PY" -u "$ROLLOUT_SCRIPT" \
  --tasks-json "$OUT_DIR/train_40/tasks.json" \
  --skill-md "$SKILL_BASELINE" \
  --role strong --model "$STRONG_MODEL" \
  --base-url "$STRONG_URL" --api-key-file "$API_KEY_FILE" \
  --out-dir "$OUT_DIR/train_40" --threads 8

echo "=== [3/6] Rollout Weak ($WEAK_MODEL) on train_40 ==="
"$BFCL_PY" -u "$ROLLOUT_SCRIPT" \
  --tasks-json "$OUT_DIR/train_40/tasks.json" \
  --skill-md "$SKILL_BASELINE" \
  --role weak --model "$WEAK_MODEL" \
  --base-url "$WEAK_URL" --api-key EMPTY \
  --out-dir "$OUT_DIR/train_40" --threads 8

echo "=== [4/6] Abstract Strong vs Weak trajectories on transferable cases ==="
"$ST_PY" -u - "$OUT_DIR/train_40" "$ST_DIR" "$STRONG_MODEL" "$WEAK_MODEL" <<'PYEOF'
import json, subprocess, sys
from pathlib import Path

tdir = Path(sys.argv[1])
st_dir = Path(sys.argv[2])
strong_m, weak_m = sys.argv[3], sys.argv[4]
s_eval = json.loads((tdir / "strong_eval.json").read_text())
w_eval = json.loads((tdir / "weak_eval.json").read_text())
transfer_ids = sorted(set(s_eval["passed_ids"]) & set(w_eval["failed_ids"]))
print(f"Transferable cases: {len(transfer_ids)} -> {transfer_ids}", flush=True)
(tdir / "transfer_ids.json").write_text(json.dumps(transfer_ids, indent=2) + "\n")

for tid in transfer_ids:
    cdir = tdir / "cases" / tid
    subprocess.run([
        sys.executable, str(st_dir / "skill_transfer/run_abstractor.py"),
        "--strong", str(cdir / "strong_trajectory.json"),
        "--weak", str(cdir / "weak_trajectory.json"),
        "--task", str(cdir / "INSTRUCTION.md"),
        "--out", str(cdir / "structures"),
        "--model", strong_m,
        "--strong-id", strong_m,
        "--weak-id", weak_m,
        "--joint",
    ], check=True)
PYEOF

echo "=== [5/6] Run Gap Diagnoser + Skill Patcher ($STRONG_MODEL) ==="
rm -rf "$OUT_DIR/skill_work"
mkdir -p "$OUT_DIR/skill_work/mt-tooluse" "$OUT_DIR/diagnoser" "$OUT_DIR/patcher"
cp "$SKILL_BASELINE" "$OUT_DIR/skill_work/mt-tooluse/SKILL.md"

"$ST_PY" -u "$ST_DIR/skill_transfer/run_gap_diagnoser.py" \
  --cases-dir "$OUT_DIR/train_40/cases" \
  --skill-dir "$OUT_DIR/skill_work" \
  --skill-names mt-tooluse \
  --meta-skills-dir "$ST_DIR/skills/meta_brainstorming" \
  --log-dir "$OUT_DIR/diagnoser" \
  --trajectory-format json \
  --model "$STRONG_MODEL"

"$ST_PY" -u "$ST_DIR/skill_transfer/run_skill_patcher.py" \
  --gap-report-path "$OUT_DIR/diagnoser/gap_report.json" \
  --cases-dir "$OUT_DIR/train_40/cases" \
  --skill-dir "$OUT_DIR/skill_work" \
  --skill-names mt-tooluse \
  --meta-skills-dir "$ST_DIR/skills/meta_skill_creator" \
  --log-dir "$OUT_DIR/patcher" \
  --trajectory-format json \
  --model "$STRONG_MODEL"

echo "=== [6/6] Validate Baseline vs Patched SKILL.md on val_32 (Weak=$WEAK_MODEL) ==="
"$BFCL_PY" -u "$ROLLOUT_SCRIPT" \
  --tasks-json "$OUT_DIR/val_32/tasks.json" \
  --skill-md "$SKILL_BASELINE" \
  --role weak --model "$WEAK_MODEL" \
  --base-url "$WEAK_URL" --api-key EMPTY \
  --out-dir "$OUT_DIR/val_32_baseline" --threads 8

"$BFCL_PY" -u "$ROLLOUT_SCRIPT" \
  --tasks-json "$OUT_DIR/val_32/tasks.json" \
  --skill-md "$OUT_DIR/skill_work/mt-tooluse/SKILL.md" \
  --role weak --model "$WEAK_MODEL" \
  --base-url "$WEAK_URL" --api-key EMPTY \
  --out-dir "$OUT_DIR/val_32_patched" --threads 8

echo "=== ROUND 1 MULTI-TURN SKILL TRANSFER COMPLETE ==="
