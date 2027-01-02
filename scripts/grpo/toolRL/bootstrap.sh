#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REV=8cee13ec0ca72f0461da372a93a6fd8140dbb840
if [[ ! -d "$ROOT/upstream/.git" ]]; then
  git clone https://github.com/qiancheng0/ToolRL.git "$ROOT/upstream"
  git -C "$ROOT/upstream" checkout --detach "$REV"
fi
test "$(git -C "$ROOT/upstream" rev-parse HEAD)" = "$REV" || { echo 'Unexpected upstream revision'; exit 1; }
git -C "$ROOT/upstream" diff --exit-code "$REV" -- dataset verl/utils/reward_score/rlla.py
cmp "$ROOT/upstream/verl/utils/reward_score/rlla.py" "$ROOT/vendor/rlla.py"
echo "Verified ToolRL source: $REV"
