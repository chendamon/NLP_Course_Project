#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python3 -m unittest discover -s rl_training/tests
python3 -m unittest discover -s rl_data/rebuild_v3 -p test_reward.py
python3 toolRL/test_reward.py >/dev/null
echo 'ToolRL reward regressions passed'
python3 check_replay.py
