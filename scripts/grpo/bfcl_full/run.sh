#!/usr/bin/env bash
set -euo pipefail
exec "${BFCL_BIN:?Set BFCL_BIN}/python" "$(dirname "$0")/run_compare.py" "$@"
