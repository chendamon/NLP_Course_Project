#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${TOOLRL_PYTHON:-python3}" "$here/run_v4.py" "$@"
