#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${TOOLRL_PYTHON:-python3}" "$ROOT/launch.py" "$@"
