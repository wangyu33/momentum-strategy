#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export MPLCONFIGDIR="${SCRIPT_DIR}/.mplconfig"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${SCRIPT_DIR}:${SCRIPT_DIR}/.tools/python_packages"

exec /usr/bin/python3 "${SCRIPT_DIR}/value_strategy/refresh_incremental.py" "$@"
