#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${VLE_WORKSPACE_DIR:-/workspace}"
LOG_DIR="${VLE_LOG_DIR:-/logs/verifier}"
PYTHON_BIN="${VLE_PYTHON:-python3}"

mkdir -p "$LOG_DIR"

"$PYTHON_BIN" "$SCRIPT_DIR/evaluate.py" \
    --answer "$WORKSPACE_DIR/answer.json" \
    --gt "$SCRIPT_DIR/gt.json" \
    --report "$LOG_DIR/report.json" \
    --reward "$LOG_DIR/reward.txt" || true

if [[ ! -f "$LOG_DIR/reward.txt" ]]; then
    printf '0\n' > "$LOG_DIR/reward.txt"
fi
exit 0
