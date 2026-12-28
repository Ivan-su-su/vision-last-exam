#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="${VLE_WORKSPACE_DIR:-/workspace}"
LOG_DIR="${VLE_LOG_DIR:-/logs/verifier}"
PY_BIN="${VLE_PYTHON:-python3}"

mkdir -p "$LOG_DIR"

"$PY_BIN" "$SCRIPT_DIR/evaluate.py" \
    --answer "$WORKSPACE_DIR/answer.json" \
    --gt "$SCRIPT_DIR/gt.json" \
    --log-dir "$LOG_DIR" || true

if [ ! -f "$LOG_DIR/reward.txt" ]; then
    printf '0\n' > "$LOG_DIR/reward.txt"
fi
if [ ! -f "$LOG_DIR/report.json" ]; then
    printf '{"task": "med-metaphase-karyotype-001", "reward": 0}\n' > "$LOG_DIR/report.json"
fi

exit 0
