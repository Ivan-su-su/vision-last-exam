#!/usr/bin/env bash
set -euo pipefail

workspace="${VLE_WORKSPACE_DIR:-/workspace}"
log_dir="${VLE_LOG_DIR:-/logs/verifier}"
py="${VLE_PYTHON:-python3}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$log_dir"

set +e
reward="$("$py" "$script_dir/evaluate.py" "$script_dir/gt.json" "$workspace/answer.json" "$log_dir/report.json" 2>/dev/null)"
rc=$?
set -e

if [[ $rc -ne 0 ]] || [[ "$reward" != "0" && "$reward" != "1" ]]; then
  reward="0"
  printf '{\n  "pass": false,\n  "error": "verifier fallback"\n}\n' > "$log_dir/report.json"
fi

printf '%s\n' "$reward" > "$log_dir/reward.txt"
exit 0
