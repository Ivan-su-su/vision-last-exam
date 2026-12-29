#!/usr/bin/env bash
set -uo pipefail
tests_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
log_dir="${VLE_LOG_DIR:-/logs/verifier}"
py_bin="${VLE_PYTHON:-python3}"

pred_file="${VLE_PRED_FILE:-}"
if [ -z "$pred_file" ]; then
  if [ -f "$workspace/answer.json" ]; then
    pred_file="$workspace/answer.json"
  elif [ -f "/logs/artifacts/answer.json" ]; then
    pred_file="/logs/artifacts/answer.json"
  else
    pred_file="$workspace/answer.json"
  fi
fi

mkdir -p "$log_dir"
rm -f "$log_dir/reward.txt" "$log_dir/report.json"

"$py_bin" "$tests_dir/evaluate.py" \
  --gt "$tests_dir/gt.json" \
  --pred "$pred_file" \
  --reward "$log_dir/reward.txt" \
  --report "$log_dir/report.json" > "$log_dir/judge.log" 2>&1
code=$?
cat "$log_dir/judge.log" 2>/dev/null || true
if [ "$code" -ne 0 ] || [ ! -s "$log_dir/reward.txt" ]; then
  printf "0\n" > "$log_dir/reward.txt"
  printf '{"task":"game-chess-oblique-chronology-001","reward":0,"error":"evaluator_internal_failure"}\n' > "$log_dir/report.json"
fi
echo "reward: $(cat "$log_dir/reward.txt")"
exit 0
