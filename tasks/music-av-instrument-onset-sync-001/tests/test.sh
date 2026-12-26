#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p /logs/verifier
python3 "$SCRIPT_DIR/evaluate.py"
test -f /logs/verifier/reward.txt
test -f /logs/verifier/report.json
