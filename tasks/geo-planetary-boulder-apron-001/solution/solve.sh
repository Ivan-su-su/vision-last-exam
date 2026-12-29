#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ws_dir="${VLE_WORKSPACE_DIR:-/workspace}"

python3 "$script_dir/solve_boulders.py" --workspace "$ws_dir"
