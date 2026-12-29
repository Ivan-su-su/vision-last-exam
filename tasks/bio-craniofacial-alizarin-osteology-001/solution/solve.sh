#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ws_dir="${VLE_WORKSPACE_DIR:-/workspace}"

py="${VLE_PYTHON:-python3}"
"$py" "$script_dir/solve_osteology.py" --workspace "$ws_dir"
