#!/usr/bin/env bash
set -euo pipefail

sol_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
py_bin="${VLE_PYTHON:-python3}"

mkdir -p "$workspace"
"$py_bin" "$sol_dir/solve_topology.py" \
  --workspace "$workspace" \
  --out "$workspace/answer.json"
