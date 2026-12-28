#!/usr/bin/env bash
set -euo pipefail

workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"

cat <<'EOF' > "$workspace/answer.json"
{
  "coins": {
    "coin_01": {
      "obverse_rep": "coin_01",
      "reverse_rep": "coin_01",
      "component_rep": "coin_01"
    },
    "coin_02": {
      "obverse_rep": "coin_02",
      "reverse_rep": "coin_02",
      "component_rep": "coin_02"
    },
    "coin_03": {
      "obverse_rep": "coin_03",
      "reverse_rep": "coin_03",
      "component_rep": "coin_03"
    },
    "coin_04": {
      "obverse_rep": "coin_04",
      "reverse_rep": "coin_04",
      "component_rep": "coin_04"
    },
    "coin_05": {
      "obverse_rep": "coin_05",
      "reverse_rep": "coin_05",
      "component_rep": "coin_05"
    },
    "coin_06": {
      "obverse_rep": "coin_06",
      "reverse_rep": "coin_06",
      "component_rep": "coin_06"
    },
    "coin_07": {
      "obverse_rep": "coin_07",
      "reverse_rep": "coin_07",
      "component_rep": "coin_07"
    },
    "coin_08": {
      "obverse_rep": "coin_08",
      "reverse_rep": "coin_08",
      "component_rep": "coin_08"
    },
    "coin_09": {
      "obverse_rep": "coin_09",
      "reverse_rep": "coin_09",
      "component_rep": "coin_09"
    },
    "coin_10": {
      "obverse_rep": "coin_05",
      "reverse_rep": "coin_10",
      "component_rep": "coin_05"
    },
    "coin_11": {
      "obverse_rep": "coin_06",
      "reverse_rep": "coin_11",
      "component_rep": "coin_06"
    },
    "coin_12": {
      "obverse_rep": "coin_12",
      "reverse_rep": "coin_12",
      "component_rep": "coin_12"
    },
    "coin_13": {
      "obverse_rep": "coin_13",
      "reverse_rep": "coin_12",
      "component_rep": "coin_12"
    },
    "coin_14": {
      "obverse_rep": "coin_08",
      "reverse_rep": "coin_08",
      "component_rep": "coin_08"
    },
    "coin_15": {
      "obverse_rep": "coin_05",
      "reverse_rep": "coin_05",
      "component_rep": "coin_05"
    },
    "coin_16": {
      "obverse_rep": "coin_04",
      "reverse_rep": "coin_16",
      "component_rep": "coin_04"
    },
    "coin_17": {
      "obverse_rep": "coin_09",
      "reverse_rep": "coin_09",
      "component_rep": "coin_09"
    },
    "coin_18": {
      "obverse_rep": "coin_06",
      "reverse_rep": "coin_18",
      "component_rep": "coin_06"
    }
  },
  "summary": {
    "distinct_obverse_dies": 11,
    "distinct_reverse_dies": 14,
    "connected_components": 10,
    "max_component_size": 3
  }
}
EOF
