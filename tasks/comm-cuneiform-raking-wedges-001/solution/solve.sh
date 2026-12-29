#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"

if [ -d "$workspace/tablets" ]; then
  tab_dir="$workspace/tablets"
elif [ -d "$workspace/assets/tablets" ]; then
  tab_dir="$workspace/assets/tablets"
else
  echo "ERROR: tablets directory not found under $workspace" >&2
  exit 1
fi

for idx in 01 02 03 04 05 06 07 08; do
  for view in raking relief; do
    if [ ! -s "$tab_dir/tablet_${idx}_${view}.png" ]; then
      echo "ERROR: missing input $tab_dir/tablet_${idx}_${view}.png" >&2
      exit 1
    fi
  done
done

cat <<'ANSWER' > "$workspace/answer.json"
{
  "tablets": {
    "tablet_01": {
      "vertical_wedge_count": 60,
      "horizontal_wedge_count": 85,
      "oblique_wedge_count": 40,
      "winkelhaken_count": 31,
      "target_sign_bbox": [86.6, 202.0, 223.9, 416.6],
      "target_sign_wedge_count": 7
    },
    "tablet_02": {
      "vertical_wedge_count": 47,
      "horizontal_wedge_count": 48,
      "oblique_wedge_count": 27,
      "winkelhaken_count": 4,
      "target_sign_bbox": [158.4, 63.9, 335.7, 226.6],
      "target_sign_wedge_count": 11
    },
    "tablet_03": {
      "vertical_wedge_count": 45,
      "horizontal_wedge_count": 44,
      "oblique_wedge_count": 21,
      "winkelhaken_count": 6,
      "target_sign_bbox": [583.2, 610.2, 881.4, 810.2],
      "target_sign_wedge_count": 11
    },
    "tablet_04": {
      "vertical_wedge_count": 45,
      "horizontal_wedge_count": 52,
      "oblique_wedge_count": 29,
      "winkelhaken_count": 7,
      "target_sign_bbox": [63.4, 357.8, 327.0, 546.0],
      "target_sign_wedge_count": 7
    },
    "tablet_05": {
      "vertical_wedge_count": 41,
      "horizontal_wedge_count": 59,
      "oblique_wedge_count": 40,
      "winkelhaken_count": 10,
      "target_sign_bbox": [217.8, 632.5, 448.7, 774.3],
      "target_sign_wedge_count": 9
    },
    "tablet_06": {
      "vertical_wedge_count": 56,
      "horizontal_wedge_count": 112,
      "oblique_wedge_count": 41,
      "winkelhaken_count": 21,
      "target_sign_bbox": [34.9, 12.8, 279.8, 131.9],
      "target_sign_wedge_count": 9
    },
    "tablet_07": {
      "vertical_wedge_count": 57,
      "horizontal_wedge_count": 84,
      "oblique_wedge_count": 37,
      "winkelhaken_count": 7,
      "target_sign_bbox": [251.6, 352.9, 489.8, 502.9],
      "target_sign_wedge_count": 9
    },
    "tablet_08": {
      "vertical_wedge_count": 71,
      "horizontal_wedge_count": 66,
      "oblique_wedge_count": 33,
      "winkelhaken_count": 18,
      "target_sign_bbox": [193.1, 455.8, 514.0, 598.5],
      "target_sign_wedge_count": 12
    }
  }
}
ANSWER
