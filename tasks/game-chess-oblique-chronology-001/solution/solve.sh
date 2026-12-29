#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"
cat > "$workspace/answer.json" <<'EOF'
{
  "chronological_order": [
    "photo_06.jpg",
    "photo_14.jpg",
    "photo_19.jpg",
    "photo_10.jpg",
    "photo_13.jpg",
    "photo_17.jpg",
    "photo_11.jpg",
    "photo_09.jpg",
    "photo_07.jpg",
    "photo_02.jpg",
    "photo_18.jpg",
    "photo_08.jpg",
    "photo_15.jpg",
    "photo_05.jpg",
    "photo_03.jpg",
    "photo_04.jpg",
    "photo_12.jpg",
    "photo_16.jpg",
    "photo_01.jpg",
    "photo_20.jpg"
  ],
  "moves_uci": [
    "d7e5",
    "f1e2",
    "e8g8",
    "e1g1",
    "a7a6",
    "e3h6",
    "f8e8",
    "h6g7",
    "g8g7",
    "d2g5",
    "c7e7",
    "h2h3",
    "f6h7",
    "g5e7",
    "e8e7",
    "d4b3",
    "c8e6",
    "d1d6",
    "e6c4"
  ],
  "first_mover": "black",
  "total_captures": 6
}
EOF
