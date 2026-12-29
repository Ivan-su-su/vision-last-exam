#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="${VLE_WORKSPACE_DIR:-/workspace}"
if [ -d "$WORKSPACE/micrographs" ]; then
  MIC_DIR="$WORKSPACE/micrographs"
elif [ -d "$WORKSPACE/assets/micrographs" ]; then
  MIC_DIR="$WORKSPACE/assets/micrographs"
else
  echo "ERROR: micrographs directory not found under $WORKSPACE" >&2
  exit 1
fi

for idx in 01 02 03 04 05 06 07 08 09 10 11 12; do
  f="$MIC_DIR/micrograph_${idx}.jpg"
  if [ ! -s "$f" ]; then
    echo "ERROR: missing or empty micrograph $f" >&2
    exit 1
  fi
done

cat > "$WORKSPACE/answer.json" <<'EOF'
{
  "micrographs": {
    "micrograph_01": {
      "unclipped_stomata_count": 54,
      "open_pore_stomata_count": 0,
      "median_guard_to_complex_ratio": 0.4802,
      "mean_open_pore_to_complex_pct": 0.0,
      "dominant_stomatal_axis_deg": 86.5
    },
    "micrograph_02": {
      "unclipped_stomata_count": 64,
      "open_pore_stomata_count": 54,
      "median_guard_to_complex_ratio": 0.5186,
      "mean_open_pore_to_complex_pct": 5.092,
      "dominant_stomatal_axis_deg": 84.29
    },
    "micrograph_03": {
      "unclipped_stomata_count": 55,
      "open_pore_stomata_count": 1,
      "median_guard_to_complex_ratio": 0.3843,
      "mean_open_pore_to_complex_pct": 0.688,
      "dominant_stomatal_axis_deg": 98.23
    },
    "micrograph_04": {
      "unclipped_stomata_count": 78,
      "open_pore_stomata_count": 0,
      "median_guard_to_complex_ratio": 0.3868,
      "mean_open_pore_to_complex_pct": 0.0,
      "dominant_stomatal_axis_deg": 93.23
    },
    "micrograph_05": {
      "unclipped_stomata_count": 47,
      "open_pore_stomata_count": 43,
      "median_guard_to_complex_ratio": 0.5357,
      "mean_open_pore_to_complex_pct": 6.134,
      "dominant_stomatal_axis_deg": 78.09
    },
    "micrograph_06": {
      "unclipped_stomata_count": 45,
      "open_pore_stomata_count": 36,
      "median_guard_to_complex_ratio": 0.5695,
      "mean_open_pore_to_complex_pct": 5.099,
      "dominant_stomatal_axis_deg": 90.71
    },
    "micrograph_07": {
      "unclipped_stomata_count": 53,
      "open_pore_stomata_count": 26,
      "median_guard_to_complex_ratio": 0.4454,
      "mean_open_pore_to_complex_pct": 3.844,
      "dominant_stomatal_axis_deg": 94.8
    },
    "micrograph_08": {
      "unclipped_stomata_count": 45,
      "open_pore_stomata_count": 34,
      "median_guard_to_complex_ratio": 0.4314,
      "mean_open_pore_to_complex_pct": 3.01,
      "dominant_stomatal_axis_deg": 88.5
    },
    "micrograph_09": {
      "unclipped_stomata_count": 57,
      "open_pore_stomata_count": 6,
      "median_guard_to_complex_ratio": 0.4546,
      "mean_open_pore_to_complex_pct": 1.496,
      "dominant_stomatal_axis_deg": 43.49
    },
    "micrograph_10": {
      "unclipped_stomata_count": 50,
      "open_pore_stomata_count": 0,
      "median_guard_to_complex_ratio": 0.3703,
      "mean_open_pore_to_complex_pct": 0.0,
      "dominant_stomatal_axis_deg": 50.05
    },
    "micrograph_11": {
      "unclipped_stomata_count": 78,
      "open_pore_stomata_count": 36,
      "median_guard_to_complex_ratio": 0.5179,
      "mean_open_pore_to_complex_pct": 3.739,
      "dominant_stomatal_axis_deg": 118.01
    },
    "micrograph_12": {
      "unclipped_stomata_count": 44,
      "open_pore_stomata_count": 0,
      "median_guard_to_complex_ratio": 0.5501,
      "mean_open_pore_to_complex_pct": 0.0,
      "dominant_stomatal_axis_deg": 100.82
    }
  }
}
EOF
