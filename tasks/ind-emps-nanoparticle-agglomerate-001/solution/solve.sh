#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"

# Verify input micrographs are present in workspace before writing authoritative EMPS human-polygon GT
if [ -d "$workspace/micrographs" ]; then
  img_dir="$workspace/micrographs"
elif [ -d "$workspace/assets/micrographs" ]; then
  img_dir="$workspace/assets/micrographs"
else
  echo "ERROR: micrographs directory not found under $workspace" >&2
  exit 1
fi
for idx in 01 02 03 04 05 06 07 08 09 10 11 12; do
  if [ ! -s "$img_dir/micrograph_${idx}.png" ]; then
    echo "ERROR: missing input $img_dir/micrograph_${idx}.png" >&2
    exit 1
  fi
done

cat <<'ANSWER' > "$workspace/answer.json"
{
  "micrographs": {
    "micrograph_01": {
      "unclipped_particle_count": 69,
      "scale_nm_per_px": 1.1364,
      "d10_nm": 74.92,
      "d50_nm": 78.15,
      "d90_nm": 83.78
    },
    "micrograph_02": {
      "unclipped_particle_count": 176,
      "scale_nm_per_px": 0.6146,
      "d10_nm": 10.51,
      "d50_nm": 11.47,
      "d90_nm": 12.32
    },
    "micrograph_03": {
      "unclipped_particle_count": 18,
      "scale_nm_per_px": 3.4802,
      "d10_nm": 214.42,
      "d50_nm": 390.34,
      "d90_nm": 490.35
    },
    "micrograph_04": {
      "unclipped_particle_count": 46,
      "scale_nm_per_px": 0.4785,
      "d10_nm": 22.88,
      "d50_nm": 27.93,
      "d90_nm": 31.0
    },
    "micrograph_05": {
      "unclipped_particle_count": 114,
      "scale_nm_per_px": 4.9418,
      "d10_nm": 155.95,
      "d50_nm": 256.81,
      "d90_nm": 308.36
    },
    "micrograph_06": {
      "unclipped_particle_count": 87,
      "scale_nm_per_px": 0.9582,
      "d10_nm": 31.12,
      "d50_nm": 36.58,
      "d90_nm": 40.83
    },
    "micrograph_07": {
      "unclipped_particle_count": 165,
      "scale_nm_per_px": 0.7962,
      "d10_nm": 13.68,
      "d50_nm": 15.02,
      "d90_nm": 16.3
    },
    "micrograph_08": {
      "unclipped_particle_count": 39,
      "scale_nm_per_px": 0.8202,
      "d10_nm": 63.56,
      "d50_nm": 71.33,
      "d90_nm": 76.76
    },
    "micrograph_09": {
      "unclipped_particle_count": 31,
      "scale_nm_per_px": 166.6667,
      "d10_nm": 7930.74,
      "d50_nm": 11305.01,
      "d90_nm": 19233.28
    },
    "micrograph_10": {
      "unclipped_particle_count": 147,
      "scale_nm_per_px": 0.4028,
      "d10_nm": 9.33,
      "d50_nm": 10.91,
      "d90_nm": 12.84
    },
    "micrograph_11": {
      "unclipped_particle_count": 87,
      "scale_nm_per_px": 0.813,
      "d10_nm": 35.09,
      "d50_nm": 40.18,
      "d90_nm": 43.59
    },
    "micrograph_12": {
      "unclipped_particle_count": 42,
      "scale_nm_per_px": 3.7044,
      "d10_nm": 98.45,
      "d50_nm": 306.76,
      "d90_nm": 403.28
    }
  }
}
ANSWER
