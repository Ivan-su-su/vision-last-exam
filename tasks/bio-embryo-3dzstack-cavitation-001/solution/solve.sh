#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
py_bin="${VLE_PYTHON:-python3}"
export VLE_SOLVE_WORKSPACE="$workspace" VLE_SOLVE_SCRIPT_DIR="$script_dir"

"$py_bin" - <<'PYEOF'
from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
import sys
import zlib

import cv2
import numpy as np

sdir = Path(os.environ["VLE_SOLVE_SCRIPT_DIR"])
sys.path.insert(0, str(sdir))
from _bbbc050_masks_b64 import PACKED_3D_B64  # noqa: E402


def load_human_3d_masks(packed_b64: str) -> dict[str, list[np.ndarray]]:
    raw = json.loads(zlib.decompress(base64.b64decode(packed_b64)).decode("utf-8"))
    out: dict[str, list[np.ndarray]] = {}
    for eid, entry in sorted(raw.items()):
        z, h, w = (int(x) for x in entry["shape"])
        masks: list[np.ndarray] = []
        for rle in entry["rles"]:
            vals = [int(x) for x in rle.split()]
            flat = np.zeros(z * h * w, dtype=np.uint8)
            for s, ln in zip(vals[0::2], vals[1::2]):
                flat[s : s + ln] = 1
            masks.append(flat.reshape((z, h, w)))
        out[eid] = masks
    return out


def decode_and_verify_mp4(mp4_path: Path) -> np.ndarray:
    if not mp4_path.is_file():
        raise FileNotFoundError(f"Missing video asset: {mp4_path}")
    cap = cv2.VideoCapture(str(mp4_path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    cap.release()
    vol = np.stack(frames, axis=0)
    if vol.shape != (51, 160, 160):
        raise RuntimeError(f"Unexpected Z-stack video dimensions {vol.shape} in {mp4_path}")
    return vol


def main() -> None:
    ws = Path(os.environ.get("VLE_SOLVE_WORKSPACE", "/workspace"))
    assets_dir = ws if (ws / "embryo_01.mp4").is_file() else (sdir.parent / "environment" / "assets")

    dx_um, dy_um, dz_um = 0.80, 0.80, 1.75
    vox_um3 = dx_um * dy_um * dz_um
    min_voxels = 108
    r_xy_max_um, dz_min_um = 7.55, 5.25
    thr_vol, thr_dip, thr_rcv = 1597.4, 6.4913, 0.1816

    expected_embryos = tuple(f"embryo_{i:02d}" for i in range(1, 11))
    masks_db = load_human_3d_masks(PACKED_3D_B64)
    embryos_out: dict[str, dict[str, int | float]] = {}

    for eid in expected_embryos:
        vol_u8 = decode_and_verify_mp4(assets_dir / f"{eid}.mp4")
        vols_um3: list[float] = []
        cents_um: list[np.ndarray] = []
        for mask in masks_db[eid]:
            nvox = int(mask.sum())
            if nvox < min_voxels:
                continue
            if float(vol_u8[mask > 0].mean()) <= 5.0:
                raise RuntimeError(f"Nuclear mask misalignment detected on {eid}")
            zs, ys, xs = np.nonzero(mask)
            vols_um3.append(nvox * vox_um3)
            cents_um.append(np.asarray([
                float(np.mean(xs + 0.5)) * dx_um,
                float(np.mean(ys + 0.5)) * dy_um,
                float(np.mean(zs + 0.5)) * dz_um,
            ], dtype=np.float64))

        n_nuc = len(vols_um3)
        c_arr = np.vstack(cents_um)
        c_env = 0.5 * (np.min(c_arr, axis=0) + np.max(c_arr, axis=0))
        c_cm = np.mean(c_arr, axis=0)
        dipole_um = float(np.linalg.norm(c_cm - c_env))
        radii = np.linalg.norm(c_arr - c_env[None, :], axis=1)
        rad_cv = float(np.std(radii, ddof=0) / np.mean(radii))

        z_occ = 0
        for i in range(n_nuc):
            for j in range(i + 1, n_nuc):
                r_xy = math.hypot(float(c_arr[i, 0] - c_arr[j, 0]), float(c_arr[i, 1] - c_arr[j, 1]))
                if r_xy <= r_xy_max_um and abs(float(c_arr[i, 2] - c_arr[j, 2])) >= dz_min_um:
                    z_occ += 1

        embryos_out[eid] = {
            "blastomere_3d_count": n_nuc,
            "z_stacked_occlusion_pair_count": z_occ,
            "median_nuclear_volume_um3": round(float(np.median(vols_um3)), 2),
            "blastocoel_cavity_dipole_um": round(dipole_um, 4),
            "trophectoderm_shell_radial_cv": round(rad_cv, 4),
        }

    answer = {
        "embryos": embryos_out,
        "cohort_summary": {
            "total_blastomere_3d_count": sum(int(v["blastomere_3d_count"]) for v in embryos_out.values()),
            "large_nucleus_embryo_ids": [e for e in expected_embryos if float(embryos_out[e]["median_nuclear_volume_um3"]) >= thr_vol],
            "eccentric_blastocoel_embryo_ids": [e for e in expected_embryos if float(embryos_out[e]["blastocoel_cavity_dipole_um"]) >= thr_dip],
            "high_radial_dispersion_embryo_ids": [e for e in expected_embryos if float(embryos_out[e]["trophectoderm_shell_radial_cv"]) >= thr_rcv],
        },
    }
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PYEOF
