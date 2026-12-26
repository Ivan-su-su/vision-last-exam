#!/usr/bin/env bash
set -euo pipefail

workspace="${VLE_WORKSPACE_DIR:-/workspace}"
py_bin="${VLE_PYTHON:-python3}"

"$py_bin" - "$workspace" <<'PYEOF'
import itertools
import json
import sys
from pathlib import Path
import cv2
import numpy as np

workspace = Path(sys.argv[1])
cal = json.loads((workspace / "rov_calibration.json").read_text(encoding="utf-8"))

fx = float(cal["camera_intrinsics"]["fx"])
fy = float(cal["camera_intrinsics"]["fy"])
cx = float(cal["camera_intrinsics"]["cx"])
cy = float(cal["camera_intrinsics"]["cy"])
baseline = float(cal["stereo_baseline_m"])

T_BC = np.array(cal["T_body_from_cam_left"], dtype=np.float64)
T_BS = np.array(cal["T_body_from_sonar"], dtype=np.float64)
T_SC = np.linalg.inv(T_BS) @ T_BC

sp = cal["sonar_polar_spec"]
son_w, son_h = int(sp["image_size_wh"][0]), int(sp["image_size_wh"][1])
max_r = float(sp["max_range_m"])
hfov = float(sp["horizontal_fov_deg"])
vfov = float(sp["vertical_fov_deg"])


def resolve_path(declared: str) -> Path:
    rel = declared[len("/workspace/"):] if declared.startswith("/workspace/") else declared
    return workspace / rel


sgbm = cv2.StereoSGBM_create(
    minDisparity=1,
    numDisparities=96,
    blockSize=7,
    P1=8 * 7 * 7,
    P2=32 * 7 * 7,
    uniquenessRatio=10,
    speckleWindowSize=100,
    speckleRange=2,
)
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

station_ids = sorted(cal["stations"].keys())
sonar_ids = sorted(cal["sonar_scans"].keys())

projs = []
for sid in station_ids:
    st = cal["stations"][sid]
    cl = cv2.imread(str(resolve_path(st["left_image"])), cv2.IMREAD_GRAYSCALE)
    cr = cv2.imread(str(resolve_path(st["right_image"])), cv2.IMREAD_GRAYSCALE)
    if cl is None or cr is None:
        raise RuntimeError(f"Failed to load stereo pair for {sid}")
    disp = sgbm.compute(clahe.apply(cl), clahe.apply(cr)).astype(np.float32) / 16.0
    valid = disp > 2.0
    Z = np.where(valid, fx * baseline / np.maximum(disp, 1e-3), 0.0)
    h, w = Z.shape
    vv, uu = np.mgrid[0:h, 0:w]
    X = (uu - cx) * Z / fx
    Y = (vv - cy) * Z / fy
    m = valid & (Z > 0.5) & (Z < max_r + 0.5)
    pts_C = np.stack([X[m], Y[m], Z[m], np.ones(int(m.sum()), dtype=np.float64)], axis=-1)
    pts_S = (T_SC @ pts_C.T).T
    xs, ys, zs = pts_S[:, 0], pts_S[:, 1], pts_S[:, 2]
    r = np.sqrt(xs * xs + ys * ys + zs * zs)
    az = np.degrees(np.arctan2(ys, xs))
    el = np.degrees(np.arctan2(zs, np.sqrt(xs * xs + ys * ys)))
    ok = (r > 0.2) & (r < max_r) & (np.abs(az) < hfov * 0.5) & (np.abs(el) < vfov * 0.5)
    ri = np.clip((r[ok] / max_r * (son_h - 1)).astype(np.int32), 0, son_h - 1)
    ai = np.clip(((az[ok] + hfov * 0.5) / hfov * (son_w - 1)).astype(np.int32), 0, son_w - 1)
    grid = np.zeros((son_h, son_w), dtype=np.float32)
    np.add.at(grid, (ri, ai), 1.0)
    projs.append(cv2.GaussianBlur(np.log1p(grid), (15, 15), 3.0))

sonars_raw = {}
sonars_blur = []
for soid in sonar_ids:
    im = cv2.imread(str(resolve_path(cal["sonar_scans"][soid])), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise RuntimeError(f"Failed to load sonar image {soid}")
    sonars_raw[soid] = im
    sonars_blur.append(cv2.GaussianBlur(im.astype(np.float32), (15, 15), 3.0))

# Ensemble-centered cross-modal residual correlation removes shared seabed FOV band
P_arr = np.stack(projs, axis=0)
S_arr = np.stack(sonars_blur, axis=0)
P_res = P_arr - P_arr.mean(axis=0, keepdims=True)
S_res = S_arr - S_arr.mean(axis=0, keepdims=True)

n = len(station_ids)
corr = np.zeros((n, n), dtype=np.float64)
for i in range(n):
    pv = P_res[i].ravel()
    pv = pv - pv.mean()
    pn = float(np.linalg.norm(pv)) + 1e-12
    for j in range(n):
        sv = S_res[j].ravel()
        sv = sv - sv.mean()
        sn = float(np.linalg.norm(sv)) + 1e-12
        corr[i, j] = float(np.dot(pv, sv) / (pn * sn))

# Exact global optimal bijection over all 7! = 5040 permutations (zero scipy dependency)
best_perm = max(
    itertools.permutations(range(n)),
    key=lambda perm: sum(corr[i, perm[i]] for i in range(n)),
)

yy, xx = np.mgrid[0:son_h, 0:son_w]
r_grid = (yy / float(son_h - 1)) * max_r
az_grid = -hfov * 0.5 + (xx / float(son_w - 1)) * hfov

stations_out = {}
for i, sid in enumerate(station_ids):
    soid = sonar_ids[best_perm[i]]
    so = sonars_raw[soid]
    m = (so >= 160) & (r_grid >= 4.5) & (r_grid <= 9.8)
    w = so[m].astype(np.float64)
    er = float(np.sum(r_grid[m] * w) / np.sum(w))
    ea = float(np.sum(az_grid[m] * w) / np.sum(w))
    stations_out[sid] = {
        "matched_sonar": soid,
        "range_m": round(er, 3),
        "bearing_deg": round(ea, 2),
    }

answer = {"stations": stations_out}
(workspace / "answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")
PYEOF
