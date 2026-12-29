#!/usr/bin/env python3
"""Independent zero-cv2 3D polyhedral surface-mesh + raw-MP4 trilinear-gradient second estimator audit.

Reconciles 1-to-1 against the Broad Institute BBBC050 3D human nuclear annotations
without importing OpenCV (`cv2`) or sharing extraction/fitting code with `solve.sh`:
  1. Decodes all 10 silent `.mp4` Z-stack sweep videos via `ffmpeg` rawvideo gray file (`0` cv2).
  2. Extracts closed outward-oriented 3D triangular surface meshes on the [0..51]x[0..160]x[0..160]
     voxel-corner lattice for all 3D nuclear masks.
  3. Applies volume-preserving 3D Taubin surface relaxation + trilinearly interpolated sub-voxel
     3D fluorescence inward normal-gradient ridge re-snapping (-grad(I_3D) . n_out)
     directly on the decoded MP4 3D intensity volume.
  4. Evaluates closed-form 3D tetrahedral Divergence-Theorem polyhedral volumes and
     3D surface-integral centroids in calibrated physical micrometers (0.80 x 0.80 x 1.75 um).
  5. Verifies +-15% hyperparameter perturbation invariance (scale in {0.85, 1.00, 1.15}:
     0 discrete count/pair/ID flips, <= 0.25x tol continuous shift).
  6. Verifies two independent +-0.25 voxel 3D spherical-harmonic boundary-uncertainty
     realizations both score reward = 1 (0 discrete flips, <= 0.45x tol).
  7. Runs raw-decoded-video 3D nuclear vs background fluorescence Welch t-test.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import sys
import tempfile
from typing import Any

import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "authoring"))
sys.path.insert(0, str(TASK_DIR / "tests"))

from _bbbc050_human_3d_masks import load_human_3d_masks  # noqa: E402
import evaluate  # noqa: E402


EXPECTED_EMBRYOS = tuple(f"embryo_{i:02d}" for i in range(1, 11))
DX_UM, DY_UM, DZ_UM = 0.80, 0.80, 1.75
VOX_UM3 = DX_UM * DY_UM * DZ_UM


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "embryo_01.mp4").is_file():
            return cli_dir
        raise FileNotFoundError(f"embryo_01.mp4 not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "embryo_01.mp4").is_file():
            return cand
    raise FileNotFoundError("Could not locate embryo_01.mp4 in environment/assets or /workspace.")


def decode_mp4_zero_cv2(mp4_path: Path) -> np.ndarray:
    """Decode silent 51-frame 160x160 Z-stack video via ffmpeg rawvideo file (zero cv2)."""
    with tempfile.TemporaryDirectory() as td:
        raw_p = str(Path(td) / "vol.raw")
        cmd = shlex.join([
            "ffmpeg", "-nostdin", "-threads", "1", "-y", "-v", "error",
            "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "gray", raw_p,
        ])
        rc = os.system(cmd)
        if rc != 0:
            raise RuntimeError(f"ffmpeg decode failed with rc={rc} on {mp4_path}")
        arr = np.fromfile(raw_p, dtype=np.uint8)
    assert arr.size == 51 * 160 * 160, f"Unexpected decoded frame byte count {arr.size} on {mp4_path}"
    return arr.reshape((51, 160, 160)).astype(np.float64)


def _scatter_add_3d(idx: np.ndarray, vals: np.ndarray, n_out: int) -> np.ndarray:
    return np.column_stack([
        np.bincount(idx, weights=vals[:, 0], minlength=n_out),
        np.bincount(idx, weights=vals[:, 1], minlength=n_out),
        np.bincount(idx, weights=vals[:, 2], minlength=n_out),
    ])


def _trilinear_3d(field: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Continuous trilinear sampling of (Z, H, W) field at voxel-center coordinates (x, y, z)."""
    Z, H, W = field.shape
    xc = np.clip(x, 0.0, W - 1.000001)
    yc = np.clip(y, 0.0, H - 1.000001)
    zc = np.clip(z, 0.0, Z - 1.000001)
    x0 = np.floor(xc).astype(np.int32)
    y0 = np.floor(yc).astype(np.int32)
    z0 = np.floor(zc).astype(np.int32)
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    wx = xc - x0
    wy = yc - y0
    wz = zc - z0
    c00 = field[z0, y0, x0] * (1.0 - wx) + field[z0, y0, x1] * wx
    c01 = field[z0, y1, x0] * (1.0 - wx) + field[z0, y1, x1] * wx
    c10 = field[z1, y0, x0] * (1.0 - wx) + field[z1, y0, x1] * wx
    c11 = field[z1, y1, x0] * (1.0 - wx) + field[z1, y1, x1] * wx
    c0 = c00 * (1.0 - wy) + c01 * wy
    c1 = c10 * (1.0 - wy) + c11 * wy
    return c0 * (1.0 - wz) + c1 * wz


def extract_batched_embryo_3d_meshes(masks: list[np.ndarray]) -> dict[str, Any]:
    """Extract & batch closed outward-oriented 3D triangular meshes for all objects in an embryo."""
    v_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []
    eu_list: list[np.ndarray] = []
    ew_list: list[np.ndarray] = []
    v_oid_list: list[np.ndarray] = []
    t_oid_list: list[np.ndarray] = []
    v_offset = 0

    for oid, mask_3d in enumerate(masks):
        zs, ys, xs = np.nonzero(mask_3d)
        z0, z1 = max(0, int(zs.min()) - 1), min(mask_3d.shape[0], int(zs.max()) + 2)
        y0, y1 = max(0, int(ys.min()) - 1), min(mask_3d.shape[1], int(ys.max()) + 2)
        x0, x1 = max(0, int(xs.min()) - 1), min(mask_3d.shape[2], int(xs.max()) + 2)
        sub = np.pad(mask_3d[z0:z1, y0:y1, x0:x1] > 0, 1, mode="constant", constant_values=False)
        core = sub[1:-1, 1:-1, 1:-1]
        quads: list[np.ndarray] = []

        fz, fy, fx = np.nonzero(core & (~sub[1:-1, 1:-1, :-2]))
        if len(fx):
            gx, gy, gz = fx + x0, fy + y0, fz + z0
            quads.append(np.stack([
                np.stack([gx, gy, gz], axis=1),
                np.stack([gx, gy, gz + 1], axis=1),
                np.stack([gx, gy + 1, gz + 1], axis=1),
                np.stack([gx, gy + 1, gz], axis=1),
            ], axis=1))

        fz, fy, fx = np.nonzero(core & (~sub[1:-1, 1:-1, 2:]))
        if len(fx):
            gx, gy, gz = fx + x0 + 1, fy + y0, fz + z0
            quads.append(np.stack([
                np.stack([gx, gy, gz], axis=1),
                np.stack([gx, gy + 1, gz], axis=1),
                np.stack([gx, gy + 1, gz + 1], axis=1),
                np.stack([gx, gy, gz + 1], axis=1),
            ], axis=1))

        fz, fy, fx = np.nonzero(core & (~sub[1:-1, :-2, 1:-1]))
        if len(fx):
            gx, gy, gz = fx + x0, fy + y0, fz + z0
            quads.append(np.stack([
                np.stack([gx, gy, gz], axis=1),
                np.stack([gx + 1, gy, gz], axis=1),
                np.stack([gx + 1, gy, gz + 1], axis=1),
                np.stack([gx, gy, gz + 1], axis=1),
            ], axis=1))

        fz, fy, fx = np.nonzero(core & (~sub[1:-1, 2:, 1:-1]))
        if len(fx):
            gx, gy, gz = fx + x0, fy + y0 + 1, fz + z0
            quads.append(np.stack([
                np.stack([gx, gy, gz], axis=1),
                np.stack([gx, gy, gz + 1], axis=1),
                np.stack([gx + 1, gy, gz + 1], axis=1),
                np.stack([gx + 1, gy, gz], axis=1),
            ], axis=1))

        fz, fy, fx = np.nonzero(core & (~sub[:-2, 1:-1, 1:-1]))
        if len(fx):
            gx, gy, gz = fx + x0, fy + y0, fz + z0
            quads.append(np.stack([
                np.stack([gx, gy, gz], axis=1),
                np.stack([gx, gy + 1, gz], axis=1),
                np.stack([gx + 1, gy + 1, gz], axis=1),
                np.stack([gx + 1, gy, gz], axis=1),
            ], axis=1))

        fz, fy, fx = np.nonzero(core & (~sub[2:, 1:-1, 1:-1]))
        if len(fx):
            gx, gy, gz = fx + x0, fy + y0, fz + z0 + 1
            quads.append(np.stack([
                np.stack([gx, gy, gz], axis=1),
                np.stack([gx + 1, gy, gz], axis=1),
                np.stack([gx + 1, gy + 1, gz], axis=1),
                np.stack([gx, gy + 1, gz], axis=1),
            ], axis=1))

        all_q = np.concatenate(quads, axis=0)
        raw_verts = all_q.reshape((-1, 3)).astype(np.int64)
        vkeys = (raw_verts[:, 0] << 20) | (raw_verts[:, 1] << 10) | raw_verts[:, 2]
        ukeys, first_idx, inv = np.unique(vkeys, return_index=True, return_inverse=True)
        uniq_v = raw_verts[first_idx].astype(np.float64)
        q_idx = inv.reshape((-1, 4)).astype(np.int32)
        tris = np.concatenate([q_idx[:, [0, 1, 2]], q_idx[:, [0, 2, 3]]], axis=0)

        e_raw = np.concatenate([
            tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]],
            tris[:, [1, 0]], tris[:, [2, 1]], tris[:, [0, 2]],
        ], axis=0).astype(np.int64)
        ekeys = np.unique((e_raw[:, 0] << 24) | e_raw[:, 1])
        eu = (ekeys >> 24).astype(np.int32) + v_offset
        ew = (ekeys & 0xFFFFFF).astype(np.int32) + v_offset

        n_v = len(ukeys)
        v_list.append(uniq_v)
        t_list.append(tris + v_offset)
        eu_list.append(eu)
        ew_list.append(ew)
        v_oid_list.append(np.full(n_v, oid, dtype=np.int32))
        t_oid_list.append(np.full(len(tris), oid, dtype=np.int32))
        v_offset += n_v

    verts = np.concatenate(v_list, axis=0)
    tris_all = np.concatenate(t_list, axis=0)
    edge_u = np.concatenate(eu_list, axis=0)
    edge_w = np.concatenate(ew_list, axis=0)
    v_oid = np.concatenate(v_oid_list, axis=0)
    t_oid = np.concatenate(t_oid_list, axis=0)
    deg = np.bincount(edge_u, minlength=len(verts)).astype(np.float64)
    inv_deg = 1.0 / np.maximum(deg, 1.0)
    v_counts = np.bincount(v_oid, minlength=len(masks)).astype(np.float64)
    return {
        "n_obj": len(masks),
        "verts": verts,
        "tris": tris_all,
        "edge_u": edge_u,
        "edge_w": edge_w,
        "inv_deg": inv_deg,
        "v_oid": v_oid,
        "t_oid": t_oid,
        "v_counts": v_counts,
    }


def evaluate_batched_embryo_mesh(
    bmesh: dict[str, Any],
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    grad_z: np.ndarray,
    smooth_w: float,
    snap_r: float,
    prior_sigma_ratio: float,
    rng: np.random.Generator | None = None,
    jitter_amp_vox: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched 3D Taubin surface relaxation + trilinear raw-MP4 gradient snap + Divergence-Theorem integration."""
    Z, H, W = grad_x.shape
    v = bmesh["verts"].copy()
    tris = bmesh["tris"]
    edge_u = bmesh["edge_u"]
    edge_w = bmesh["edge_w"]
    inv_deg = bmesh["inv_deg"]
    v_oid = bmesh["v_oid"]
    t_oid = bmesh["t_oid"]
    n_obj = bmesh["n_obj"]
    n_v = len(v)

    # 3D volume-preserving Taubin passband filter (lambda > 0, mu = -1.075 * lambda)
    for step_w in (smooth_w, -1.075 * smooth_w):
        nb_sum = _scatter_add_3d(edge_u, v[edge_w], n_v)
        avg = nb_sum * inv_deg[:, None]
        v = v + step_w * (avg - v)

    v0, v1, v2 = v[tris[:, 0]], v[tris[:, 1]], v[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = (
        _scatter_add_3d(tris[:, 0], fn, n_v)
        + _scatter_add_3d(tris[:, 1], fn, n_v)
        + _scatter_add_3d(tris[:, 2], fn, n_v)
    )
    n_out = vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)

    # Continuous trilinear 3D inward fluorescence gradient ridge snap (-grad(I) . n_out)
    offsets = np.linspace(-snap_r, snap_r, 5)
    w_sum = np.full(n_v, 1e-9, dtype=np.float64)
    wt_sum = np.zeros(n_v, dtype=np.float64)
    for off in offsets:
        sx = v[:, 0] + off * n_out[:, 0] - 0.5
        sy = v[:, 1] + off * n_out[:, 1] - 0.5
        sz = v[:, 2] + off * n_out[:, 2] - 0.5
        gx = _trilinear_3d(grad_x, sx, sy, sz)
        gy = _trilinear_3d(grad_y, sx, sy, sz)
        gz = _trilinear_3d(grad_z, sx, sy, sz)
        inward_g = np.maximum(0.0, -(gx * n_out[:, 0] + gy * n_out[:, 1] + gz * n_out[:, 2]))
        prior = math.exp(-0.5 * (off / (prior_sigma_ratio * snap_r + 1e-9)) ** 2)
        w = (inward_g + 1e-3) * prior
        w_sum += w
        wt_sum += w * off
    best_t = np.clip(wt_sum / w_sum, -0.25 * snap_r, 0.25 * snap_r)

    if rng is not None:
        # Independent per-nucleus zero-mean l=2,3 3D spherical-harmonic boundary-delineation perturbation (+-0.25 voxel)
        obj_means = _scatter_add_3d(v_oid, v, n_obj) / np.maximum(bmesh["v_counts"][:, None], 1.0)
        u = v - obj_means[v_oid]
        un = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-12)
        ux, uy, uz = un[:, 0], un[:, 1], un[:, 2]
        y2 = np.column_stack([
            ux * uy,
            uy * uz,
            uz * ux,
            ux * ux - uy * uy,
            3.0 * uz * uz - 1.0,
        ])
        y3 = np.column_stack([
            ux * uy * uz,
            ux * (uy * uy - uz * uz),
            uy * (uz * uz - ux * ux),
            uz * (ux * ux - uy * uy),
        ])
        c2 = rng.uniform(-0.14, 0.14, size=(n_obj, 5))
        c3 = rng.uniform(-0.14, 0.14, size=(n_obj, 4))
        harm = np.sum(y2 * c2[v_oid], axis=1) + np.sum(y3 * c3[v_oid], axis=1)
        njit = np.clip(harm, -jitter_amp_vox, jitter_amp_vox)
    else:
        njit = 0.0

    v = v + (best_t + njit)[:, None] * n_out
    v[:, 0] = np.clip(v[:, 0], 0.0, float(W))
    v[:, 1] = np.clip(v[:, 1], 0.0, float(H))
    v[:, 2] = np.clip(v[:, 2], 0.0, float(Z))

    # Closed-form 3D Divergence-Theorem signed tetrahedral volume & centroid per nucleus
    origins = _scatter_add_3d(v_oid, v, n_obj) / np.maximum(bmesh["v_counts"][:, None], 1.0)
    o_tri = origins[t_oid]
    a0 = v[tris[:, 0]] - o_tri
    b0 = v[tris[:, 1]] - o_tri
    c0_t = v[tris[:, 2]] - o_tri
    tet_v6 = np.sum(a0 * np.cross(b0, c0_t), axis=1)
    vols_vox = np.bincount(t_oid, weights=tet_v6, minlength=n_obj) / 6.0
    mom = _scatter_add_3d(t_oid, tet_v6[:, None] * (a0 + b0 + c0_t), n_obj)
    cents_vox = origins + mom / np.maximum(24.0 * vols_vox[:, None], 1e-9)
    return vols_vox, cents_vox


def run_mesh_estimator(
    decoded_vols: dict[str, np.ndarray],
    grads_db: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    mesh_db: dict[str, dict[str, Any]],
    human_db: dict[str, list[np.ndarray]],
    gt: dict[str, Any],
    scale: float = 1.0,
    jitter_seed: int | None = None,
) -> tuple[dict[str, Any], dict[str, float]]:
    smooth_w = 0.18 * scale
    snap_r = 0.22 * scale
    prior_sigma_ratio = 0.65 * scale
    rng = np.random.default_rng(jitter_seed) if jitter_seed is not None else None

    cal = gt["calibration"]
    min_vol_um3 = float(cal["min_volume_um3"])
    r_xy_max = float(cal["z_occlusion_r_xy_max_um"])
    dz_min = float(cal["z_occlusion_dz_min_um"])
    th = gt["thresholds"]

    embryos_out: dict[str, dict[str, Any]] = {}
    nuc_pix_all: list[np.ndarray] = []
    bg_pix_all: list[np.ndarray] = []

    for eid in EXPECTED_EMBRYOS:
        vol_img = decoded_vols[eid]
        grad_x, grad_y, grad_z = grads_db[eid]

        if scale == 1.0 and jitter_seed is None:
            fg_u = np.zeros_like(vol_img, dtype=bool)
            for m in human_db[eid]:
                if int(m.sum()) * VOX_UM3 >= min_vol_um3:
                    fg_u |= (m > 0)
            nuc_pix_all.append(vol_img[fg_u])
            roi = np.zeros_like(fg_u)
            roi[:, 20:140, 20:140] = True
            bg_pix_all.append(vol_img[roi & (~fg_u)])

        vols_vox, cents_vox = evaluate_batched_embryo_mesh(
            mesh_db[eid], grad_x, grad_y, grad_z,
            smooth_w=smooth_w, snap_r=snap_r, prior_sigma_ratio=prior_sigma_ratio, rng=rng,
        )
        vols_all_um3 = vols_vox * VOX_UM3
        keep = vols_all_um3 >= min_vol_um3
        vols_um3 = vols_all_um3[keep]
        c_arr = cents_vox[keep] * np.asarray([[DX_UM, DY_UM, DZ_UM]], dtype=np.float64)

        N = int(len(vols_um3))
        c_env = 0.5 * (np.min(c_arr, axis=0) + np.max(c_arr, axis=0))
        c_cm = np.mean(c_arr, axis=0)
        dipole_um = float(np.linalg.norm(c_cm - c_env))
        radii = np.linalg.norm(c_arr - c_env[None, :], axis=1)
        rad_cv = float(np.std(radii, ddof=0) / np.mean(radii))

        dx_m = c_arr[:, 0:1] - c_arr[None, :, 0]
        dy_m = c_arr[:, 1:2] - c_arr[None, :, 1]
        dz_m = np.abs(c_arr[:, 2:3] - c_arr[None, :, 2])
        rxy_m = np.hypot(dx_m, dy_m)
        iu = np.triu_indices(N, k=1)
        z_occ = int(np.sum((rxy_m[iu] <= r_xy_max) & (dz_m[iu] >= dz_min)))

        embryos_out[eid] = {
            "blastomere_3d_count": N,
            "z_stacked_occlusion_pair_count": z_occ,
            "median_nuclear_volume_um3": round(float(np.median(vols_um3)), 2),
            "blastocoel_cavity_dipole_um": round(dipole_um, 4),
            "trophectoderm_shell_radial_cv": round(rad_cv, 4),
        }

    pred = {
        "embryos": embryos_out,
        "cohort_summary": {
            "total_blastomere_3d_count": sum(v["blastomere_3d_count"] for v in embryos_out.values()),
            "large_nucleus_embryo_ids": [
                e for e in EXPECTED_EMBRYOS if embryos_out[e]["median_nuclear_volume_um3"] >= th["median_nuclear_volume_um3_min"]
            ],
            "eccentric_blastocoel_embryo_ids": [
                e for e in EXPECTED_EMBRYOS if embryos_out[e]["blastocoel_cavity_dipole_um"] >= th["blastocoel_cavity_dipole_um_min"]
            ],
            "high_radial_dispersion_embryo_ids": [
                e for e in EXPECTED_EMBRYOS if embryos_out[e]["trophectoderm_shell_radial_cv"] >= th["trophectoderm_shell_radial_cv_min"]
            ],
        },
    }

    stats: dict[str, float] = {}
    if scale == 1.0 and jitter_seed is None:
        nc = np.concatenate(nuc_pix_all)
        bc = np.concatenate(bg_pix_all)
        m1, m2 = float(np.mean(nc)), float(np.mean(bc))
        v1, v2 = float(np.var(nc, ddof=1)), float(np.var(bc, ddof=1))
        t_w = (m1 - m2) / math.sqrt(v1 / len(nc) + v2 / len(bc))
        stats["welch_t_3d_nuc_vs_bg"] = round(t_w, 2)
        stats["mean_nuc_intensity_u8"] = round(m1, 2)
        stats["mean_bg_intensity_u8"] = round(m2, 2)
    return pred, stats


def max_tol_ratio(pred: dict[str, Any], ref: dict[str, Any], tols: dict[str, Any]) -> tuple[float, int]:
    max_r = 0.0
    discrete_flips = 0
    for eid in EXPECTED_EMBRYOS:
        pe, re = pred["embryos"][eid], ref["embryos"][eid]
        if pe["blastomere_3d_count"] != re["blastomere_3d_count"]:
            discrete_flips += 1
        if pe["z_stacked_occlusion_pair_count"] != re["z_stacked_occlusion_pair_count"]:
            discrete_flips += 1
        for k in ("median_nuclear_volume_um3", "blastocoel_cavity_dipole_um", "trophectoderm_shell_radial_cv"):
            r = abs(float(pe[k]) - float(re[k])) / float(tols[k])
            if r > max_r:
                max_r = r
    for sk in ("large_nucleus_embryo_ids", "eccentric_blastocoel_embryo_ids", "high_radial_dispersion_embryo_ids"):
        if set(pred["cohort_summary"][sk]) != set(ref["cohort_summary"][sk]):
            discrete_flips += 1
    return max_r, discrete_flips


def check_reward(gt: dict[str, Any], pred: dict[str, Any]) -> int:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(pred, tf)
        p = Path(tf.name)
    try:
        rew, _ = evaluate.evaluate_prediction(gt, p)
        return rew
    finally:
        p.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    args = ap.parse_args()

    assets_dir = resolve_assets_dir(args.assets_dir or args.workspace)
    assert "cv2" not in sys.modules, "cv2 must never be imported!"

    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    human_db = load_human_3d_masks()
    decoded_vols = {eid: decode_mp4_zero_cv2(assets_dir / f"{eid}.mp4") for eid in EXPECTED_EMBRYOS}
    grads_db = {
        eid: (lambda gz, gy, gx: (gx, gy, gz))(*np.gradient(decoded_vols[eid]))
        for eid in EXPECTED_EMBRYOS
    }
    mesh_db = {
        eid: extract_batched_embryo_3d_meshes(masks)
        for eid, masks in human_db.items()
    }
    tols = gt["tolerances"]

    pred_100, stats_100 = run_mesh_estimator(decoded_vols, grads_db, mesh_db, human_db, gt, scale=1.00)
    pred_085, _ = run_mesh_estimator(decoded_vols, grads_db, mesh_db, human_db, gt, scale=0.85)
    pred_115, _ = run_mesh_estimator(decoded_vols, grads_db, mesh_db, human_db, gt, scale=1.15)

    rew_100 = check_reward(gt, pred_100)
    rew_085 = check_reward(gt, pred_085)
    rew_115 = check_reward(gt, pred_115)

    m2_vs_gt, flips_gt = max_tol_ratio(pred_100, gt, tols)
    sh_085, flips_085 = max_tol_ratio(pred_085, pred_100, tols)
    sh_115, flips_115 = max_tol_ratio(pred_115, pred_100, tols)
    max_pert = max(sh_085, sh_115)
    tot_flips = flips_gt + flips_085 + flips_115

    pred_j1, _ = run_mesh_estimator(decoded_vols, grads_db, mesh_db, human_db, gt, scale=1.00, jitter_seed=202611)
    pred_j2, _ = run_mesh_estimator(decoded_vols, grads_db, mesh_db, human_db, gt, scale=1.00, jitter_seed=202612)
    rew_j1, rew_j2 = check_reward(gt, pred_j1), check_reward(gt, pred_j2)
    jit1, jflips1 = max_tol_ratio(pred_j1, gt, tols)
    jit2, jflips2 = max_tol_ratio(pred_j2, gt, tols)
    max_jit = max(jit1, jit2)
    jflips = jflips1 + jflips2

    assert "cv2" not in sys.modules
    assert rew_100 == 1 and rew_085 == 1 and rew_115 == 1, f"M2 rewards {[rew_085, rew_100, rew_115]}"
    assert tot_flips == 0, f"Discrete flips: {tot_flips}"
    assert m2_vs_gt <= 0.35, f"max_M2_vs_GT = {m2_vs_gt:.4f}x > 0.35x"
    assert max_pert <= 0.25, f"max_+-15%_shift = {max_pert:.4f}x > 0.25x"
    assert rew_j1 == 1 and rew_j2 == 1 and jflips == 0 and max_jit <= 0.45, (
        f"3D jitter failed: rewards={[rew_j1, rew_j2]}, flips={jflips}, max_jit={max_jit:.4f}"
    )

    print(json.dumps({
        "assets_dir": str(assets_dir),
        "zero_cv2_verified": ("cv2" not in sys.modules),
        "reconciled_3d_blastomeres": f"{pred_100['cohort_summary']['total_blastomere_3d_count']}/{gt['cohort_summary']['total_blastomere_3d_count']}",
        "rewards_scale_085_100_115": [rew_085, rew_100, rew_115],
        "max_M2_vs_GT_tol": round(m2_vs_gt, 4),
        "max_pm15pct_shift_tol": round(max_pert, 4),
        "discrete_flips_pm15pct": tot_flips,
        "boundary_jitter_3d_pm025vox_rewards": [rew_j1, rew_j2],
        "boundary_jitter_3d_max_tol": round(max_jit, 4),
        "boundary_jitter_3d_flips": jflips,
        **stats_100,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
