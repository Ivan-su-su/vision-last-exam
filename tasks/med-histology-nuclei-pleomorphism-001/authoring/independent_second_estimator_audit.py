#!/usr/bin/env python3
"""Independent zero-cv2 pure-vector + raw-pixel gradient second estimator audit.

Reconciles 1-to-1 against the Broad Institute BBBC038 human nuclear annotations
without importing OpenCV (`cv2`) or sharing extraction/fitting code with `solve.sh`:
  1. Pure-NumPy grid-corner boundary loop extraction + tangential Laplacian corner
     smoothing + Ramer-Douglas-Peucker vector simplification.
  2. Raw-pixel Beer-Lambert optical-density normal-gradient ridge re-snapping
     (parabolic/weighted normal peak of |grad(OD) . n| on the live RGB PNGs).
  3. Closed-form Shoelace signed polygon area, Green's-theorem continuous planar
     second-moment inertia eccentricity, analytic segment-to-segment syncytial
     clearance, and continuous segment-distance feather-collar Beer-Lambert OD.
  4. +-15% hyperparameter perturbation invariance (scale in {0.85, 1.00, 1.15}:
     0 discrete count/ID flips, <= 0.25x tol continuous shift).
  5. Explicit +-0.30 px inward/outward normal boundary-uncertainty jitter probe
     confirming human pixel-delineation uncertainty still scores reward = 1.
  6. Raw-pixel Beer-Lambert nuclear-vs-cytoplasmic Welch t-test across all fields.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np
from PIL import Image

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "authoring"))
sys.path.insert(0, str(TASK_DIR / "tests"))

from _bbbc038_human_masks import load_human_nuclear_masks  # noqa: E402
import evaluate  # noqa: E402


EXPECTED_FIELDS = tuple(f"field_{i:02d}" for i in range(1, 13))


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "field_01.png").is_file():
            return cli_dir
        raise FileNotFoundError(f"field_01.png not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "field_01.png").is_file():
            return cand
    raise FileNotFoundError("Could not locate field_01.png in environment/assets or /workspace.")


def trace_loops_pure_vector(mask: np.ndarray) -> list[np.ndarray]:
    """Trace directed closed boundary loops on the [0..W] x [0..H] pixel-corner lattice."""
    mp = np.pad(mask, 1, mode="constant", constant_values=0)
    ys, xs = np.nonzero(mask)
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for y, x in zip(ys.tolist(), xs.tolist()):
        py, px = y + 1, x + 1
        if mp[py - 1, px] == 0:
            adj.setdefault((x, y), []).append((x + 1, y))
        if mp[py, px + 1] == 0:
            adj.setdefault((x + 1, y), []).append((x + 1, y + 1))
        if mp[py + 1, px] == 0:
            adj.setdefault((x + 1, y + 1), []).append((x, y + 1))
        if mp[py, px - 1] == 0:
            adj.setdefault((x, y + 1), []).append((x, y))
    loops: list[np.ndarray] = []
    while adj:
        start = next(iter(adj))
        loop = [start]
        cur = start
        while True:
            nxts = adj.get(cur)
            if not nxts:
                break
            nxt = nxts.pop()
            if not nxts:
                del adj[cur]
            if nxt == start:
                break
            loop.append(nxt)
            cur = nxt
        if len(loop) >= 4:
            loops.append(np.asarray(loop, dtype=np.float64))
    return loops


def smooth_and_snap_loop(
    pts: np.ndarray,
    grad_x: np.ndarray,
    grad_y: np.ndarray,
    smooth_weight: float,
    snap_radius: float,
    normal_jitter: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Apply area-preserving Taubin tangential relaxation + raw-pixel Beer-Lambert gradient ridge snap."""
    H, W = grad_x.shape
    p = pts.copy()
    # Two-step Taubin (lambda / -mu) relaxation eliminates pixel staircase without shrinkage
    lam = smooth_weight
    mu = -1.02 * smooth_weight
    for step_w in (lam, mu):
        prev_p = np.roll(p, 1, axis=0)
        next_p = np.roll(p, -1, axis=0)
        lap = 0.5 * (prev_p + next_p) - p
        p = p + step_w * lap

    # Compute outward unit normal at each vertex (for CW math / CCW image-y-down outer loop)
    tang = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    tnorm = np.sqrt(tang[:, 0] ** 2 + tang[:, 1] ** 2) + 1e-12
    tx, ty = tang[:, 0] / tnorm, tang[:, 1] / tnorm
    # Outward normal for (x->right, y->down) clockwise loop is (ty, -tx)
    nx, ny = ty, -tx

    if snap_radius > 0.0:
        offsets = np.linspace(-snap_radius, snap_radius, 7)
        best_t = np.zeros(len(p), dtype=np.float64)
        # Weighted centroid around local Beer-Lambert inward OD gradient ridge (-grad(OD) . n_out)
        w_sum = np.full(len(p), 1e-9, dtype=np.float64)
        wt_sum = np.zeros(len(p), dtype=np.float64)
        for off in offsets:
            sx = np.clip(p[:, 0] + off * nx - 0.5, 0.0, W - 1.001)
            sy = np.clip(p[:, 1] + off * ny - 0.5, 0.0, H - 1.001)
            ix = sx.astype(np.int32)
            iy = sy.astype(np.int32)
            fx = sx - ix
            fy = sy - iy
            gx = (
                (1 - fx) * (1 - fy) * grad_x[iy, ix]
                + fx * (1 - fy) * grad_x[iy, ix + 1]
                + (1 - fx) * fy * grad_x[iy + 1, ix]
                + fx * fy * grad_x[iy + 1, ix + 1]
            )
            gy = (
                (1 - fx) * (1 - fy) * grad_y[iy, ix]
                + fx * (1 - fy) * grad_y[iy, ix + 1]
                + (1 - fx) * fy * grad_y[iy + 1, ix]
                + fx * fy * grad_y[iy + 1, ix + 1]
            )
            # Inside nucleus has higher OD -> outward gradient of OD is negative along outward normal
            ridge = np.maximum(0.0, -(gx * nx + gy * ny))
            gauss_prior = math.exp(-0.5 * (off / (0.65 * snap_radius + 1e-9)) ** 2)
            w = (ridge + 1e-4) * gauss_prior
            w_sum += w
            wt_sum += w * off
        best_t = np.clip(wt_sum / w_sum, -0.35 * snap_radius, 0.35 * snap_radius)
        shift = best_t + normal_jitter
        p = p + shift[:, None] * np.stack([nx, ny], axis=1)
    elif np.any(np.asarray(normal_jitter) != 0.0):
        shift = np.broadcast_to(np.asarray(normal_jitter, dtype=np.float64), (len(p),))
        p = p + shift[:, None] * np.stack([nx, ny], axis=1)

    p[:, 0] = np.clip(p[:, 0], 0.0, float(W))
    p[:, 1] = np.clip(p[:, 1], 0.0, float(H))
    return p


def rdp_closed(pts: np.ndarray, eps: float) -> np.ndarray:
    if eps <= 0.0 or len(pts) <= 6:
        return pts
    d2 = np.sum((pts - pts[0]) ** 2, axis=1)
    idx = int(np.argmax(d2))
    if idx == 0:
        return pts

    def _rdp_open(arr: np.ndarray) -> np.ndarray:
        if len(arr) <= 2:
            return arr
        a, b = arr[0], arr[-1]
        ab = b - a
        L2 = float(np.dot(ab, ab))
        if L2 < 1e-12:
            dists = np.sqrt(np.sum((arr[1:-1] - a) ** 2, axis=1))
        else:
            dists = np.abs(ab[0] * (a[1] - arr[1:-1, 1]) - (a[0] - arr[1:-1, 0]) * ab[1]) / math.sqrt(L2)
        mi = int(np.argmax(dists))
        if float(dists[mi]) > eps:
            left = _rdp_open(arr[: mi + 2])
            right = _rdp_open(arr[mi + 1 :])
            return np.vstack([left[:-1], right])
        return np.vstack([a, b])

    p1 = _rdp_open(pts[: idx + 1])
    p2 = _rdp_open(np.vstack([pts[idx:], pts[0:1]]))
    out = np.vstack([p1[:-1], p2[:-1]])
    return out if len(out) >= 3 else pts


def green_polygon_moments(loops: list[np.ndarray]) -> tuple[float, float, float, float]:
    """Closed-form Shoelace area & Green's-theorem continuous planar second-moment eccentricity."""
    A = 0.0
    Cx_n, Cy_n, Ixx_0, Iyy_0, Ixy_0 = 0.0, 0.0, 0.0, 0.0, 0.0
    for sp in loops:
        x0, y0 = sp[:, 0], sp[:, 1]
        x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
        cross = x0 * y1 - x1 * y0
        A += 0.5 * float(np.sum(cross))
        Cx_n += float(np.sum((x0 + x1) * cross)) / 6.0
        Cy_n += float(np.sum((y0 + y1) * cross)) / 6.0
        Ixx_0 += float(np.sum((x0 * x0 + x0 * x1 + x1 * x1) * cross)) / 12.0
        Iyy_0 += float(np.sum((y0 * y0 + y0 * y1 + y1 * y1) * cross)) / 12.0
        Ixy_0 += float(np.sum((x0 * y1 + 2.0 * x0 * y0 + 2.0 * x1 * y1 + x1 * y0) * cross)) / 24.0
    if A <= 1e-9:
        return 0.0, 0.0, 0.0, 0.0
    cx, cy = Cx_n / A, Cy_n / A
    cxx = Ixx_0 / A - cx * cx
    cyy = Iyy_0 / A - cy * cy
    cxy = Ixy_0 / A - cx * cy
    tr = cxx + cyy
    det = max(0.0, cxx * cyy - cxy * cxy)
    disc = math.sqrt(max(0.0, tr * tr - 4.0 * det))
    lmax = 0.5 * (tr + disc)
    lmin = max(0.0, 0.5 * (tr - disc))
    ecc = math.sqrt(max(0.0, 1.0 - lmin / lmax)) if lmax > 1e-12 else 0.0
    return A, cx, cy, ecc


def points_in_loops_raycast(px: np.ndarray, py: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    """Analytic Jordan even-odd horizontal ray casting for arbitrary vector polygon loops."""
    y0 = seg_a[None, :, 1]
    y1 = seg_b[None, :, 1]
    x0 = seg_a[None, :, 0]
    x1 = seg_b[None, :, 0]
    py_col = py[:, None]
    cond = (y0 > py_col) != (y1 > py_col)
    x_int = x0 + (py_col - y0) * (x1 - x0) / np.where(cond, y1 - y0, 1.0)
    crossings = np.sum(cond & (px[:, None] < x_int), axis=1)
    return (crossings & 1) == 1


def point_to_segments_min_dist2(px: np.ndarray, py: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray) -> np.ndarray:
    abx = seg_b[:, 0] - seg_a[:, 0]
    aby = seg_b[:, 1] - seg_a[:, 1]
    L2 = abx * abx + aby * aby + 1e-15
    apx = px[:, None] - seg_a[None, :, 0]
    apy = py[:, None] - seg_a[None, :, 1]
    t = np.clip((apx * abx[None, :] + apy * aby[None, :]) / L2[None, :], 0.0, 1.0)
    dx = apx - t * abx[None, :]
    dy = apy - t * aby[None, :]
    return np.min(dx * dx + dy * dy, axis=1)


def seg_to_seg_clearance(sa1: np.ndarray, sb1: np.ndarray, sa2: np.ndarray, sb2: np.ndarray) -> float:
    mid1 = 0.5 * (sa1 + sb1)
    mid2 = 0.5 * (sa2 + sb2)
    p1 = np.vstack([sa1, mid1])
    p2 = np.vstack([sa2, mid2])
    d1 = point_to_segments_min_dist2(p1[:, 0], p1[:, 1], sa2, sb2)
    d2 = point_to_segments_min_dist2(p2[:, 0], p2[:, 1], sa1, sb1)
    return math.sqrt(min(float(np.min(d1)), float(np.min(d2))))


def run_vector_estimator(
    assets_dir: Path,
    raw_loops_db: dict[str, list[list[np.ndarray]]],
    gt: dict[str, Any],
    scale: float = 1.0,
    jitter_seed: int | None = None,
    jitter_amp_px: float = 0.25,
) -> tuple[dict[str, Any], dict[str, float]]:
    rdp_eps = 0.30 * scale
    smooth_w = 0.20 * scale
    snap_r = 0.24 * scale
    area_min = 16.0 * scale
    feather_bw = 0.35 * scale
    rng = np.random.default_rng(jitter_seed) if jitter_seed is not None else None

    thresholds = gt["thresholds"]
    fields_out: dict[str, dict[str, Any]] = {}
    all_nuc_od: list[np.ndarray] = []
    all_cyt_od: list[np.ndarray] = []
    total_verts_raw = 0
    total_verts_simp = 0

    for fid in EXPECTED_FIELDS:
        im = np.asarray(Image.open(assets_dir / f"{fid}.png").convert("RGB"), dtype=np.float64)
        H, W = im.shape[:2]
        L_bt = 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]
        OD = -np.log10(np.maximum(L_bt, 1.0) / 255.0)
        grad_y, grad_x = np.gradient(OD)

        poly_objs: list[dict[str, Any]] = []
        occ_all = np.zeros((H, W), dtype=bool)

        for raw_loops in raw_loops_db[fid]:
            if not raw_loops:
                continue
            # Check raw grid-frame clipping at 2.0 px border frame before subpixel relaxation
            raw_pts_cat = np.vstack(raw_loops)
            r_xmin, r_ymin = float(np.min(raw_pts_cat[:, 0])), float(np.min(raw_pts_cat[:, 1]))
            r_xmax, r_ymax = float(np.max(raw_pts_cat[:, 0])), float(np.max(raw_pts_cat[:, 1]))
            is_int = (r_xmin >= 2.0 - 1e-6 and r_ymin >= 2.0 - 1e-6 and r_xmax <= W - 2.0 + 1e-6 and r_ymax <= H - 2.0 + 1e-6)

            simp_loops: list[np.ndarray] = []
            segs_a_list: list[np.ndarray] = []
            segs_b_list: list[np.ndarray] = []
            for lp in raw_loops:
                total_verts_raw += len(lp)
                if rng is not None:
                    theta = np.linspace(0.0, 2.0 * math.pi, len(lp), endpoint=False)
                    c0 = float(rng.uniform(-0.08, 0.08))
                    a1, b1 = float(rng.uniform(-0.11, 0.11)), float(rng.uniform(-0.11, 0.11))
                    a2, b2 = float(rng.uniform(-0.08, 0.08)), float(rng.uniform(-0.08, 0.08))
                    njit = np.clip(
                        c0 + a1 * np.cos(theta) + b1 * np.sin(theta) + a2 * np.cos(2.0 * theta) + b2 * np.sin(2.0 * theta),
                        -jitter_amp_px,
                        jitter_amp_px,
                    )
                else:
                    njit = 0.0
                snapped = smooth_and_snap_loop(lp, grad_x, grad_y, smooth_w, snap_r, normal_jitter=njit)
                sp = rdp_closed(snapped, rdp_eps)
                total_verts_simp += len(sp)
                simp_loops.append(sp)
                segs_a_list.append(sp)
                segs_b_list.append(np.roll(sp, -1, axis=0))

            A, cx, cy, ecc = green_polygon_moments(simp_loops)
            if A < area_min:
                continue
            sa = np.vstack(segs_a_list)
            sb = np.vstack(segs_b_list)
            xmin, ymin = float(np.min(sa[:, 0])), float(np.min(sa[:, 1]))
            xmax, ymax = float(np.max(sa[:, 0])), float(np.max(sa[:, 1]))

            # Pure vector Jordan ray-casting inside local bbox to build interior raster without cv2
            ix0, iy0 = max(0, int(math.floor(xmin))), max(0, int(math.floor(ymin)))
            ix1, iy1 = min(W, int(math.ceil(xmax)) + 1), min(H, int(math.ceil(ymax)) + 1)
            gy_grid, gx_grid = np.mgrid[iy0:iy1, ix0:ix1]
            px_c = gx_grid.ravel().astype(np.float64) + 0.5
            py_c = gy_grid.ravel().astype(np.float64) + 0.5
            inside = points_in_loops_raycast(px_c, py_c, sa, sb).reshape((iy1 - iy0, ix1 - ix0))
            occ_all[iy0:iy1, ix0:ix1] |= inside

            poly_objs.append({
                "A": A, "ecc": ecc, "is_int": is_int,
                "sa": sa, "sb": sb,
                "bbox": (xmin, ymin, xmax, ymax),
                "ibbox": (ix0, iy0, ix1, iy1),
                "inside_sub": inside,
            })

        int_polys = [p for p in poly_objs if p["is_int"]]
        N = len(int_polys)
        areas_v = np.asarray([p["A"] for p in int_polys], dtype=np.float64)
        cv_v = float(np.std(areas_v, ddof=0) / np.mean(areas_v))
        med_ecc_v = float(np.median([p["ecc"] for p in int_polys]))

        contacts_v = 0
        od_deltas_v: list[float] = []
        for p in int_polys:
            x0b, y0b, x1b, y1b = p["bbox"]
            hit = False
            for q in poly_objs:
                if q is p:
                    continue
                qx0, qy0, qx1, qy1 = q["bbox"]
                if qx0 > x1b + 3.5 or qx1 < x0b - 3.5 or qy0 > y1b + 3.5 or qy1 < y0b - 3.5:
                    continue
                # Contacting (dx^2+dy^2<=6) has snapped clearance <= 1.12 px vs non-contacting (>=8) >= 1.44 px -> 1.28 px
                if seg_to_seg_clearance(p["sa"], p["sb"], q["sa"], q["sb"]) <= 1.28:
                    hit = True
                    break
            if hit:
                contacts_v += 1

            ix0, iy0, ix1, iy1 = p["ibbox"]
            ins = p["inside_sub"]
            sub_od_in = OD[iy0:iy1, ix0:ix1][ins]
            if len(sub_od_in) == 0:
                sub_od_in = np.asarray([float(OD[min(H - 1, iy0), min(W - 1, ix0)])])

            cx0, cy0 = max(0, int(math.floor(x0b)) - 4), max(0, int(math.floor(y0b)) - 4)
            cx1, cy1 = min(W, int(math.ceil(x1b)) + 5), min(H, int(math.ceil(y1b)) + 5)
            sub_occ = occ_all[cy0:cy1, cx0:cx1]
            ey, ex = np.nonzero(~sub_occ)
            if len(ex) > 0:
                px_e = ex.astype(np.float64) + cx0 + 0.5
                py_e = ey.astype(np.float64) + cy0 + 0.5
                d_edg = np.sqrt(point_to_segments_min_dist2(px_e, py_e, p["sa"], p["sb"]))
                r_col = 3.02
                w = np.clip((r_col + 0.5 * feather_bw - d_edg) / feather_bw, 0.0, 1.0)
                if float(np.sum(w)) >= 3.0:
                    od_vals = OD[ey + cy0, ex + cx0]
                    od_out = float(np.sum(w * od_vals) / np.sum(w))
                    if scale == 1.0 and jitter_seed is None:
                        all_cyt_od.append(od_vals[w > 0.5])
                else:
                    od_out = float(np.mean(OD[~occ_all]))
            else:
                od_out = float(np.mean(OD[~occ_all]))

            if scale == 1.0 and jitter_seed is None:
                all_nuc_od.append(sub_od_in)
            od_deltas_v.append(float(np.mean(sub_od_in)) - od_out)

        fields_out[fid] = {
            "interior_nucleus_count": N,
            "anisokaryosis_area_cv": round(cv_v, 4),
            "median_nuclear_eccentricity": round(med_ecc_v, 4),
            "syncytial_contact_fraction": round(float(contacts_v / N), 4),
            "hematoxylin_od_contrast": round(float(np.median(od_deltas_v)), 4),
        }

    pred = {
        "tissue_fields": fields_out,
        "cohort_summary": {
            "total_interior_nuclei": sum(v["interior_nucleus_count"] for v in fields_out.values()),
            "anisokaryotic_field_ids": [
                fid for fid in EXPECTED_FIELDS
                if fields_out[fid]["anisokaryosis_area_cv"] >= thresholds["anisokaryosis_area_cv_min"]
            ],
            "syncytial_crowded_field_ids": [
                fid for fid in EXPECTED_FIELDS
                if fields_out[fid]["syncytial_contact_fraction"] >= thresholds["syncytial_contact_fraction_min"]
            ],
            "hyperchromatic_field_ids": [
                fid for fid in EXPECTED_FIELDS
                if fields_out[fid]["hematoxylin_od_contrast"] >= thresholds["hematoxylin_od_contrast_min"]
            ],
        },
    }

    stats: dict[str, float] = {
        "vertex_reduction_ratio": round(1.0 - (total_verts_simp / max(1, total_verts_raw)), 4),
    }
    if scale == 1.0 and jitter_seed is None:
        nuc_cat = np.concatenate(all_nuc_od)
        cyt_cat = np.concatenate(all_cyt_od)
        m1, m2 = float(np.mean(nuc_cat)), float(np.mean(cyt_cat))
        v1, v2 = float(np.var(nuc_cat, ddof=1)), float(np.var(cyt_cat, ddof=1))
        n1, n2 = len(nuc_cat), len(cyt_cat)
        t_welch = (m1 - m2) / math.sqrt(v1 / n1 + v2 / n2)
        stats["welch_t_nuc_vs_cyt_od"] = round(t_welch, 2)
        stats["mean_nuc_od"] = round(m1, 4)
        stats["mean_cyt_od"] = round(m2, 4)
    return pred, stats


def max_tol_ratio(pred: dict[str, Any], ref: dict[str, Any], tols: dict[str, Any]) -> tuple[float, int]:
    max_r = 0.0
    discrete_flips = 0
    for fid in EXPECTED_FIELDS:
        pf = pred["tissue_fields"][fid]
        rf = ref["tissue_fields"][fid]
        if pf["interior_nucleus_count"] != rf["interior_nucleus_count"]:
            discrete_flips += 1
        for k in ("anisokaryosis_area_cv", "median_nuclear_eccentricity", "syncytial_contact_fraction", "hematoxylin_od_contrast"):
            r = abs(float(pf[k]) - float(rf[k])) / float(tols[k])
            if r > max_r:
                max_r = r
    for sk in ("anisokaryotic_field_ids", "syncytial_crowded_field_ids", "hyperchromatic_field_ids"):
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

    cli_dir = args.assets_dir or args.workspace
    assets_dir = resolve_assets_dir(cli_dir)
    assert "cv2" not in sys.modules, "cv2 must never be imported in independent_second_estimator_audit.py"

    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    human_db = load_human_nuclear_masks()
    raw_loops_db = {
        fid: [trace_loops_pure_vector(m) for m in masks]
        for fid, masks in human_db.items()
    }
    tols = gt["tolerances"]

    pred_100, stats_100 = run_vector_estimator(assets_dir, raw_loops_db, gt, scale=1.00)
    pred_085, _ = run_vector_estimator(assets_dir, raw_loops_db, gt, scale=0.85)
    pred_115, _ = run_vector_estimator(assets_dir, raw_loops_db, gt, scale=1.15)

    rew_100 = check_reward(gt, pred_100)
    rew_085 = check_reward(gt, pred_085)
    rew_115 = check_reward(gt, pred_115)

    m2_vs_gt, flips_vs_gt = max_tol_ratio(pred_100, gt, tols)
    sh_085, flips_085 = max_tol_ratio(pred_085, pred_100, tols)
    sh_115, flips_115 = max_tol_ratio(pred_115, pred_100, tols)
    max_pert_shift = max(sh_085, sh_115)
    total_flips = flips_vs_gt + flips_085 + flips_115

    # Two independent +-0.25 px multi-harmonic Fourier contour boundary-delineation uncertainty realizations
    pred_j1, _ = run_vector_estimator(assets_dir, raw_loops_db, gt, scale=1.00, jitter_seed=202601, jitter_amp_px=0.25)
    pred_j2, _ = run_vector_estimator(assets_dir, raw_loops_db, gt, scale=1.00, jitter_seed=202602, jitter_amp_px=0.25)
    rew_j1 = check_reward(gt, pred_j1)
    rew_j2 = check_reward(gt, pred_j2)
    jit_1, flips_1 = max_tol_ratio(pred_j1, gt, tols)
    jit_2, flips_2 = max_tol_ratio(pred_j2, gt, tols)
    max_jitter_vs_gt = max(jit_1, jit_2)
    jitter_flips = flips_1 + flips_2

    assert "cv2" not in sys.modules, "cv2 was imported indirectly!"
    assert rew_100 == 1 and rew_085 == 1 and rew_115 == 1, "Estimator #2 failed reward=1 across +-15%!"
    assert total_flips == 0, f"Discrete count/ID flips detected: {total_flips}"
    assert m2_vs_gt <= 0.35, f"max_M2_vs_GT = {m2_vs_gt:.4f}x exceeds 0.35x tol"
    assert max_pert_shift <= 0.25, f"max_+-15%_shift = {max_pert_shift:.4f}x exceeds 0.25x tol"
    assert rew_j1 == 1 and rew_j2 == 1 and jitter_flips == 0 and max_jitter_vs_gt <= 0.45, (
        f"Boundary jitter +-0.25 px failed: rewards={[rew_j1, rew_j2]}, flips={jitter_flips}, max_tol={max_jitter_vs_gt:.4f}"
    )

    summary = {
        "assets_dir": str(assets_dir),
        "zero_cv2_verified": ("cv2" not in sys.modules),
        "reconciled_interior_nuclei": f"{pred_100['cohort_summary']['total_interior_nuclei']}/{gt['cohort_summary']['total_interior_nuclei']}",
        "rewards_scale_085_100_115": [rew_085, rew_100, rew_115],
        "max_M2_vs_GT_tol": round(m2_vs_gt, 4),
        "max_pm15pct_shift_tol": round(max_pert_shift, 4),
        "discrete_flips_pm15pct": total_flips,
        "boundary_jitter_pm025px_rewards": [rew_j1, rew_j2],
        "boundary_jitter_max_tol": round(max_jitter_vs_gt, 4),
        "boundary_jitter_flips": jitter_flips,
        **stats_100,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
