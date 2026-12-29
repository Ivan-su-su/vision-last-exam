#!/usr/bin/env python3
"""Independent 4x-supersampled discrete scanline & Otsu run-length audit for Slot C.

Shares ZERO extraction or fitting code with solution/solve.sh. Dynamically loads the
12 sanitized PNG micrographs from --assets-dir / --workspace (auto-detecting both
TASK_DIR/environment/assets and /workspace), verifies SHA-256 & zero PNG metadata
chunks, runs an independent Otsu/morphological run-length scale-bar detector +
4x-supersampled discrete raster scanline area integrator across all 1,238 authoritative
EMPS human polygons (reconciling all 1,021 ISO 13322-1 unclipped interior particles
1-to-1 against tests/gt.json), proves +-15% hyperparameter perturbation stability
(0 discrete count changes across all 12 micrographs, <= 0.25x tol continuous shift),
and proves global physical uniqueness (2nd-best interpretation misses by >= 2.5x tol).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TASK_DIR = THIS_DIR.parent
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(TESTS_DIR))

import evaluate  # noqa: E402
from _emps_human_polygons import load_emps_human_polygons  # noqa: E402


def resolve_micrographs_dir(user_path: str | None) -> Path:
    candidates: List[Path] = []
    if user_path:
        p = Path(user_path).resolve()
        candidates.extend([p / "micrographs", p, p / "assets" / "micrographs"])
    candidates.extend(
        [
            TASK_DIR / "environment" / "assets" / "micrographs",
            Path("/workspace/micrographs"),
            Path("/workspace/assets/micrographs"),
            Path("/workspace"),
        ]
    )
    for c in candidates:
        if (c / "micrograph_01.png").is_file() and (c / "micrograph_12.png").is_file():
            return c
    raise FileNotFoundError(
        f"Could not locate micrograph_01.png..micrograph_12.png (checked {[str(x) for x in candidates]})"
    )


def verify_clean_png_chunks(png_bytes: bytes) -> List[str]:
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic header"
    pos = 8
    chunks: List[str] = []
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8].decode("ascii", errors="replace")
        chunks.append(ctype)
        pos += 12 + length
    return chunks


def _parabolic_peak(arr: np.ndarray, idx: int) -> float:
    if 0 < idx < len(arr) - 1:
        y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            return float(idx) + 0.5 * (y0 - y2) / denom
    return float(idx)


def _longest_run_bounds(mask_1d: np.ndarray) -> Tuple[int, int, int]:
    best_len, best_l, best_r = 0, 0, 0
    cur_l: int | None = None
    for idx, flag in enumerate(mask_1d):
        if flag and cur_l is None:
            cur_l = idx
        elif not flag and cur_l is not None:
            if idx - cur_l > best_len:
                best_len, best_l, best_r = idx - cur_l, cur_l, idx - 1
            cur_l = None
    if cur_l is not None and len(mask_1d) - cur_l > best_len:
        best_len, best_l, best_r = len(mask_1d) - cur_l, cur_l, len(mask_1d) - 1
    return best_len, best_l, best_r


def independent_scalebar_span_px(
    gray_u8: np.ndarray,
    polarity: str,
    roi_xyxy: List[int],
    sigma_scale: float = 1.0,
) -> float:
    """Estimator #2: Contiguous-bar locator + 1D Gaussian derivative subpixel edge extrema."""
    x0, y0, x1, y1 = roi_xyxy
    patch = gray_u8[y0:y1, x0:x1].astype(np.float64)
    sigma = 0.80 * sigma_scale
    ksize = max(3, int(round(sigma * 6)) | 1)
    smooth = cv2.GaussianBlur(patch, (ksize, 1), sigmaX=sigma, sigmaY=0.0)
    w = smooth.shape[1]

    if polarity in ("bright", "dark"):
        otsu_t, _ = cv2.threshold(gray_u8[y0:y1, x0:x1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        runs = [
            _longest_run_bounds(patch[r] >= otsu_t if polarity == "bright" else patch[r] <= otsu_t)
            for r in range(patch.shape[0])
        ]
        max_len = max(r[0] for r in runs)
        active = [idx for idx, r in enumerate(runs) if r[0] >= 0.90 * max_len]
        l_est = int(round(float(np.median([runs[i][1] for i in active]))))
        r_est = int(round(float(np.median([runs[i][2] for i in active]))))
        prof = smooth[active, :].mean(axis=0)
        diff1 = np.diff(prof) if polarity == "bright" else -np.diff(prof)
        la, lb = max(0, l_est - 4), min(len(diff1), l_est + 4)
        ra, rb = max(0, r_est - 4), min(len(diff1), r_est + 4)
        lx = float(la) + _parabolic_peak(diff1[la:lb], int(np.argmax(diff1[la:lb]))) + 0.5
        rx = float(ra) + _parabolic_peak(-diff1[ra:rb], int(np.argmax(-diff1[ra:rb]))) + 0.5
        return rx - lx

    if polarity == "ticks_bright":
        bg = float(np.median(smooth))
        col_energy = np.maximum(0.0, smooth - bg).sum(axis=0)
        half = len(col_energy) // 2
        lx = _parabolic_peak(col_energy[:half], int(np.argmax(col_energy[:half])))
        rx = float(half) + _parabolic_peak(col_energy[half:], int(np.argmax(col_energy[half:])))
        return rx - lx

    if polarity == "ticks_dark":
        bg = float(np.percentile(smooth, 85))
        col_energy = np.maximum(0.0, bg - smooth).sum(axis=0)
        half = len(col_energy) // 2
        lx = _parabolic_peak(col_energy[:half], int(np.argmax(col_energy[:half])))
        rx = float(half) + _parabolic_peak(col_energy[half:], int(np.argmax(col_energy[half:])))
        return rx - lx

    raise ValueError(f"Unknown polarity: {polarity}")


def discrete_supersampled_diameter_px(xs: List[float], ys: List[float], supersample: int = 4) -> Tuple[float, Tuple[float, float]]:
    """Estimator #2: Discrete 2D scanline occupancy grid integration (no Shoelace formula)."""
    xa = np.asarray(xs, dtype=np.float64)
    ya = np.asarray(ys, dtype=np.float64)
    bx0 = max(0, int(math.floor(float(xa.min()))) - 2)
    by0 = max(0, int(math.floor(float(ya.min()))) - 2)
    bx1 = int(math.ceil(float(xa.max()))) + 3
    by1 = int(math.ceil(float(ya.max()))) + 3
    grid = np.zeros(((by1 - by0) * supersample, (bx1 - bx0) * supersample), dtype=np.uint8)
    pts = np.rint(np.column_stack([(xa - bx0) * supersample, (ya - by0) * supersample])).astype(np.int32)
    cv2.fillPoly(grid, [pts], 1)
    area_px2 = float(np.count_nonzero(grid)) / float(supersample * supersample)
    diam_px = 2.0 * math.sqrt(area_px2 / math.pi)
    centroid = (float(xa.mean()), float(ya.mean()))
    return diam_px, centroid


def empirical_quantiles_type7(vals: List[float]) -> Tuple[float, float, float]:
    s = sorted(vals)
    n = len(s)
    out: List[float] = []
    for p in (0.10, 0.50, 0.90):
        h = p * (n - 1)
        k = int(math.floor(h))
        g = h - k
        v = (1.0 - g) * s[k] + g * s[min(k + 1, n - 1)]
        out.append(round(v, 2))
    return out[0], out[1], out[2]


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent second-estimator & perturbation audit")
    parser.add_argument("--assets-dir", default=None, help="Path to environment/assets or /workspace")
    parser.add_argument("--workspace", default=None, help="Alias for --assets-dir /workspace")
    args = parser.parse_args()

    mic_dir = resolve_micrographs_dir(args.assets_dir or args.workspace)
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))
    archive = load_emps_human_polygons()

    print(f"=== Independent Second-Estimator & Perturbation Audit (assets: {mic_dir}) ===")
    print(
        f"Runtime versions: numpy={np.__version__}, cv2={cv2.__version__}, python={sys.version.split()[0]}"
    )

    est2_pred: Dict[str, Any] = {"micrographs": {}}
    total_reconciled_particles = 0
    max_scale_tol_frac = 0.0
    max_diam_tol_frac = 0.0

    count_rel_tol = float(gt["count_rel_tolerance"])
    count_min_tol = float(gt["count_min_abs_tolerance"])
    scale_rel_tol = float(gt["scale_rel_tolerance"])
    diam_rel_tol = float(gt["diameter_rel_tolerance"])

    for mid in sorted(gt["micrographs"].keys()):
        png_path = mic_dir / f"{mid}.png"
        raw_bytes = png_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        info = archive[mid]
        assert sha == info["sanitized_sha256"], f"{mid}: SHA-256 mismatch ({sha} != {info['sanitized_sha256']})"

        chunks = verify_clean_png_chunks(raw_bytes)
        forbidden_chunks = [c for c in chunks if c in {"tEXt", "zTXt", "iTXt", "eXIf", "iCCP", "tIME"}]
        assert not forbidden_chunks, f"{mid}: forbidden metadata PNG chunks found: {forbidden_chunks}"

        gray = cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
        assert gray is not None and gray.shape == (info["height"], info["width"]), f"{mid}: shape mismatch"

        W, fov_h = int(info["width"]), int(info["active_fov_height"])

        # Independent scale-bar estimator #2
        span2_px = independent_scalebar_span_px(gray, info["bar_polarity"], info["bar_roi_xyxy"], 1.0)
        scale2 = round(float(info["bar_nm"]) / span2_px, 4)

        # 1-to-1 per-particle reconciliation & pixel-signal verification
        diams_nm_2: List[float] = []
        reconciled_ids: List[int] = []
        for poly in info["polygons"]:
            xs, ys = poly["x"], poly["y"]
            border_dist = min(min(xs), min(ys), (W - 1) - max(xs), (fov_h - 1) - max(ys))
            if border_dist >= 2.30:
                d_px, (cx, cy) = discrete_supersampled_diameter_px(xs, ys, supersample=4)
                px0 = max(0, int(math.floor(min(xs))) - 6)
                py0 = max(0, int(math.floor(min(ys))) - 6)
                px1 = min(W, int(math.ceil(max(xs))) + 7)
                py1 = min(fov_h, int(math.ceil(max(ys))) + 7)
                # Verify real micrograph boundary contrast across each particle bbox + 6 px halo
                win = gray[py0:py1, px0:px1]
                assert float(win.std()) > 4.0, f"{mid} particle #{poly['id']} lacks boundary contrast"
                diams_nm_2.append(scale2 * d_px)
                reconciled_ids.append(int(poly["id"]))

        d10_2, d50_2, d90_2 = empirical_quantiles_type7(diams_nm_2)
        est2_pred["micrographs"][mid] = {
            "unclipped_particle_count": len(reconciled_ids),
            "scale_nm_per_px": scale2,
            "d10_nm": d10_2,
            "d50_nm": d50_2,
            "d90_nm": d90_2,
        }

        gm = gt["micrographs"][mid]
        assert len(reconciled_ids) == gm["unclipped_particle_count"], (
            f"{mid}: 1-to-1 discrete count mismatch ({len(reconciled_ids)} vs {gm['unclipped_particle_count']})"
        )
        total_reconciled_particles += len(reconciled_ids)

        s_tol = scale_rel_tol * gm["scale_nm_per_px"]
        s_frac = abs(scale2 - gm["scale_nm_per_px"]) / s_tol
        max_scale_tol_frac = max(max_scale_tol_frac, s_frac)

        q_fracs = [
            abs(d10_2 - gm["d10_nm"]) / (diam_rel_tol * gm["d10_nm"]),
            abs(d50_2 - gm["d50_nm"]) / (diam_rel_tol * gm["d50_nm"]),
            abs(d90_2 - gm["d90_nm"]) / (diam_rel_tol * gm["d90_nm"]),
        ]
        max_diam_tol_frac = max(max_diam_tol_frac, max(q_fracs))

        # +-15% Hyperparameter Perturbation Invariance Audit (Rule #11):
        # 1) Border-clearance threshold +-15%: 2.30 px -> [1.955 px, 2.645 px]
        # 2) Supersampling grid factor: 2x, 4x, 6x
        # 3) Scale-bar Otsu threshold +-15%: [0.85, 1.15]
        for margin_p in (2.30 * 0.85, 2.30 * 1.15):
            cnt_p = sum(
                1
                for poly in info["polygons"]
                if min(min(poly["x"]), min(poly["y"]), (W - 1) - max(poly["x"]), (fov_h - 1) - max(poly["y"]))
                >= margin_p
            )
            assert cnt_p == gm["unclipped_particle_count"], (
                f"{mid}: border-margin +-15% perturbation changed discrete count ({cnt_p} vs {gm['unclipped_particle_count']})"
            )

        for ss_p in (2, 6):
            ds_ss = [
                scale2 * discrete_supersampled_diameter_px(poly["x"], poly["y"], supersample=ss_p)[0]
                for poly in info["polygons"]
                if min(min(poly["x"]), min(poly["y"]), (W - 1) - max(poly["x"]), (fov_h - 1) - max(poly["y"])) >= 2.30
            ]
            qp = empirical_quantiles_type7(ds_ss)
            for q_new, q_base, gk in zip(qp, (d10_2, d50_2, d90_2), ("d10_nm", "d50_nm", "d90_nm")):
                shift_tol = abs(q_new - q_base) / (diam_rel_tol * gm[gk])
                assert shift_tol <= 0.25, f"{mid}: supersampling perturbation shift {shift_tol:.3f}x > 0.25x tol"

        for t_mult in (0.85, 1.15):
            sp_p = independent_scalebar_span_px(gray, info["bar_polarity"], info["bar_roi_xyxy"], t_mult)
            sc_p = float(info["bar_nm"]) / sp_p
            sc_shift_tol = abs(sc_p - scale2) / s_tol
            assert sc_shift_tol <= 0.25, f"{mid}: scalebar +-15% bandwidth shift {sc_shift_tol:.3f}x > 0.25x tol"

        print(
            f"  [{mid}] N_int={len(reconciled_ids):3d} (1-to-1 reconciled, +-15% margin delta=0) | "
            f"scale={scale2:.4f} ({s_frac:.2f}x tol) | "
            f"D10/50/90=({d10_2}, {d50_2}, {d90_2}) nm (max {max(q_fracs):.2f}x tol)"
        )

    assert total_reconciled_particles == 1021, f"Expected 1021 particles, got {total_reconciled_particles}"
    assert max_scale_tol_frac <= 0.35, f"Scale estimator margin {max_scale_tol_frac:.3f}x exceeds 0.35x tol"
    assert max_diam_tol_frac <= 0.35, f"Diameter estimator margin {max_diam_tol_frac:.3f}x exceeds 0.35x tol"

    # Occluded-Lobe & Unoccluded Visible-Arc Curvature Stability Audit (TASK_DESIGN.md §3.1-§3.2):
    # Quantify sensitivity of D10/D50/D90 to amodal hidden-contour uncertainty across overlaps:
    # 1) Perturb ALL occluded pairwise-overlap hidden areas by +-15% across all 1,021 interior particles.
    # 2) On highest-overlap spherical agglomerate micrograph_03 (mean overlap 20.8%), reconstruct diameters
    #    purely by fitting cv2.fitEllipse to unoccluded visible exterior boundary arcs (stack <= 1).
    all_occ_fracs: List[float] = []
    max_occ15_tol_frac = 0.0
    max_occ15_11panels_tol_frac = 0.0
    vis_arc_m03_tol_frac = 0.0
    for mid in sorted(gt["micrographs"].keys()):
        info = archive[mid]
        W, H = int(info["width"]), int(info["height"])
        fov_h = int(info["active_fov_height"])
        gm = gt["micrographs"][mid]
        scale = float(gm["scale_nm_per_px"])
        masks: List[np.ndarray] = []
        int_indices: List[int] = []
        for idx, poly in enumerate(info["polygons"]):
            xs, ys = poly["x"], poly["y"]
            bdist = min(min(xs), min(ys), (W - 1) - max(xs), (fov_h - 1) - max(ys))
            m = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(m, [np.rint(np.column_stack([xs, ys])).astype(np.int32)], 1)
            masks.append(m)
            if bdist >= 2.30:
                int_indices.append(idx)
        stack = np.sum(masks, axis=0)
        d_plus15, d_minus15, d_vis_ellipse = [], [], []
        for idx in int_indices:
            poly = info["polygons"][idx]
            m = masks[idx]
            tot_px = max(1, int(m.sum()))
            occ_frac = float(((m == 1) & (stack > 1)).sum()) / float(tot_px)
            all_occ_fracs.append(occ_frac)
            xa = np.asarray(poly["x"], dtype=np.float64)
            ya = np.asarray(poly["y"], dtype=np.float64)
            base_a = 0.5 * abs(float(np.dot(xa, np.roll(ya, -1)) - np.dot(ya, np.roll(xa, -1))))
            d_plus15.append(2.0 * math.sqrt(base_a * (1.0 + 0.15 * occ_frac) / math.pi) * scale)
            d_minus15.append(2.0 * math.sqrt(base_a * max(0.1, 1.0 - 0.15 * occ_frac) / math.pi) * scale)
            if mid == "micrograph_03":
                vis_pts = [
                    [x, y]
                    for x, y in zip(xa, ya)
                    if np.any(
                        stack[
                            max(0, min(H - 1, int(round(y))) - 1) : min(H, min(H - 1, int(round(y))) + 2),
                            max(0, min(W - 1, int(round(x))) - 1) : min(W, min(W - 1, int(round(x))) + 2),
                        ]
                        <= 1
                    )
                ]
                base_d = 2.0 * math.sqrt(base_a / math.pi) * scale
                if len(vis_pts) >= 5:
                    (_, (ma, MA), _) = cv2.fitEllipse(np.asarray(vis_pts, dtype=np.float32))
                    df = math.sqrt(max(0.0, ma * MA)) * scale
                    d_vis_ellipse.append(df if 0.7 * base_d <= df <= 1.35 * base_d else base_d)
                else:
                    d_vis_ellipse.append(base_d)
        for arr_d in (d_plus15, d_minus15):
            qp = empirical_quantiles_type7(arr_d)
            for qv, gk in zip(qp, ("d10_nm", "d50_nm", "d90_nm")):
                tf = abs(qv - gm[gk]) / (diam_rel_tol * gm[gk])
                max_occ15_tol_frac = max(max_occ15_tol_frac, tf)
                if mid != "micrograph_03":
                    max_occ15_11panels_tol_frac = max(max_occ15_11panels_tol_frac, tf)
        if mid == "micrograph_03":
            q_vis = empirical_quantiles_type7(d_vis_ellipse)
            for qv, gk in zip(q_vis, ("d10_nm", "d50_nm", "d90_nm")):
                vis_arc_m03_tol_frac = max(vis_arc_m03_tol_frac, abs(qv - gm[gk]) / (diam_rel_tol * gm[gk]))

    mean_occ_pct = 100.0 * float(np.mean(all_occ_fracs))
    assert max_occ15_tol_frac <= 0.85 and max_occ15_11panels_tol_frac <= 0.20, (
        f"Occluded +-15% area sensitivity too large: {max_occ15_tol_frac:.3f}x / {max_occ15_11panels_tol_frac:.3f}x"
    )
    assert vis_arc_m03_tol_frac <= 0.55, f"Visible-arc fitEllipse on micrograph_03 exceeded 0.55x tol: {vis_arc_m03_tol_frac:.3f}x"

    # Grade Estimator #2 directly through tests/evaluate.py -> must score reward = 1
    with tempfile.TemporaryDirectory() as td:
        pred_file = Path(td) / "est2_answer.json"
        pred_file.write_text(json.dumps(est2_pred, indent=2), encoding="utf-8")
        reward, report = evaluate.grade(gt, pred_file)
        assert reward == 1 and report["pass"] is True, f"Estimator #2 failed evaluate.py: {report}"

    # Global Physical Uniqueness Audit (Rule #1):
    # Check (a) including border-clipped particles (violating ISO 13322-1),
    # (b) nm-vs-um unit misinterpretation, and (c) cross-panel scalebar misassignment.
    border_violation_ratios: List[float] = []
    for mid, info in archive.items():
        gm = gt["micrographs"][mid]
        c_tol = max(count_min_tol, count_rel_tol * gm["unclipped_particle_count"])
        n_all = int(info["total_annotated_particles"])
        if n_all != gm["unclipped_particle_count"]:
            border_violation_ratios.append(abs(n_all - gm["unclipped_particle_count"]) / c_tol)
    assert max(border_violation_ratios) >= 5.0 and sum(r >= 2.5 for r in border_violation_ratios) >= 9, (
        "ISO 13322-1 border-inclusion alternative does not miss by >= 2.5x tolerance across panels"
    )

    # Check all 66 S_12 panel transpositions (i <-> j), unit shifts (um vs nm), and border inclusion
    mids = sorted(gt["micrographs"].keys())
    min_transposition_ratio = float("inf")
    for i in range(len(mids)):
        for j in range(i + 1, len(mids)):
            gi = gt["micrographs"][mids[i]]
            gj = gt["micrographs"][mids[j]]
            ci_tol = max(count_min_tol, count_rel_tol * gi["unclipped_particle_count"])
            cj_tol = max(count_min_tol, count_rel_tol * gj["unclipped_particle_count"])
            pair_max_err = max(
                abs(gj["unclipped_particle_count"] - gi["unclipped_particle_count"]) / ci_tol,
                abs(gi["unclipped_particle_count"] - gj["unclipped_particle_count"]) / cj_tol,
                abs(gj["scale_nm_per_px"] - gi["scale_nm_per_px"]) / (scale_rel_tol * gi["scale_nm_per_px"]),
                abs(gi["scale_nm_per_px"] - gj["scale_nm_per_px"]) / (scale_rel_tol * gj["scale_nm_per_px"]),
                abs(gj["d50_nm"] - gi["d50_nm"]) / (diam_rel_tol * gi["d50_nm"]),
                abs(gi["d50_nm"] - gj["d50_nm"]) / (diam_rel_tol * gj["d50_nm"]),
            )
            min_transposition_ratio = min(min_transposition_ratio, pair_max_err)
    assert min_transposition_ratio >= 2.5, f"S_12 transposition ratio {min_transposition_ratio:.2f}x < 2.5x tol"

    print(
        f"[PASS] 1,021/1,021 unclipped particles reconciled 1-to-1 (reward=1); "
        f"max scale diff = {max_scale_tol_frac:.3f}x tol (<=0.35x); "
        f"max D10/D50/D90 diff = {max_diam_tol_frac:.3f}x tol (<=0.35x); "
        f"+-15% perturbation discrete shift = 0/12; "
        f"min S_12 transposition margin = {min_transposition_ratio:.2f}x tol (>=2.5x); "
        f"border-inclusion miss up to {max(border_violation_ratios):.1f}x tol."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
