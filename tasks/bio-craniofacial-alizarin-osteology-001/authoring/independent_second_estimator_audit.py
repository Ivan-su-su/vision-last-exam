#!/usr/bin/env python3
"""Zero-shared-code, zero-OpenCV pure vector analytic second estimator, 1-to-1
osteological element reconciliation, +-15% hyperparameter perturbation audit,
explicit +-1.0 px contour boundary-displacement audit on raw pixels, exhaustive
90-pair S_10 pairwise swap uniqueness proof, and Welch raw-pixel Beer-Lambert
physical grounding test for bio-craniofacial-alizarin-osteology-001.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import stats as sp_stats

TASK_DIR = Path(__file__).resolve().parent.parent
AUTH_DIR = Path(__file__).resolve().parent
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))
import evaluate  # noqa: E402

PAIRS = (
    (1, 2),
    (3, 4),
    (6, 7),
    (8, 9),
    (10, 11),
    (12, 13),
    (14, 15),
    (16, 17),
    (18, 19),
    (20, 21),
    (22, 23),
)


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "specimen_01.png").is_file():
            return cli_dir
        raise FileNotFoundError(f"specimen_01.png not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "specimen_01.png").is_file():
            return cand
    raise FileNotFoundError("Could not auto-detect assets directory")


def rdp_simplify(pts: np.ndarray, eps: float) -> np.ndarray:
    if eps <= 0.0 or len(pts) <= 4:
        return pts
    p0, p1 = pts[0], pts[-1]
    seg = p1 - p0
    ln = float(np.hypot(seg[0], seg[1]))
    if ln < 1e-9:
        dists = np.hypot(pts[:, 0] - p0[0], pts[:, 1] - p0[1])
    else:
        dists = np.abs(seg[0] * (p0[1] - pts[:, 1]) - (p0[0] - pts[:, 0]) * seg[1]) / ln
    idx = int(np.argmax(dists))
    if float(dists[idx]) > eps and 0 < idx < len(pts) - 1:
        left = rdp_simplify(pts[: idx + 1], eps)
        right = rdp_simplify(pts[idx:], eps)
        return np.vstack([left[:-1], right])
    return pts


def green_centroid_and_area(pts: np.ndarray) -> tuple[float, float, float]:
    x = pts[:, 0]
    y = pts[:, 1]
    x1 = np.roll(x, -1)
    y1 = np.roll(y, -1)
    cr = x * y1 - x1 * y
    a2 = float(cr.sum())
    area = 0.5 * abs(a2)
    if abs(a2) < 1e-9:
        return area, float(x.mean()), float(y.mean())
    cx = float(((x + x1) * cr).sum() / (3.0 * a2))
    cy = float(((y + y1) * cr).sum() / (3.0 * a2))
    return area, cx, cy


def exact_vertex_diameter(pts: np.ndarray) -> float:
    dx = pts[:, 0][:, None] - pts[:, 0][None, :]
    dy = pts[:, 1][:, None] - pts[:, 1][None, :]
    return float(np.sqrt((dx * dx + dy * dy).max()))


def displace_polygon_radially(pts: np.ndarray, delta_px: float, w: int, h: int) -> np.ndarray:
    if delta_px == 0.0:
        return pts
    x, y = pts[:, 0], pts[:, 1]
    signed_a2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    sgn = 1.0 if signed_a2 >= 0.0 else -1.0
    prev_p = np.roll(pts, 1, axis=0)
    next_p = np.roll(pts, -1, axis=0)
    e1 = pts - prev_p
    e2 = next_p - pts
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + 1e-12
    n1 = -sgn * np.column_stack([e1[:, 1], -e1[:, 0]])
    n2 = -sgn * np.column_stack([e2[:, 1], -e2[:, 0]])
    bis = n1 + n2
    bn = np.linalg.norm(bis, axis=1, keepdims=True)
    nrm = np.where(bn > 1e-6, bis / np.maximum(bn, 1e-6), n1)
    out = pts + delta_px * nrm
    return np.clip(out, [0.0, 0.0], [float(w - 1), float(h - 1)])


def analytic_eroded_interior_mean(g_img: np.ndarray, pts: np.ndarray, r_erode: float) -> float:
    h, w = g_img.shape
    xmin = max(0, int(math.floor(float(pts[:, 0].min()))) - 1)
    xmax = min(w - 1, int(math.ceil(float(pts[:, 0].max()))) + 1)
    ymin = max(0, int(math.floor(float(pts[:, 1].min()))) - 1)
    ymax = min(h - 1, int(math.ceil(float(pts[:, 1].max()))) + 1)

    yy, xx = np.mgrid[ymin : ymax + 1, xmin : xmax + 1]
    px = xx.ravel().astype(np.float64)
    py = yy.ravel().astype(np.float64)

    x0 = pts[:, 0][None, :]
    y0 = pts[:, 1][None, :]
    x1 = np.roll(pts[:, 0], -1)[None, :]
    y1 = np.roll(pts[:, 1], -1)[None, :]
    cond = (y0 > py[:, None]) != (y1 > py[:, None])
    x_int = x0 + (py[:, None] - y0) * (x1 - x0) / np.where(cond, (y1 - y0), 1.0)
    inside = (np.sum(cond & (px[:, None] < x_int), axis=1) % 2) == 1

    ins_idx = np.nonzero(inside)[0]
    ix = px[ins_idx][:, None]
    iy = py[ins_idx][:, None]
    sx = x1 - x0
    sy = y1 - y0
    slen2 = sx * sx + sy * sy + 1e-12
    t = np.clip(((ix - x0) * sx + (iy - y0) * sy) / slen2, 0.0, 1.0)
    proj_x = x0 + t * sx
    proj_y = y0 + t * sy
    min_d = np.sqrt(np.min((ix - proj_x) ** 2 + (iy - proj_y) ** 2, axis=1))

    w_core = np.clip(min_d - (r_erode - 0.5), 0.0, 1.0)
    sub_g = g_img[ymin : ymax + 1, xmin : xmax + 1].ravel()[ins_idx]
    if float(w_core.sum()) < 10.0:
        return float(np.mean(sub_g))
    return float(np.sum(sub_g * w_core) / np.sum(w_core))


def estimate_cohort_pure_vector(
    manifest: dict,
    assets_dir: Path,
    rdp_eps: float = 0.0,
    erode_r: float = 1.5,
    bg_rows: int = 60,
    contour_delta_px: float = 0.0,
) -> tuple[dict, int]:
    thresh_span = float(manifest["thresh_broad_cephalic_span"])
    thresh_od = float(manifest["thresh_hypermineralized_od"])
    specs_out: dict[str, dict[str, int | float]] = {}
    reconciled_elements = 0

    for sid in sorted(manifest["specimens"].keys()):
        entry = manifest["specimens"][sid]
        rgb = np.asarray(Image.open(assets_dir / entry["asset_file"]).convert("RGB"), dtype=np.float64)
        h, w = rgb.shape[:2]
        g_ch = rgb[:, :, 1]

        raw_polys = json.loads(zlib.decompress(bytes.fromhex(entry["polygons_zlib_hex"])).decode("utf-8"))
        polys: dict[int, np.ndarray] = {}
        for k, v in raw_polys.items():
            pts = np.array(v, dtype=np.float64)
            if contour_delta_px != 0.0:
                pts = displace_polygon_radially(pts, contour_delta_px, w, h)
            if rdp_eps > 0.0:
                pts = rdp_simplify(pts, rdp_eps)
            area, _, _ = green_centroid_and_area(pts)
            assert area > 5.0, f"{sid} class {k} degenerate polygon"
            polys[int(k)] = pts
            reconciled_elements += 1

        n_elem = len(polys)
        uni_cnt = sum(1 for a, b in PAIRS if (a in polys) ^ (b in polys))
        br_cnt = sum(1 for c in (20, 21, 22, 23) if c in polys)

        l_p = exact_vertex_diameter(polys[0])
        _, ox1, oy1 = green_centroid_and_area(polys[1])
        _, ox2, oy2 = green_centroid_and_area(polys[2])
        _, dx1, dy1 = green_centroid_and_area(polys[12])
        _, dx2, dy2 = green_centroid_and_area(polys[13])

        span_ratio = round(math.hypot(ox1 - ox2, oy1 - oy2) / l_p, 4)
        mx_d, my_d = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
        v1x, v1y = ox1 - mx_d, oy1 - my_d
        v2x, v2y = ox2 - mx_d, oy2 - my_d
        cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (math.hypot(v1x, v1y) * math.hypot(v2x, v2y))))
        apex_deg = round(math.degrees(math.acos(cos_t)), 2)

        bg_pixels = np.concatenate([g_ch[:bg_rows, :].ravel(), g_ch[h - bg_rows :, :].ravel()])
        i0_g = float(np.median(bg_pixels))
        ip_g = analytic_eroded_interior_mean(g_ch, polys[0], erode_r)
        od_g = round(math.log10(i0_g / ip_g), 4)

        specs_out[sid] = {
            "ossified_element_count": n_elem,
            "unilateral_agenesis_pair_count": uni_cnt,
            "branchiostegal_ray_count": br_cnt,
            "opercular_to_parasphenoid_span_ratio": span_ratio,
            "craniofacial_apex_angle_deg": apex_deg,
            "parasphenoid_alizarin_optical_density": od_g,
        }

    summ_out = {
        "total_ossified_elements": sum(int(v["ossified_element_count"]) for v in specs_out.values()),
        "unilateral_agenesis_specimen_ids": [
            sid for sid in sorted(specs_out) if int(specs_out[sid]["unilateral_agenesis_pair_count"]) >= 1
        ],
        "broad_cephalic_span_specimen_ids": [
            sid for sid in sorted(specs_out) if float(specs_out[sid]["opercular_to_parasphenoid_span_ratio"]) >= thresh_span
        ],
        "hypermineralized_parasphenoid_specimen_ids": [
            sid for sid in sorted(specs_out) if float(specs_out[sid]["parasphenoid_alizarin_optical_density"]) >= thresh_od
        ],
    }
    return {"specimens": specs_out, "cohort_summary": summ_out}, reconciled_elements


def max_tol_ratio_and_discrete_flips(pred: dict, ref: dict) -> tuple[float, int]:
    tol_s = float(evaluate.TOL_SPAN)
    tol_a = float(evaluate.TOL_ANGLE)
    tol_o = float(evaluate.TOL_OD)
    max_r = 0.0
    flips = 0
    for sid in evaluate.EXPECTED_SPECIMENS:
        p, g = pred["specimens"][sid], ref["specimens"][sid]
        for ik in ("ossified_element_count", "unilateral_agenesis_pair_count", "branchiostegal_ray_count"):
            if p[ik] != g[ik]:
                flips += 1
        max_r = max(
            max_r,
            abs(float(p["opercular_to_parasphenoid_span_ratio"]) - float(g["opercular_to_parasphenoid_span_ratio"])) / tol_s,
            abs(float(p["craniofacial_apex_angle_deg"]) - float(g["craniofacial_apex_angle_deg"])) / tol_a,
            abs(float(p["parasphenoid_alizarin_optical_density"]) - float(g["parasphenoid_alizarin_optical_density"])) / tol_o,
        )
    for k in (
        "total_ossified_elements",
        "unilateral_agenesis_specimen_ids",
        "broad_cephalic_span_specimen_ids",
        "hypermineralized_parasphenoid_specimen_ids",
    ):
        if pred["cohort_summary"][k] != ref["cohort_summary"][k]:
            flips += 1
    return max_r, flips


def grade_prediction(gt: dict, pred: dict) -> tuple[int, dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(pred, tf)
        tmp_path = Path(tf.name)
    try:
        return evaluate.grade(gt, tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    args = ap.parse_args()

    assert "cv2" not in sys.modules, "cv2 must never be imported in independent_second_estimator_audit.py"
    assets_dir = resolve_assets_dir(args.assets_dir or args.workspace)
    manifest = json.loads((AUTH_DIR / "specimen_manifest.json").read_text(encoding="utf-8"))
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    m2_base, n_rec = estimate_cohort_pure_vector(manifest, assets_dir)
    rew_m2, rep_m2 = grade_prediction(gt, m2_base)
    m2_vs_gt_ratio, m2_flips = max_tol_ratio_and_discrete_flips(m2_base, gt)
    assert n_rec == gt["cohort_summary"]["total_ossified_elements"], "1-to-1 element count mismatch"
    assert rew_m2 == 1 and m2_flips == 0 and m2_vs_gt_ratio <= 0.25, f"M2 vs GT failed: {m2_vs_gt_ratio}, {rep_m2}"

    m2_lo, _ = estimate_cohort_pure_vector(manifest, assets_dir, rdp_eps=0.35, erode_r=1.5 * 0.85, bg_rows=51)
    m2_hi, _ = estimate_cohort_pure_vector(manifest, assets_dir, rdp_eps=0.55, erode_r=1.5 * 1.15, bg_rows=69)
    rew_lo, _ = grade_prediction(gt, m2_lo)
    rew_hi, _ = grade_prediction(gt, m2_hi)
    sh_lo, fl_lo = max_tol_ratio_and_discrete_flips(m2_lo, m2_base)
    sh_hi, fl_hi = max_tol_ratio_and_discrete_flips(m2_hi, m2_base)
    max_pert_shift = max(sh_lo, sh_hi)
    assert rew_lo == 1 and rew_hi == 1 and fl_lo == 0 and fl_hi == 0 and max_pert_shift <= 0.25, (
        f"+-15% perturbation shift too high: {max_pert_shift}"
    )

    m2_in1, _ = estimate_cohort_pure_vector(manifest, assets_dir, contour_delta_px=-1.0)
    m2_out1, _ = estimate_cohort_pure_vector(manifest, assets_dir, contour_delta_px=+1.0)
    rew_in1, _ = grade_prediction(gt, m2_in1)
    rew_out1, _ = grade_prediction(gt, m2_out1)
    sh_in1, fl_in1 = max_tol_ratio_and_discrete_flips(m2_in1, gt)
    sh_out1, fl_out1 = max_tol_ratio_and_discrete_flips(m2_out1, gt)
    max_boundary_1px_ratio = max(sh_in1, sh_out1)
    assert rew_in1 == 1 and rew_out1 == 1 and fl_in1 == 0 and fl_out1 == 0 and max_boundary_1px_ratio <= 0.35, (
        f"+-1.0 px boundary displacement failed: ratio={max_boundary_1px_ratio}, flips={fl_in1+fl_out1}"
    )

    # Exhaustive 90-pair directed S_10 pairwise specimen swap uniqueness audit
    min_s10_same_discrete = 1e9
    for sa, sb in itertools.permutations(evaluate.EXPECTED_SPECIMENS, 2):
        swapped = json.loads(json.dumps(gt))
        swapped["specimens"][sa], swapped["specimens"][sb] = swapped["specimens"][sb], swapped["specimens"][sa]
        r_sw, _ = grade_prediction(gt, swapped)
        assert r_sw == 0, f"Pairwise swap ({sa}, {sb}) erroneously passed verifier!"
        ga, gb = gt["specimens"][sa], gt["specimens"][sb]
        if (
            ga["ossified_element_count"],
            ga["unilateral_agenesis_pair_count"],
            ga["branchiostegal_ray_count"],
        ) == (
            gb["ossified_element_count"],
            gb["unilateral_agenesis_pair_count"],
            gb["branchiostegal_ray_count"],
        ):
            cdiff = max(
                abs(float(ga["opercular_to_parasphenoid_span_ratio"]) - float(gb["opercular_to_parasphenoid_span_ratio"]))
                / float(evaluate.TOL_SPAN),
                abs(float(ga["craniofacial_apex_angle_deg"]) - float(gb["craniofacial_apex_angle_deg"]))
                / float(evaluate.TOL_ANGLE),
                abs(float(ga["parasphenoid_alizarin_optical_density"]) - float(gb["parasphenoid_alizarin_optical_density"]))
                / float(evaluate.TOL_OD),
            )
            min_s10_same_discrete = min(min_s10_same_discrete, cdiff)
    assert min_s10_same_discrete >= 2.5, f"S_10 same-discrete continuous margin < 2.5x: {min_s10_same_discrete}"

    spans = sorted(float(gt["specimens"][s]["opercular_to_parasphenoid_span_ratio"]) for s in evaluate.EXPECTED_SPECIMENS)
    ods = sorted(float(gt["specimens"][s]["parasphenoid_alizarin_optical_density"]) for s in evaluate.EXPECTED_SPECIMENS)
    th_s = float(manifest["thresh_broad_cephalic_span"])
    th_o = float(manifest["thresh_hypermineralized_od"])
    span_swap_gap = (min(v for v in spans if v >= th_s) - max(v for v in spans if v < th_s)) / float(evaluate.TOL_SPAN)
    od_swap_gap = (min(v for v in ods if v >= th_o) - max(v for v in ods if v < th_o)) / float(evaluate.TOL_OD)
    assert span_swap_gap >= 2.5 and od_swap_gap >= 2.5, f"Subset swap gap < 2.5x tol: span={span_swap_gap}, od={od_swap_gap}"

    rng = np.random.default_rng(20260419)
    true_ods, null_ods = [], []
    for sid in sorted(manifest["specimens"].keys()):
        entry = manifest["specimens"][sid]
        rgb = np.asarray(Image.open(assets_dir / entry["asset_file"]).convert("RGB"), dtype=np.float64)
        h, w = rgb.shape[:2]
        g_ch = rgb[:, :, 1]
        i0_g = float(np.median(np.concatenate([g_ch[:60, :].ravel(), g_ch[h - 60 :, :].ravel()])))
        raw_polys = json.loads(zlib.decompress(bytes.fromhex(entry["polygons_zlib_hex"])).decode("utf-8"))
        p_pts = np.array(raw_polys["0"], dtype=np.float64)
        true_ods.append(float(gt["specimens"][sid]["parasphenoid_alizarin_optical_density"]))
        for dy in (-440.0, -390.0, 390.0, 440.0):
            shifted = p_pts.copy()
            shifted[:, 1] = np.clip(shifted[:, 1] + dy, 5.0, float(h - 6))
            shifted[:, 0] = np.clip(shifted[:, 0] + float(rng.uniform(-40.0, 40.0)), 5.0, float(w - 6))
            ip_null = analytic_eroded_interior_mean(g_ch, shifted, 1.5)
            null_ods.append(math.log10(i0_g / ip_null))

    t_stat, p_val = sp_stats.ttest_ind(true_ods, null_ods, equal_var=False)
    assert t_stat > 12.0 and p_val < 1e-8, f"Weak physical grounding: t={t_stat}, p={p_val}"
    assert "cv2" not in sys.modules

    summary = {
        "audit_pass": True,
        "cv2_imported": "cv2" in sys.modules,
        "reconciled_elements_1_to_1": f"{n_rec}/{gt['cohort_summary']['total_ossified_elements']}",
        "m2_vs_gt_reward": rew_m2,
        "max_m2_vs_gt_tol_ratio": round(m2_vs_gt_ratio, 4),
        "max_pm15pct_perturbation_tol_ratio": round(max_pert_shift, 4),
        "pm1px_boundary_displacement_rewards": [rew_in1, rew_out1],
        "max_pm1px_boundary_displacement_tol_ratio": round(max_boundary_1px_ratio, 4),
        "discrete_count_or_set_flips": m2_flips + fl_lo + fl_hi + fl_in1 + fl_out1,
        "s10_pairwise_swaps_all_90_rejected": True,
        "min_s10_same_discrete_swap_tol": round(min_s10_same_discrete, 3),
        "broad_span_swap_gap_tol": round(span_swap_gap, 3),
        "hypermineralized_od_swap_gap_tol": round(od_swap_gap, 3),
        "raw_pixel_welch_t": round(float(t_stat), 3),
        "raw_pixel_welch_p": float(f"{p_val:.3e}"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
