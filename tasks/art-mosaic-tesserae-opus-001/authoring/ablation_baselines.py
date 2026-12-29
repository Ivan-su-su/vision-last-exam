#!/usr/bin/env python3
"""Classical CV segmentation ablations, S_10 uniqueness, and Decimal boundary checks
for art-mosaic-tesserae-opus-001.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

TASK_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))
import evaluate  # noqa: E402


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "mosaic_01.jpg").is_file():
            return cli_dir
        raise FileNotFoundError(f"mosaic_01.jpg not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "mosaic_01.jpg").is_file():
            return cand
    raise FileNotFoundError("Could not auto-detect assets directory")


def eval_dict(gt: dict, pred: dict) -> tuple[int, dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(pred, tf, indent=2)
        tmp_p = Path(tf.name)
    try:
        return evaluate.grade(gt, tmp_p)
    finally:
        tmp_p.unlink(missing_ok=True)


def metrics_from_binary_mask(im: np.ndarray, bw: np.ndarray) -> dict:
    H, W = bw.shape
    lum = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
    pack = min(max(float(bw[3 : H - 3, 3 : W - 3].mean()), 0.01), 0.99)
    n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=4)
    n_uncl = 0
    ars, z4s, lums = [], [], []
    for cid in range(1, n_cc):
        x, y, w, h, a = (
            int(st[cid, cv2.CC_STAT_LEFT]),
            int(st[cid, cv2.CC_STAT_TOP]),
            int(st[cid, cv2.CC_STAT_WIDTH]),
            int(st[cid, cv2.CC_STAT_HEIGHT]),
            int(st[cid, cv2.CC_STAT_AREA]),
        )
        if a < 25 or a > 0.25 * H * W:
            continue
        if x >= 3 and y >= 3 and (x + w) <= W - 3 and (y + h) <= H - 3:
            n_uncl += 1
            sub_m = (lbl[y : y + h, x : x + w] == cid).astype(np.uint8)
            er = cv2.erode(sub_m, np.ones((3, 3), dtype=np.uint8))
            pts_l = lum[y : y + h, x : x + w][er > 0] if np.any(er > 0) else lum[y : y + h, x : x + w][sub_m > 0]
            lums.append(float(np.median(pts_l)))
            yy, xx = np.nonzero(sub_m)
            if len(xx) >= 4:
                cov = np.cov(np.vstack([xx, yy]))
                ev = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
                ars.append(max(1.0, float(np.sqrt(ev[1] / ev[0]))))
            cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            ang_deg = cv2.minAreaRect(cnts[0])[2]
            z4s.append(np.exp(1j * 4.0 * np.deg2rad(ang_deg)))

    q75, q25 = np.percentile(lums, [75, 25]) if len(lums) >= 4 else (20.0, 10.0)
    return {
        "unclipped_tessera_count": n_uncl,
        "tessera_packing_fraction": round(pack, 4),
        "median_aspect_ratio": round(float(np.median(ars)) if ars else 1.2, 4),
        "course_alignment_order_r4": round(float(abs(np.mean(z4s))) if z4s else 0.5, 4),
        "tessera_luma_iqr": round(float(q75 - q25), 2),
    }


def finalize_pred(mos: dict) -> dict:
    return {
        "mosaics": mos,
        "cohort_summary": {
            "total_unclipped_tesserae": sum(v["unclipped_tessera_count"] for v in mos.values()),
            "polychrome_mosaic_ids": sorted(k for k, v in mos.items() if v["tessera_luma_iqr"] >= 45.0),
            "rectilinear_opus_regulatum_ids": sorted(
                k for k, v in mos.items() if v["course_alignment_order_r4"] >= 0.70
            ),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", "--workspace", dest="assets_dir", type=Path, default=None)
    args = ap.parse_args()
    assets_dir = resolve_assets_dir(args.assets_dir)
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    # 1. Zero non-image sidecars check
    files = sorted(p.name for p in assets_dir.iterdir() if p.is_file() and p.name != "answer.json")
    expected_jpgs = [f"mosaic_{i:02d}.jpg" for i in range(1, 11)]
    for ej in expected_jpgs:
        assert ej in files, f"Missing {ej} in {assets_dir}"
    if assets_dir == TASK_DIR / "environment" / "assets":
        assert files == expected_jpgs, f"Unexpected sidecars in environment/assets: {files}"

    # 2. Random-guess probability bound (<< 0.05)
    p_sets = (0.5**10) * (0.5**10)
    p_counts = 1.0
    for git in gt["mosaics"].values():
        tol_n = max(6, int(round(0.06 * git["unclipped_tessera_count"])))
        p_counts *= min(1.0, (2 * tol_n + 1) / 1800.0)
    p_joint = p_sets * p_counts * (0.05 / 0.40) ** 10 * (0.12 / 1.0) ** 10
    print(f"[Random Baseline] P_discrete_sets = {p_sets:.3e}, P_joint <= {p_joint:.3e} (<< 0.05)")
    assert p_sets < 0.01

    # 3. Blind 0-image baseline
    blind_mos = {
        f"mosaic_{i:02d}": {
            "unclipped_tessera_count": 500,
            "tessera_packing_fraction": 0.75,
            "median_aspect_ratio": 1.25,
            "course_alignment_order_r4": 0.50,
            "tessera_luma_iqr": 25.0,
        }
        for i in range(1, 11)
    }
    r_blind, rep_blind = eval_dict(gt, finalize_pred(blind_mos))
    print(f"[Baseline 0: Blind Constant] reward={r_blind} | {rep_blind['mosaics_all_ok']}")
    assert r_blind == 0

    imgs = {f"mosaic_{i:02d}": np.array(Image.open(assets_dir / f"mosaic_{i:02d}.jpg")) for i in range(1, 11)}

    # 4. Baseline A: Global Otsu thresholding + morphological opening
    mos_otsu = {}
    for mid, im in imgs.items():
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        _, bw = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mos_otsu[mid] = metrics_from_binary_mask(im.astype(np.float64), bw)
    r_otsu, rep_otsu = eval_dict(gt, finalize_pred(mos_otsu))
    print(f"[Baseline A: Global Otsu + MorphOpen] reward={r_otsu} | {rep_otsu['mosaics_all_ok']} | count_ok={rep_otsu['mosaics_count_ok']}")
    assert r_otsu == 0

    # 5. Baseline B: Gaussian Adaptive Thresholding
    mos_adap = {}
    for mid, im in imgs.items():
        gray = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        bw = (cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 4) > 0).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mos_adap[mid] = metrics_from_binary_mask(im.astype(np.float64), bw)
    r_adap, rep_adap = eval_dict(gt, finalize_pred(mos_adap))
    print(f"[Baseline B: Gaussian Adaptive Threshold] reward={r_adap} | {rep_adap['mosaics_all_ok']} | count_ok={rep_adap['mosaics_count_ok']}")
    assert r_adap == 0

    # 6. Baseline C: Canny Edge + Distance-Transform Marker Watershed
    mos_ws = {}
    for mid, im in imgs.items():
        gray = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (5, 5), 0)
        edges = cv2.Canny(gray, 45, 130)
        fg = (1 - (cv2.dilate(edges, np.ones((3, 3), np.uint8)) > 0).astype(np.uint8)).astype(np.uint8)
        mos_ws[mid] = metrics_from_binary_mask(im.astype(np.float64), fg)
    r_ws, rep_ws = eval_dict(gt, finalize_pred(mos_ws))
    print(f"[Baseline C: Canny Grout-Edge Split] reward={r_ws} | {rep_ws['mosaics_all_ok']} | count_ok={rep_ws['mosaics_count_ok']}")
    assert r_ws == 0

    # 7. Exhaustive S_10 pairwise transposition uniqueness proof (>= 2.5x tol)
    mids = [f"mosaic_{i:02d}" for i in range(1, 11)]
    min_swap = 999.0
    min_pair = ("", "")
    for i in range(len(mids)):
        for j in range(len(mids)):
            if i == j:
                continue
            gi, gj = gt["mosaics"][mids[i]], gt["mosaics"][mids[j]]
            tol_n = max(6, int(round(0.06 * gi["unclipped_tessera_count"])))
            m = max(
                abs(gi["unclipped_tessera_count"] - gj["unclipped_tessera_count"]) / tol_n,
                abs(gi["tessera_packing_fraction"] - gj["tessera_packing_fraction"]) / 0.025,
                abs(gi["median_aspect_ratio"] - gj["median_aspect_ratio"]) / 0.055,
                abs(gi["course_alignment_order_r4"] - gj["course_alignment_order_r4"]) / 0.060,
                abs(gi["tessera_luma_iqr"] - gj["tessera_luma_iqr"]) / 4.5,
            )
            if m < min_swap:
                min_swap = m
                min_pair = (mids[i], mids[j])
    print(f"[Global Uniqueness S_10] Min directed pairwise swap margin = {min_swap:.3f}x tol on {min_pair} (>= 2.5x)")
    assert min_swap >= 2.5

    # 8. Exact Decimal inclusive/exclusive boundary probes
    r_gt, _ = eval_dict(gt, gt)
    assert r_gt == 1

    for sgn in (1, -1):
        p_in = copy.deepcopy(gt)
        g1 = gt["mosaics"]["mosaic_01"]
        tol_n1 = max(6, int(round(0.06 * g1["unclipped_tessera_count"])))
        p_in["mosaics"]["mosaic_01"]["unclipped_tessera_count"] = g1["unclipped_tessera_count"] + sgn * tol_n1
        p_in["mosaics"]["mosaic_01"]["tessera_packing_fraction"] = float(
            Decimal(str(g1["tessera_packing_fraction"])) + Decimal(sgn) * Decimal("0.025")
        )
        p_in["mosaics"]["mosaic_01"]["median_aspect_ratio"] = float(
            Decimal(str(g1["median_aspect_ratio"])) + Decimal(sgn) * Decimal("0.055")
        )
        p_in["mosaics"]["mosaic_01"]["course_alignment_order_r4"] = float(
            Decimal(str(g1["course_alignment_order_r4"])) + Decimal(sgn) * Decimal("0.060")
        )
        p_in["mosaics"]["mosaic_01"]["tessera_luma_iqr"] = float(
            Decimal(str(g1["tessera_luma_iqr"])) + Decimal(sgn) * Decimal("4.5")
        )
        r_in, rep_in = eval_dict(gt, p_in)
        assert r_in == 1, f"Inclusive boundary failed: {rep_in}"

        p_out = copy.deepcopy(gt)
        p_out["mosaics"]["mosaic_01"]["course_alignment_order_r4"] = float(
            Decimal(str(g1["course_alignment_order_r4"])) + Decimal(sgn) * Decimal("0.0601")
        )
        r_out, _ = eval_dict(gt, p_out)
        assert r_out == 0, "Exclusive boundary failed to reject"

    # 9. Malformed non-hashable ID-list probes ([{}] and [[]]) in both cohort ID fields
    for field in ("polychrome_mosaic_ids", "rectilinear_opus_regulatum_ids"):
        for bad_list in ([{}], [[]]):
            p_bad = copy.deepcopy(gt)
            p_bad["cohort_summary"][field] = bad_list
            r_bad, rep_bad = eval_dict(gt, p_bad)
            assert r_bad == 0 and rep_bad.get("pass") is False and "error" in rep_bad, (
                f"Malformed {field}={bad_list} did not return clean reward=0 report: {rep_bad}"
            )

    print("ALL ABLATION & BOUNDARY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
