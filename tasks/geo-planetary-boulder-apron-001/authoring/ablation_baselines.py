#!/usr/bin/env python3
"""Classical CV segmentation ablations, S_10 global uniqueness, Decimal boundary probes,
and malformed unhashable/exponent fuzz tests for geo-planetary-boulder-apron-001.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
        if (cli_dir / "site_01.png").is_file():
            return cli_dir
        raise FileNotFoundError(f"site_01.png not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "site_01.png").is_file():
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


def metrics_from_cc_labels(arr: np.ndarray, lbl: np.ndarray, n_cc: int, st: np.ndarray) -> dict:
    H, W = arr.shape
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    all_mask = (lbl > 0).astype(np.uint8)
    int_union = np.zeros((H, W), dtype=np.uint8)
    areas, cents, dips = [], [], []

    for cid in range(1, n_cc):
        x, y, w, h, a = (
            int(st[cid, cv2.CC_STAT_LEFT]),
            int(st[cid, cv2.CC_STAT_TOP]),
            int(st[cid, cv2.CC_STAT_WIDTH]),
            int(st[cid, cv2.CC_STAT_HEIGHT]),
            int(st[cid, cv2.CC_STAT_AREA]),
        )
        if a < 30 or a > 60000:
            continue
        if x >= 2 and y >= 2 and (x + w) <= W - 2 and (y + h) <= H - 2:
            m = (lbl == cid).astype(np.uint8)
            int_union = np.maximum(int_union, m)
            areas.append(float(a))
            ys, xs = np.nonzero(m)
            cents.append((float(xs.mean()), float(ys.mean())))
            dil = cv2.dilate(m, ker, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            ring = (dil == 1) & (all_mask == 0)
            rv = arr[ring] if int(ring.sum()) >= 3 else arr[(dil == 1) & (m == 0)]
            dips.append(float(np.percentile(arr[m == 1], 75) - np.percentile(rv, 25)))

    n_int = len(areas)
    if n_int < 4:
        return {
            "boulder_count": n_int,
            "areal_packing_fraction": 0.01,
            "eq_diam_iqr_px": 2.0,
            "clark_evans_r": 1.0,
            "rim_shadow_dipole_8bit": 10.0,
        }
    diams = 2.0 * np.sqrt(np.array(areas) / math.pi)
    q75, q25 = np.percentile(diams, [75, 25])
    c_arr = np.array(cents)
    dmat = np.sqrt(np.sum((c_arr[:, None, :] - c_arr[None, :, :]) ** 2, axis=-1))
    np.fill_diagonal(dmat, np.inf)
    r_obs = float(np.mean(np.min(dmat, axis=1)))
    r_exp = 0.5 / math.sqrt(n_int / 250000.0)
    return {
        "boulder_count": n_int,
        "areal_packing_fraction": round(min(max(float(int_union.sum() / 250000.0), 0.001), 0.999), 4),
        "eq_diam_iqr_px": round(max(float(q75 - q25), 0.10), 2),
        "clark_evans_r": round(min(max(float(r_obs / r_exp), 0.05), 4.9), 3),
        "rim_shadow_dipole_8bit": round(float(np.mean(dips)), 2),
    }


def finalize_pred(sites: dict) -> dict:
    return {
        "sites": sites,
        "cohort_summary": {
            "total_interior_boulders": sum(v["boulder_count"] for v in sites.values()),
            "high_packing_site_ids": sorted(
                k for k, v in sites.items() if v["areal_packing_fraction"] >= 0.1540
            ),
            "coarse_sfd_tail_site_ids": sorted(
                k for k, v in sites.items() if v["eq_diam_iqr_px"] >= 7.20
            ),
            "high_relief_dipole_site_ids": sorted(
                k for k, v in sites.items() if v["rim_shadow_dipole_8bit"] >= 48.50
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
    expected_pngs = [f"site_{i:02d}.png" for i in range(1, 11)]
    for ep in expected_pngs:
        assert ep in files, f"Missing {ep} in {assets_dir}"
    if assets_dir == TASK_DIR / "environment" / "assets":
        assert files == expected_pngs, f"Unexpected sidecars in environment/assets: {files}"

    # 2. Random-guess probability bound (<< 0.05)
    p_sets = (0.5**10) ** 3
    p_counts = 1.0
    for git in gt["sites"].values():
        tol_n = max(6, int(round(0.07 * git["boulder_count"])))
        p_counts *= min(1.0, (2 * tol_n + 1) / 600.0)
    p_joint = p_sets * p_counts * (0.044 / 0.65) ** 10 * (0.084 / 0.60) ** 10
    print(f"[Random Baseline] P_discrete_sets = {p_sets:.3e}, P_joint <= {p_joint:.3e} (<< 0.05)")
    assert p_sets < 0.001

    # 3. Blind 0-image constant baseline
    blind_sites = {
        f"site_{i:02d}": {
            "boulder_count": 220,
            "areal_packing_fraction": 0.12,
            "eq_diam_iqr_px": 5.0,
            "clark_evans_r": 0.96,
            "rim_shadow_dipole_8bit": 55.0,
        }
        for i in range(1, 11)
    }
    r_blind, rep_blind = eval_dict(gt, finalize_pred(blind_sites))
    print(f"[Baseline 0: Blind Constant] reward={r_blind} | {rep_blind['sites_all_ok']}")
    assert r_blind == 0

    imgs = {f"site_{i:02d}": np.array(Image.open(assets_dir / f"site_{i:02d}.png").convert("L")) for i in range(1, 11)}

    # 4. Baseline A: Global Otsu + MorphOpen
    s_otsu = {}
    for sid, im in imgs.items():
        _, bw = cv2.threshold(cv2.GaussianBlur(im, (3, 3), 0), 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        s_otsu[sid] = metrics_from_cc_labels(im.astype(np.float64), lbl, n_cc, st)
    r_otsu, rep_otsu = eval_dict(gt, finalize_pred(s_otsu))
    print(f"[Baseline A: Global Otsu + MorphOpen] reward={r_otsu} | {rep_otsu['sites_all_ok']} | count_ok={rep_otsu['sites_count_ok']}")
    assert r_otsu == 0

    # 5. Baseline B: Gaussian Adaptive Threshold
    s_adap = {}
    for sid, im in imgs.items():
        blur = cv2.GaussianBlur(im, (5, 5), 0)
        bw = (cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -5) > 0).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        s_adap[sid] = metrics_from_cc_labels(im.astype(np.float64), lbl, n_cc, st)
    r_adap, rep_adap = eval_dict(gt, finalize_pred(s_adap))
    print(f"[Baseline B: Gaussian Adaptive Threshold] reward={r_adap} | {rep_adap['sites_all_ok']} | count_ok={rep_adap['sites_count_ok']}")
    assert r_adap == 0

    # 6. Baseline C: Multi-Scale Difference-of-Gaussians (DoG) + Distance Watershed
    s_dog = {}
    for sid, im in imgs.items():
        f_im = im.astype(np.float32)
        dog = cv2.GaussianBlur(f_im, (0, 0), 1.4) - cv2.GaussianBlur(f_im, (0, 0), 5.0)
        bw = (dog > np.percentile(dog, 88)).astype(np.uint8)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        s_dog[sid] = metrics_from_cc_labels(im.astype(np.float64), lbl, n_cc, st)
    r_dog, rep_dog = eval_dict(gt, finalize_pred(s_dog))
    print(f"[Baseline C: Multi-Scale DoG Blob Detector] reward={r_dog} | {rep_dog['sites_all_ok']} | count_ok={rep_dog['sites_count_ok']}")
    assert r_dog == 0

    # 7. Exhaustive S_10 pairwise transposition uniqueness proof (>= 2.5x tol)
    sids = [f"site_{i:02d}" for i in range(1, 11)]
    min_swap = 999.0
    min_pair = ("", "")
    for i in range(len(sids)):
        for j in range(len(sids)):
            if i == j:
                continue
            gi, gj = gt["sites"][sids[i]], gt["sites"][sids[j]]
            tol_n = max(6, int(round(0.07 * gi["boulder_count"])))
            m = max(
                abs(gi["boulder_count"] - gj["boulder_count"]) / tol_n,
                abs(gi["areal_packing_fraction"] - gj["areal_packing_fraction"]) / 0.022,
                abs(gi["eq_diam_iqr_px"] - gj["eq_diam_iqr_px"]) / 0.55,
                abs(gi["clark_evans_r"] - gj["clark_evans_r"]) / 0.042,
                abs(gi["rim_shadow_dipole_8bit"] - gj["rim_shadow_dipole_8bit"]) / 3.20,
            )
            if m < min_swap:
                min_swap = m
                min_pair = (sids[i], sids[j])
    print(f"[Global Uniqueness S_10] Min directed pairwise swap margin = {min_swap:.3f}x tol on {min_pair} (>= 2.5x)")
    assert min_swap >= 2.5

    # 8. Exact Decimal inclusive/exclusive boundary probes
    r_gt, _ = eval_dict(gt, gt)
    assert r_gt == 1

    for sgn in (1, -1):
        p_in = copy.deepcopy(gt)
        g1 = gt["sites"]["site_01"]
        tol_n1 = max(6, int(round(0.07 * g1["boulder_count"])))
        p_in["sites"]["site_01"]["boulder_count"] = g1["boulder_count"] + sgn * tol_n1
        p_in["sites"]["site_01"]["areal_packing_fraction"] = float(
            Decimal(str(g1["areal_packing_fraction"])) + Decimal(sgn) * Decimal("0.022")
        )
        p_in["sites"]["site_01"]["eq_diam_iqr_px"] = float(
            Decimal(str(g1["eq_diam_iqr_px"])) + Decimal(sgn) * Decimal("0.55")
        )
        p_in["sites"]["site_01"]["clark_evans_r"] = float(
            Decimal(str(g1["clark_evans_r"])) + Decimal(sgn) * Decimal("0.042")
        )
        p_in["sites"]["site_01"]["rim_shadow_dipole_8bit"] = float(
            Decimal(str(g1["rim_shadow_dipole_8bit"])) + Decimal(sgn) * Decimal("3.20")
        )
        r_in, rep_in = eval_dict(gt, p_in)
        assert r_in == 1, f"Inclusive boundary failed: {rep_in}"

        p_out = copy.deepcopy(gt)
        p_out["sites"]["site_01"]["clark_evans_r"] = float(
            Decimal(str(g1["clark_evans_r"])) + Decimal(sgn) * Decimal("0.0421")
        )
        r_out, _ = eval_dict(gt, p_out)
        assert r_out == 0, "Exclusive boundary failed to reject"

    # 9. Malformed non-hashable ID-list probes ([{}], [[]], [123]) + 1e1000000 exponent bomb
    for field in ("high_packing_site_ids", "coarse_sfd_tail_site_ids", "high_relief_dipole_site_ids"):
        for bad_list in ([{}], [[]], [123], ["site_01", "site_01"], ["site_99"]):
            p_bad = copy.deepcopy(gt)
            p_bad["cohort_summary"][field] = bad_list
            r_bad, rep_bad = eval_dict(gt, p_bad)
            assert r_bad == 0 and rep_bad.get("pass") is False and "error" in rep_bad

    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        raw_bomb = json.dumps(gt).replace(
            str(gt["sites"]["site_01"]["clark_evans_r"]), "1e1000000", 1
        )
        tf.write(raw_bomb)
        bomb_p = Path(tf.name)
    try:
        r_b, rep_b = evaluate.grade(gt, bomb_p)
        assert r_b == 0 and rep_b.get("pass") is False
    finally:
        bomb_p.unlink(missing_ok=True)

    print("ALL ABLATION, UNIQUENESS, BOUNDARY & FUZZ CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
