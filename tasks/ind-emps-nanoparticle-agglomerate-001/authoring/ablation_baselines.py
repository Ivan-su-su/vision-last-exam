#!/usr/bin/env python3
"""Classical CV, 0-image anti-shortcut, and exact Decimal boundary ablation suite.

Runs inside vle-pinned-cv413:latest across --assets-dir / --workspace (auto-detecting
TASK_DIR/environment/assets and /workspace) to verify:
  1. Zero auxiliary sidecar files in environment/assets/.
  2. 0-image blind prior baseline scores reward = 0 (0/12 panels exact).
  3. Otsu global threshold + 2D connected components scores reward = 0 (0/12 panels exact).
  4. Adaptive Gaussian threshold + 2D connected components scores reward = 0 (0/12 panels exact).
  5. Euclidean Distance-Transform Peak Watershed scores reward = 0 (0/12 panels exact).
  6. Circular Hough Transform (cv2.HoughCircles) scores reward = 0 (0/12 panels exact).
  7. Exact Decimal inclusive/exclusive pass boundaries (+-tol -> reward=1; +-tol +- eps -> reward=0)
     and binary-inexact decimals (.99 / .01).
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
from typing import Any, Callable, Dict, List, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

THIS_DIR = Path(__file__).resolve().parent
TASK_DIR = THIS_DIR.parent
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))

import evaluate  # noqa: E402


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
    raise FileNotFoundError("Could not locate micrograph_01.png..micrograph_12.png")


def score_dict(gt: Dict[str, Any], payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pred.json"
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return evaluate.grade(gt, p)


def quantiles_from_areas(areas_px: List[float], scale_guess: float) -> Tuple[int, float, float, float]:
    if not areas_px:
        return 1, round(scale_guess * 10.0, 2), round(scale_guess * 15.0, 2), round(scale_guess * 20.0, 2)
    diams = sorted(scale_guess * 2.0 * math.sqrt(a / math.pi) for a in areas_px)
    q10, q50, q90 = np.percentile(diams, [10, 50, 90], method="linear")
    return len(diams), round(float(q10), 2), round(float(q50), 2), round(float(q90), 2)


def extract_unclipped_cc_areas(bw: np.ndarray) -> List[float]:
    H, W = bw.shape
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(bw)
    areas: List[float] = []
    for idx in range(1, n_cc):
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        a = float(stats[idx, cv2.CC_STAT_AREA])
        if a < 30:
            continue
        if x <= 2 or y <= 2 or (x + w) >= (W - 2) or (y + h) >= (H - 2):
            continue
        areas.append(a)
    return areas


def run_cv_baseline(
    mic_dir: Path,
    gt: Dict[str, Any],
    seg_fn: Callable[[np.ndarray], List[float]],
    give_oracle_scale: bool = False,
) -> Tuple[int, Dict[str, Any]]:
    pred: Dict[str, Any] = {"micrographs": {}}
    for mid in sorted(gt["micrographs"].keys()):
        gray = cv2.imread(str(mic_dir / f"{mid}.png"), cv2.IMREAD_GRAYSCALE)
        assert gray is not None
        areas = seg_fn(gray)
        sc = float(gt["micrographs"][mid]["scale_nm_per_px"]) if give_oracle_scale else 1.0
        cnt, d10, d50, d90 = quantiles_from_areas(areas, sc)
        pred["micrographs"][mid] = {
            "unclipped_particle_count": max(1, cnt),
            "scale_nm_per_px": sc,
            "d10_nm": max(0.01, d10),
            "d50_nm": max(0.01, d50),
            "d90_nm": max(0.01, d90),
        }
    return score_dict(gt, pred)


def otsu_cc(gray: np.ndarray) -> List[float]:
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if np.count_nonzero(bw) > 0.65 * bw.size:
        bw = 255 - bw
    return extract_unclipped_cc_areas(bw)


def adaptive_cc(gray: np.ndarray) -> List[float]:
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 6)
    return extract_unclipped_cc_areas(bw)


def edt_watershed(gray: np.ndarray) -> List[float]:
    H, W = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if np.count_nonzero(bw) > 0.65 * bw.size:
        bw = 255 - bw
    edt = ndi.distance_transform_edt(bw > 0)
    peaks = (edt == ndi.maximum_filter(edt, size=15)) & (edt >= 5.0)
    markers, n_m = ndi.label(peaks)
    if n_m == 0:
        return []
    markers = markers + 1
    markers[bw == 0] = 1
    color = cv2.cvtColor(blur, cv2.COLOR_GRAY2BGR)
    ws = cv2.watershed(color, markers.astype(np.int32))
    areas: List[float] = []
    for lbl in range(2, n_m + 2):
        ys, xs = np.where(ws == lbl)
        if xs.size < 30:
            continue
        if xs.min() <= 2 or ys.min() <= 2 or xs.max() >= W - 3 or ys.max() >= H - 3:
            continue
        areas.append(float(xs.size))
    return areas


def hough_circles(gray: np.ndarray) -> List[float]:
    H, W = gray.shape
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    hc = cv2.HoughCircles(
        blur, cv2.HOUGH_GRADIENT, dp=1.2, minDist=16, param1=80, param2=26, minRadius=6, maxRadius=75
    )
    if hc is None:
        return []
    areas: List[float] = []
    for cx, cy, r in hc[0]:
        if (cx - r) <= 2.3 or (cy - r) <= 2.3 or (cx + r) >= (W - 2.3) or (cy + r) >= (H - 2.3):
            continue
        areas.append(float( math.pi * r * r ))
    return areas


def main() -> int:
    parser = argparse.ArgumentParser(description="Slot C classical CV & Decimal boundary ablations")
    parser.add_argument("--assets-dir", default=None, help="Path to environment/assets or /workspace")
    parser.add_argument("--workspace", default=None, help="Alias for --assets-dir /workspace")
    args = parser.parse_args()

    mic_dir = resolve_micrographs_dir(args.assets_dir or args.workspace)
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    print(f"=== Slot C Ablation & Boundary Verification (assets: {mic_dir}) ===")

    # 1. Zero sidecar audit
    assets_root = TASK_DIR / "environment" / "assets"
    if assets_root.is_dir():
        all_assets = sorted(p.relative_to(assets_root).as_posix() for p in assets_root.rglob("*") if p.is_file())
        non_png = [p for p in all_assets if not p.endswith(".png")]
        assert len(all_assets) == 12 and not non_png, f"Unexpected asset files: {all_assets}"
        print("  [PASS] Zero sidecar files: environment/assets contains strictly 12 PNG micrographs")

    # 2. 0-image blind baseline
    blind_pred = {
        "micrographs": {
            mid: {
                "unclipped_particle_count": 80,
                "scale_nm_per_px": 1.0,
                "d10_nm": 30.0,
                "d50_nm": 50.0,
                "d90_nm": 70.0,
            }
            for mid in gt["micrographs"]
        }
    }
    rew_b, rep_b = score_dict(gt, blind_pred)
    assert rew_b == 0 and rep_b["micrographs_exact"] == "0/12", f"Blind baseline did not score 0/12: {rep_b}"
    print(f"  [PASS] 0-image blind constant baseline -> reward={rew_b} ({rep_b['micrographs_exact']} exact, {rep_b['subchecks_passed']} subchecks)")

    # 3. Classical CV baselines (even when gifted exact Oracle scale_nm_per_px!)
    for name, fn in [
        ("Otsu + 2D Connected Components (even w/ Oracle scale)", otsu_cc),
        ("Adaptive Gaussian + 2D Connected Components (even w/ Oracle scale)", adaptive_cc),
        ("Euclidean Distance-Transform Watershed (even w/ Oracle scale)", edt_watershed),
        ("Circular Hough Transform cv2.HoughCircles (even w/ Oracle scale)", hough_circles),
    ]:
        rew, rep = run_cv_baseline(mic_dir, gt, fn, give_oracle_scale=True)
        assert rew == 0, f"{name} unexpectedly passed: {rep}"
        print(f"  [PASS] {name} -> reward={rew} ({rep['micrographs_exact']} panels exact, {rep['subchecks_passed']} subchecks)")

    # 4. Exact Decimal inclusive/exclusive boundary & binary-inexact (.99/.01) tests (Rule #6)
    oracle = {"micrographs": copy.deepcopy(gt["micrographs"])}
    rew_o, rep_o = score_dict(gt, oracle)
    assert rew_o == 1, f"Oracle GT failed: {rep_o}"

    m01 = gt["micrographs"]["micrograph_01"]
    g_cnt = Decimal(str(m01["unclipped_particle_count"]))  # 69 -> 0.05*69 = 3.45 -> +-3 integers pass, +-4 fails
    g_sc = Decimal(str(m01["scale_nm_per_px"]))
    g_d10 = Decimal(str(m01["d10_nm"]))
    g_d50 = Decimal(str(m01["d50_nm"]))
    g_d90 = Decimal(str(m01["d90_nm"]))
    sc_tol = Decimal(str(gt["scale_rel_tolerance"])) * g_sc
    d_rel = Decimal(str(gt["diameter_rel_tolerance"]))

    # Inclusive upper & lower exact Decimal bounds (preserving d10 <= d50 <= d90)
    for sign_label, mult in [("upper_inclusive", Decimal("1")), ("lower_inclusive", Decimal("-1"))]:
        p_inc = copy.deepcopy(oracle)
        p_inc["micrographs"]["micrograph_01"]["unclipped_particle_count"] = int(g_cnt + mult * Decimal("3"))
        raw_json = json.dumps(p_inc)
        exact_sc = str(g_sc + mult * sc_tol)
        raw_json = raw_json.replace(f'"scale_nm_per_px": {m01["scale_nm_per_px"]}', f'"scale_nm_per_px": {exact_sc}', 1)
        for qk, gq in [("d10_nm", g_d10), ("d50_nm", g_d50), ("d90_nm", g_d90)]:
            exact_q = str(gq + mult * (d_rel * gq))
            raw_json = raw_json.replace(f'"{qk}": {m01[qk]}', f'"{qk}": {exact_q}', 1)
        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "inc.json"
            pf.write_text(raw_json, encoding="utf-8")
            r_inc, rep_inc = evaluate.grade(gt, pf)
            assert r_inc == 1, f"{sign_label} exact Decimal boundary failed: {rep_inc}"

    # Exclusive +0.000001 outside Decimal bound -> reward = 0
    d90_tol = d_rel * g_d90
    for field_name, base_val, exact_out in [
        ("unclipped_particle_count", str(m01["unclipped_particle_count"]), str(int(g_cnt + Decimal("4")))),
        ("scale_nm_per_px", str(m01["scale_nm_per_px"]), str(g_sc + sc_tol + Decimal("0.000001"))),
        ("d90_nm", str(m01["d90_nm"]), str(g_d90 + d90_tol + Decimal("0.000001"))),
    ]:
        raw_exc = json.dumps(oracle).replace(f'"{field_name}": {base_val}', f'"{field_name}": {exact_out}', 1)
        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "exc.json"
            pf.write_text(raw_exc, encoding="utf-8")
            r_exc, _ = evaluate.grade(gt, pf)
            assert r_exc == 0, f"Exclusive boundary on {field_name} ({exact_out}) failed to reject!"

    # Binary-inexact .99 / .01 decimal representations inside pass window
    p_inexact = copy.deepcopy(oracle)
    p_inexact["micrographs"]["micrograph_01"]["d10_nm"] = 74.99
    p_inexact["micrographs"]["micrograph_01"]["d50_nm"] = 78.01
    r_inx, _ = score_dict(gt, p_inexact)
    assert r_inx == 1, "Binary-inexact .99/.01 inside tolerance failed!"
    print("  [PASS] Exact Decimal inclusive (+-tol -> 1), exclusive (+-tol+1e-6 -> 0), and .99/.01 checks verified")
    print("ALL ABLATION & BOUNDARY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
