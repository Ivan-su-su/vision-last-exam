#!/usr/bin/env python3
"""Classical CV & Prior Ablation Baselines + Exact Decimal Verifier Boundary Audit
for bio-stomata-aperture-complex-001.

Verifies:
1. Zero sidecars or extra files in the packaged micrographs directory (strictly micrograph_01.jpg..micrograph_12.jpg).
2. Random uniform guessing probability P_random << 1e-15 (<< 0.05) across all 60 graded outputs.
3. Four classical CV + biological prior baselines evaluated directly on the 12 5-MP micrographs all score reward = 0:
   - Baseline 1: Zero-image biological prior (typical grass stomatal density, ratio, aperture, 90-deg axis)
   - Baseline 2: Global Otsu luminance thresholding + connected-component blob & central hole detector
   - Baseline 3: Adaptive Gaussian thresholding + morphological ellipse fitting + Sobel orientation
   - Baseline 4: Multi-scale Difference-of-Gaussians (DoG) blob detector + dark-lumen slit threshold
4. Exact Decimal verifier inclusive/exclusive boundary checks AND 0/180-deg periodic wraparound seam check.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "tests"))
import evaluate  # noqa: E402


def resolve_assets_and_micrographs(cli_path: str | None) -> Tuple[Path, Path]:
    candidates: List[Path] = []
    if cli_path:
        p = Path(cli_path)
        candidates.extend([p / "micrographs", p / "assets" / "micrographs", p])
    candidates.extend(
        [
            TASK_DIR / "environment" / "assets" / "micrographs",
            Path("/workspace/micrographs"),
            Path("/workspace/assets/micrographs"),
        ]
    )
    for c in candidates:
        if (c / "micrograph_01.jpg").is_file():
            return c.parent, c
    raise FileNotFoundError(f"Could not locate micrograph_01.jpg in candidates: {candidates}")


def grade_pred(gt: Dict[str, Any], pred_mics: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump({"micrographs": pred_mics}, tf)
        p = Path(tf.name)
    try:
        return evaluate.grade(gt, p)
    finally:
        p.unlink(missing_ok=True)


def check_zero_sidecars(assets_root: Path, mic_dir: Path) -> None:
    expected = {f"micrograph_{i:02d}.jpg" for i in range(1, 13)}
    actual = {p.name for p in mic_dir.iterdir() if not p.name.startswith(".")}
    assert actual == expected, f"Unexpected files in {mic_dir}: {sorted(actual ^ expected)}"
    if assets_root.name == "assets":
        root_files = [p.relative_to(assets_root).as_posix() for p in assets_root.rglob("*") if p.is_file()]
        exp_rel = sorted(f"micrographs/micrograph_{i:02d}.jpg" for i in range(1, 13))
        assert sorted(root_files) == exp_rel, f"Sidecar files found in assets/: {root_files}"


def compute_random_pass_upper_bound(gt: Dict[str, Any]) -> float:
    # Conservative physiological priors: N_uncl in [20, 120], N_open in [0, N_uncl],
    # G/C ratio in [0.20, 0.85], P/C% in [0.0, 10.0], axis in [0, 180)
    log10_p = 0.0
    for mid, g in gt["micrographs"].items():
        ctol = max(3.0, 0.06 * g["unclipped_stomata_count"])
        p_c = min(1.0, (2.0 * math.floor(ctol) + 1.0) / 101.0)
        otol = max(2.0, 0.08 * g["open_pore_stomata_count"])
        p_o = min(1.0, (2.0 * math.floor(otol) + 1.0) / max(10.0, float(g["unclipped_stomata_count"]) + 1.0))
        p_g = min(1.0, (2.0 * 0.04) / 0.65)
        ptol = max(0.45, 0.12 * g["mean_open_pore_to_complex_pct"])
        p_p = min(1.0, (2.0 * ptol) / 10.0)
        p_a = (2.0 * 4.5) / 180.0
        log10_p += math.log10(p_c * p_o * p_g * p_p * p_a)
    return 10.0 ** max(-300.0, log10_p)


def sobel_file_axis(gray_small: np.ndarray) -> float:
    gx = cv2.Sobel(gray_small, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_small, cv2.CV_64F, 0, 1, ksize=3)
    ang = 0.5 * math.degrees(math.atan2(2.0 * float(np.mean(gx * gy)), float(np.mean(gx * gx - gy * gy))))
    return round(float((ang + 90.0) % 180.0), 2)


def run_classical_baselines(mic_dir: Path, gt: Dict[str, Any]) -> None:
    mids = sorted(gt["micrographs"].keys())

    # Baseline 1: Zero-image biological prior
    b1 = {
        mid: {
            "unclipped_stomata_count": 55,
            "open_pore_stomata_count": 20,
            "median_guard_to_complex_ratio": 0.48,
            "mean_open_pore_to_complex_pct": 3.0,
            "dominant_stomatal_axis_deg": 90.0,
        }
        for mid in mids
    }

    b2: Dict[str, Any] = {}
    b3: Dict[str, Any] = {}
    b4: Dict[str, Any] = {}

    for mid in mids:
        bgr = cv2.imread(str(mic_dir / f"{mid}.jpg"), cv2.IMREAD_COLOR)
        assert bgr is not None
        H, W = bgr.shape[:2]
        # Work at 0.5x (1280x1024) for deterministic classical CV segmentation baselines, scaling areas by 4x
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        sm = cv2.GaussianBlur(cv2.resize(gray, (W // 2, H // 2), interpolation=cv2.INTER_AREA), (5, 5), 1.2)
        Hs, Ws = sm.shape
        ax_est = sobel_file_axis(sm)

        # Baseline 2: Global Otsu + connected components
        _, otsu = cv2.threshold(sm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(otsu)
        blobs2 = []
        for k in range(1, n_lbl):
            x, y, bw, bh, area = [int(v) for v in stats[k]]
            if 220 <= area <= 3500 and x >= 2 and y >= 2 and (x + bw) <= Ws - 3 and (y + bh) <= Hs - 3:
                blobs2.append((x, y, bw, bh, area))
        n_c2 = max(1, len(blobs2))
        open2 = 0
        pcts2 = []
        for x, y, bw, bh, area in blobs2:
            patch = sm[y : y + bh, x : x + bw]
            dark = int(np.sum(patch < np.percentile(sm, 12)))
            if dark >= 12:
                open2 += 1
                pcts2.append(min(50.0, 100.0 * dark / float(area)))
        b2[mid] = {
            "unclipped_stomata_count": n_c2,
            "open_pore_stomata_count": min(n_c2, open2),
            "median_guard_to_complex_ratio": 0.52,
            "mean_open_pore_to_complex_pct": round(float(np.mean(pcts2)), 3) if pcts2 else 0.0,
            "dominant_stomatal_axis_deg": ax_est,
        }

        # Baseline 3: Adaptive Gaussian threshold + morphological closing + contour ellipse fit
        adap = cv2.adaptiveThreshold(sm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 4)
        closed = cv2.morphologyEx(adap, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        c3_list = []
        angs3 = []
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if 260.0 <= area <= 3200.0 and len(cnt) >= 5:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if x >= 2 and y >= 2 and (x + bw) <= Ws - 3 and (y + bh) <= Hs - 3:
                    _, (d1, d2), ang_cw = cv2.fitEllipse(cnt)
                    aspect = max(d1, d2) / max(1.0, min(d1, d2))
                    if 1.25 <= aspect <= 4.0:
                        c3_list.append((x, y, bw, bh, area))
                        angs3.append((ang_cw if d1 >= d2 else ang_cw + 90.0) % 180.0)
        n_c3 = max(1, len(c3_list))
        open3, ratios3, pcts3 = 0, [], []
        for x, y, bw, bh, area in c3_list:
            sub = sm[y : y + bh, x : x + bw]
            cy0, cy1 = max(0, bh // 4), min(bh, (3 * bh) // 4)
            cx0, cx1 = max(0, bw // 4), min(bw, (3 * bw) // 4)
            core = sub[cy0:cy1, cx0:cx1]
            ratios3.append(min(0.95, max(0.15, float(core.size) / max(1.0, area))))
            dark_px = int(np.sum(core < (float(np.median(sub)) - 22.0)))
            if dark_px >= 10:
                open3 += 1
                pcts3.append(min(40.0, 100.0 * dark_px / max(1.0, area)))
        if angs3:
            s2 = sum(math.sin(math.radians(2.0 * a)) for a in angs3)
            c2 = sum(math.cos(math.radians(2.0 * a)) for a in angs3)
            ax3 = round(float((0.5 * math.degrees(math.atan2(s2, c2))) % 180.0), 2)
        else:
            ax3 = ax_est
        b3[mid] = {
            "unclipped_stomata_count": n_c3,
            "open_pore_stomata_count": min(n_c3, open3),
            "median_guard_to_complex_ratio": round(float(np.median(ratios3)), 4) if ratios3 else 0.45,
            "mean_open_pore_to_complex_pct": round(float(np.mean(pcts3)), 3) if pcts3 else 0.0,
            "dominant_stomatal_axis_deg": ax3,
        }

        # Baseline 4: Multi-scale Difference-of-Gaussians (DoG) stomatal-scale bandpass + dark-lumen detector
        g_narrow = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 7.0)
        g_wide = cv2.GaussianBlur(sm.astype(np.float32), (0, 0), 18.0)
        dog = g_narrow - g_wide
        dog_bin = (dog > float(np.percentile(dog, 82))).astype(np.uint8) * 255
        dog_bin = cv2.morphologyEx(dog_bin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n4, _, st4, _ = cv2.connectedComponentsWithStats(dog_bin)
        blobs4 = []
        for k in range(1, n4):
            x, y, bw, bh, area = [int(v) for v in st4[k]]
            if 180 <= area <= 2800 and x >= 2 and y >= 2 and (x + bw) <= Ws - 3 and (y + bh) <= Hs - 3:
                blobs4.append((x, y, bw, bh, area))
        n_c4 = max(1, len(blobs4))
        open4, pcts4 = 0, []
        for x, y, bw, bh, area in blobs4:
            sub = sm[y : y + bh, x : x + bw]
            slit_px = int(np.sum(sub < (float(np.mean(sub)) - 26.0)))
            if slit_px >= 9:
                open4 += 1
                pcts4.append(min(35.0, 100.0 * slit_px / float(area)))
        b4[mid] = {
            "unclipped_stomata_count": n_c4,
            "open_pore_stomata_count": min(n_c4, open4),
            "median_guard_to_complex_ratio": 0.46,
            "mean_open_pore_to_complex_pct": round(float(np.mean(pcts4)), 3) if pcts4 else 0.0,
            "dominant_stomatal_axis_deg": ax_est,
        }

    for name, pred in [
        ("zero_image_prior", b1),
        ("global_otsu_cc", b2),
        ("adaptive_gauss_ellipse", b3),
        ("multiscale_dog_slit", b4),
    ]:
        rew, rep = grade_pred(gt, pred)
        sub_ok = sum(sum(1 for v in m["checks"].values() if v) for m in rep["per_micrograph"].values())
        print(f"[BASELINE {name:24s}] reward={rew}, micrographs_passed={rep['micrographs_passed']}/12, subchecks={sub_ok}/60")
        assert rew == 0, f"Baseline {name} unexpectedly scored reward=1!"


def verify_exact_decimal_boundaries_and_wraparound(gt: Dict[str, Any]) -> None:
    oracle = {
        mid: {k: v for k, v in vals.items() if k not in ("width", "height", "active_fov_height")}
        for mid, vals in gt["micrographs"].items()
    }
    assert grade_pred(gt, oracle)[0] == 1, "Oracle must pass!"

    # Inclusive upper tolerance edge on micrograph_02 (has non-zero open_pore_stomata_count=54)
    m2 = copy.deepcopy(oracle)
    # unclipped_stomata_count=64 -> tol = max(3, 0.06*64=3.84) -> +3 passes, +4 fails
    m2["micrograph_02"]["unclipped_stomata_count"] = 67
    # open_pore_stomata_count=54 -> tol = max(2, 0.08*54=4.32) -> +4 passes, +5 fails
    m2["micrograph_02"]["open_pore_stomata_count"] = 58
    # guard_ratio=0.5186 -> +0.04 = 0.5586 passes
    m2["micrograph_02"]["median_guard_to_complex_ratio"] = 0.5586
    # pore_pct=5.092 -> tol = max(0.45, 0.12*5.092=0.61104) -> 5.70304 passes
    m2["micrograph_02"]["mean_open_pore_to_complex_pct"] = 5.70304
    # axis_deg=84.29 -> +4.5 = 88.79 passes
    m2["micrograph_02"]["dominant_stomatal_axis_deg"] = 88.79
    assert grade_pred(gt, m2)[0] == 1, "Exact inclusive tolerance edge failed!"

    for field, bad_val in [
        ("unclipped_stomata_count", 68),
        ("open_pore_stomata_count", 59),
        ("median_guard_to_complex_ratio", 0.55861),
        ("mean_open_pore_to_complex_pct", 5.70305),
        ("dominant_stomatal_axis_deg", 88.7901),
    ]:
        bad = copy.deepcopy(oracle)
        bad["micrograph_02"][field] = bad_val
        assert grade_pred(gt, bad)[0] == 0, f"Just-outside tolerance on {field}={bad_val} failed to reject!"

    # Explicit 0 / 180 deg axial periodic wraparound seam probe
    gt_wrap = copy.deepcopy(gt)
    gt_wrap["micrographs"]["micrograph_01"]["dominant_stomatal_axis_deg"] = 1.5
    p_wrap_ok = copy.deepcopy(oracle)
    p_wrap_ok["micrograph_01"]["dominant_stomatal_axis_deg"] = 177.0  # wraparound distance = 4.5 deg <= 4.5
    assert grade_pred(gt_wrap, p_wrap_ok)[0] == 1, "0/180 wraparound inclusive boundary (1.5 vs 177.0 = 4.5 deg) failed!"

    p_wrap_fail = copy.deepcopy(oracle)
    p_wrap_fail["micrograph_01"]["dominant_stomatal_axis_deg"] = 176.99  # wraparound distance = 4.51 deg > 4.5
    assert grade_pred(gt_wrap, p_wrap_fail)[0] == 0, "0/180 wraparound exclusive boundary (1.5 vs 176.99 = 4.51 deg) failed to reject!"

    # Domain bound checks: axis == 180.0 rejected, open > unclipped rejected
    p_dom1 = copy.deepcopy(oracle)
    p_dom1["micrograph_01"]["dominant_stomatal_axis_deg"] = 180.0
    assert grade_pred(gt, p_dom1)[0] == 0, "dominant_stomatal_axis_deg=180.0 must be rejected ([0, 180) half-open)!"

    p_dom2 = copy.deepcopy(oracle)
    p_dom2["micrograph_01"]["open_pore_stomata_count"] = 55  # > unclipped_stomata_count=54
    assert grade_pred(gt, p_dom2)[0] == 0, "open_pore_stomata_count > unclipped_stomata_count must be rejected!"
    print("[DECIMAL BOUNDARY & 0/180 WRAPAROUND PROBES] All inclusive, exclusive, and wraparound seam checks PASSED.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", default=None)
    ap.add_argument("--workspace", default=None)
    args = ap.parse_args()

    assets_root, mic_dir = resolve_assets_and_micrographs(args.assets_dir or args.workspace)
    check_zero_sidecars(assets_root, mic_dir)

    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    p_rand = compute_random_pass_upper_bound(gt)
    print(f"[ZERO SIDECARS & ANTI-GAMING] 12/12 sanitized JPEGs verified (0 sidecars); P_random upper bound = {p_rand:.3e} (<< 0.05)")
    assert p_rand < 1e-15

    run_classical_baselines(mic_dir, gt)
    verify_exact_decimal_boundaries_and_wraparound(gt)
    print("ALL CLASSICAL ABLATION BASELINES AND VERIFIER BOUNDARY PROBES PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
