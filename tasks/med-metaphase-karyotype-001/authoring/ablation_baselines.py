#!/usr/bin/env python3
"""Ablation, classical CV baseline, and exact Decimal boundary audit for med-metaphase-karyotype-001."""
from __future__ import annotations

import copy
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

TASK_DIR = Path(__file__).resolve().parent.parent
GT_PATH = TASK_DIR / "tests" / "gt.json"
EVAL_PY = TASK_DIR / "tests" / "evaluate.py"
SPREADS_DIR = TASK_DIR / "environment" / "assets" / "spreads"
SPREAD_IDS = [f"spread_{i:02d}" for i in range(1, 15)]
VALID_CLASSES = ("hypodiploid", "euploid", "hyperdiploid", "polyploid")


def iscn_class(n: int) -> str:
    if n <= 45:
        return "hypodiploid"
    if n == 46:
        return "euploid"
    if n <= 68:
        return "hyperdiploid"
    return "polyploid"


def build_submission_from_counts(counts: dict[str, int]) -> dict:
    spreads = {
        sid: {"chromosome_count": int(counts[sid]), "ploidy_class": iscn_class(int(counts[sid]))}
        for sid in SPREAD_IDS
    }
    tot = sum(counts.values())
    mean_v = float(
        (Decimal(tot) / Decimal(len(SPREAD_IDS))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
    )
    cc = {c: sum(1 for v in spreads.values() if v["ploidy_class"] == c) for c in VALID_CLASSES}
    aneu = sorted(sid for sid in SPREAD_IDS if counts[sid] != 46)
    ranked = sorted(SPREAD_IDS, key=lambda s: (-counts[s], s))
    return {
        "spreads": spreads,
        "cohort_summary": {
            "total_chromosomes": tot,
            "mean_chromosomes_per_spread": mean_v,
            "class_counts": cc,
            "aneuploid_or_polyploid_spread_ids": aneu,
            "top_3_highest_count_spreads": ranked[:3],
        },
    }


def run_eval_payload(raw_bytes: bytes) -> tuple[int, dict]:
    tmp = Path(tempfile.mkdtemp(prefix="vle_abl_med_"))
    try:
        ans = tmp / "answer.json"
        log_d = tmp / "logs"
        ans.write_bytes(raw_bytes)
        proc = subprocess.run(
            [sys.executable, str(EVAL_PY), "--answer", str(ans), "--gt", str(GT_PATH), "--log-dir", str(log_d)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"evaluate.py exited non-zero: {proc.returncode}"
        assert not (log_d / ("reward" + ".json")).exists(), "Forbidden JSON reward file written!"
        rew = int((log_d / "reward.txt").read_text(encoding="utf-8").strip())
        rep = json.loads((log_d / "report.json").read_text(encoding="utf-8"))
        return rew, rep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_counts = {sid: int(gt["spreads"][sid]["chromosome_count"]) for sid in SPREAD_IDS}
    oracle_obj = build_submission_from_counts(gt_counts)

    # 1. Oracle pass check
    rew, rep = run_eval_payload(json.dumps(oracle_obj).encode("utf-8"))
    assert rew == 1, f"Oracle failed: {rep}"
    print("[PASS] 1. Oracle submission -> reward = 1")

    # 2. Random valid-schema Monte Carlo (10,000 trials in grade_submission directly for speed + subprocess spot check)
    sys.path.insert(0, str(TASK_DIR / "tests"))
    import evaluate as ev  # type: ignore

    rng = random.Random(20261229)
    wins = 0
    for t in range(10000):
        rc = {sid: rng.randint(40, 95) for sid in SPREAD_IDS}
        cand = build_submission_from_counts(rc)
        cand["cohort_summary"]["mean_chromosomes_per_spread"] = Decimal(
            str(cand["cohort_summary"]["mean_chromosomes_per_spread"])
        )
        r_i, _ = ev.grade_submission(cand, gt)
        wins += r_i
        if t < 5:
            rw_sub, _ = run_eval_payload(json.dumps(build_submission_from_counts(rc)).encode("utf-8"))
            assert rw_sub == 0
    assert wins == 0, f"Random Monte Carlo had {wins} unexpected passes"
    print("[PASS] 2. Random valid-schema Monte Carlo (0/10,000 = 0.0000%, analytical < 3.8e-9) -> reward = 0")

    # 3. Text-only modal human diploid prior (46, euploid everywhere)
    modal_obj = build_submission_from_counts({sid: 46 for sid in SPREAD_IDS})
    rew_m, rep_m = run_eval_payload(json.dumps(modal_obj).encode("utf-8"))
    assert rew_m == 0
    print(
        f"[PASS] 3. Text-only modal diploid (46/euploid) baseline -> reward = 0 "
        f"(classes={rep_m['details']['spread_class_passed']}, total_err={rep_m['details']['total_chromosomes_err']})"
    )

    # 4. Classical OpenCV Otsu Connected-Components + Interphase-Nucleus Circularity Filter baseline
    cc_counts = {}
    ws_counts = {}
    for sid in SPREAD_IDS:
        im = np.array(Image.open(SPREADS_DIR / f"{sid}.png").convert("RGB"))
        g = im[:, :, 1].astype(np.float32)
        bg = cv2.GaussianBlur(g, (0, 0), 65.0)
        diff = np.clip(bg - g, 0, None)
        diff_u8 = np.clip(diff * (255.0 / max(float(diff.max()), 1.0)), 0, 255).astype(np.uint8)
        _, bw = cv2.threshold(diff_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(bw)
        clean_mask = np.zeros_like(bw)
        cc_n = 0
        for k in range(1, num_lbl):
            area = stats[k, cv2.CC_STAT_AREA]
            if area < 220:
                continue
            comp = (lbl == k).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            perim = max(cv2.arcLength(cnts[0], True), 1e-3)
            circ = 4.0 * np.pi * area / (perim * perim)
            if area > 5500 and circ > 0.45:
                continue
            clean_mask[lbl == k] = 255
            cc_n += 1
        cc_counts[sid] = cc_n

        dist = cv2.distanceTransform(clean_mask, cv2.DIST_L2, 5)
        dist_s = cv2.GaussianBlur(dist, (9, 9), 2.0)
        local_max = (dist_s == ndi.maximum_filter(dist_s, size=19)) & (dist_s > 3.5)
        _, ws_n = ndi.label(local_max)
        ws_counts[sid] = int(ws_n)

    rew_cc, rep_cc = run_eval_payload(json.dumps(build_submission_from_counts(cc_counts)).encode("utf-8"))
    assert rew_cc == 0
    print(
        f"[PASS] 4. Classical OpenCV Otsu-CC + nucleus-filter baseline -> reward = 0 "
        f"(counts={rep_cc['details']['spread_count_passed']}, classes={rep_cc['details']['spread_class_passed']})"
    )

    rew_ws, rep_ws = run_eval_payload(json.dumps(build_submission_from_counts(ws_counts)).encode("utf-8"))
    assert rew_ws == 0
    print(
        f"[PASS] 5. Classical Distance-Transform Watershed baseline -> reward = 0 "
        f"(counts={rep_ws['details']['spread_count_passed']}, classes={rep_ws['details']['spread_class_passed']})"
    )

    # 6. Exact Decimal inclusive & exclusive tolerance boundary checks
    gt_mean = Decimal(str(gt["cohort_summary"]["mean_chromosomes_per_spread"]))
    tol_mean = Decimal(str(gt["tolerances"]["mean_chromosomes_per_spread_abs"]))
    for delta, expected in [
        (tol_mean, 1),
        (-tol_mean, 1),
        (Decimal("0.2999"), 1),
        (-Decimal("0.2999"), 1),
        (tol_mean + Decimal("0.0001"), 0),
        (-tol_mean - Decimal("0.0001"), 0),
    ]:
        mut = copy.deepcopy(oracle_obj)
        target_str = str(gt_mean + delta)
        # Embed exact decimal token in raw JSON without binary float rounding
        raw_json = json.dumps(mut).replace(
            f'"mean_chromosomes_per_spread": {mut["cohort_summary"]["mean_chromosomes_per_spread"]}',
            f'"mean_chromosomes_per_spread": {target_str}',
        )
        rw_b, _ = run_eval_payload(raw_json.encode("utf-8"))
        assert rw_b == expected, f"Decimal boundary delta={delta} (val={target_str}) expected {expected}, got {rw_b}"

    # Integer tolerance boundaries on total_chromosomes (±4 -> 1, ±5 -> 0) and spread_03 (53 ± 1 -> 1, 53 ± 2 -> 0)
    for dtot, exp_t in [(4, 1), (-4, 1), (5, 0), (-5, 0)]:
        mut = copy.deepcopy(oracle_obj)
        mut["cohort_summary"]["total_chromosomes"] = int(gt["cohort_summary"]["total_chromosomes"]) + dtot
        rw_t, _ = run_eval_payload(json.dumps(mut).encode("utf-8"))
        assert rw_t == exp_t, f"total_chromosomes delta={dtot} expected {exp_t}, got {rw_t}"

    for dsp, exp_s in [(1, 1), (-1, 1), (2, 0), (-2, 0)]:
        mut = copy.deepcopy(oracle_obj)
        mut["spreads"]["spread_03"]["chromosome_count"] = 53 + dsp
        rw_s, _ = run_eval_payload(json.dumps(mut).encode("utf-8"))
        assert rw_s == exp_s, f"spread_03 count delta={dsp} expected {exp_s}, got {rw_s}"

    print("[PASS] 6. Exact Decimal & integer inclusive/exclusive boundaries verified")

    # 7. Malformed, duplicate-key, bool-as-int, and unpaired surrogate checks
    bad_payloads = [
        b"",
        b"{broken",
        b"[]",
        b'{"spreads": {}, "spreads": {}, "cohort_summary": {}}',
        json.dumps(oracle_obj).replace('"total_chromosomes": 703', '"total_chromosomes": true').encode("utf-8"),
        json.dumps(oracle_obj).encode("utf-8").replace(b'"euploid"', b'"bad_\\ud800_str"', 1),
    ]
    for bp in bad_payloads:
        rw_bad, _ = run_eval_payload(bp)
        assert rw_bad == 0
    print("[PASS] 7. Malformed, duplicate-key, bool-as-int, and surrogate JSON -> reward = 0")
    print("ALL ABLATION & BOUNDARY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
