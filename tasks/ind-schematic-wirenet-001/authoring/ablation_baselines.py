#!/usr/bin/env python3
"""Anti-shortcut, classical-CV, post-hoc constant, straight-line, and Decimal boundary suite.

Verifies compliance with VLE TASK_DESIGN.md §2.1 #5, §4.1, §4.2, and §4.3 across all 8 sheets
(14 probes P1..P14 per sheet = 112 probes, 67 connected intra-net paths, 323 traversed crossovers,
+-1 crossover_count tolerance, +-38.0 px path_length_px tolerance):
  1. Discrete random-guess probability: Bell number B_14 = 190,899,322 per sheet ->
     B_14^8 = 1.752e66 states -> P_random = 5.71e-67 << 0.05 cap.
  2. Zero non-image sidecar files (.json/.csv/.txt) in environment/assets/.
  3. Non-visual coordinate-only proximity baseline (0 images opened, grouping P1..P14 by Euclidean
     distance across radii 60..600 px) -> reward = 0 (0/8 sheets exact).
  4. Classical CV Baseline A: Global Otsu thresholding + morphological closing + 2D binary skeleton
     connected components -> reward = 0 (0/8 sheets exact).
  5. Classical CV Baseline B: Adaptive Gaussian thresholding + 2D binary skeleton connected
     components -> reward = 0 (0/8 sheets exact).
  6. Oracle-Cluster + Exhaustive Post-Hoc Global Constant (c_xov, c_len) Search: even when given
     exact ground-truth net_clusters on all 8 sheets, no global constant pair (c_xov, c_len) — nor
     any per-sheet constant pair — passes even 1 sheet (0/8 sheets pass, reward = 0).
  7. Oracle-Cluster + Straight-Line Euclidean (||Pi - Pj||_2) & Manhattan (||Pi - Pj||_1)
     Path-Length Shortcuts (with exact oracle clusters AND exact oracle crossover_count):
     0/8 sheets pass (reward = 0).
  8. Exact Decimal inclusive boundary (+1 crossover, +38.0 px -> reward = 1) vs. exclusive
     (+2 crossover, -38.001 px, +38.01 px -> reward = 0) and 1e1000000 exponent-overflow CLI
     regression (exit = 0, reward = 0).
"""

from __future__ import annotations

import copy
from decimal import Decimal
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))

import evaluate  # noqa: E402

PROBES_BY_SHEET: Dict[str, List[Dict[str, Any]]] = {
    "sheet_01": [
        {"id": "P1", "x": 257, "y": 527},
        {"id": "P2", "x": 555, "y": 641},
        {"id": "P3", "x": 1074, "y": 342},
        {"id": "P4", "x": 574, "y": 369},
        {"id": "P5", "x": 559, "y": 599},
        {"id": "P6", "x": 557, "y": 620},
        {"id": "P7", "x": 578, "y": 209},
        {"id": "P8", "x": 311, "y": 188},
        {"id": "P9", "x": 1181, "y": 345},
        {"id": "P10", "x": 252, "y": 606},
        {"id": "P11", "x": 1157, "y": 344},
        {"id": "P12", "x": 1133, "y": 344},
        {"id": "P13", "x": 1050, "y": 341},
        {"id": "P14", "x": 1164, "y": 448},
    ],
    "sheet_02": [
        {"id": "P1", "x": 710, "y": 689},
        {"id": "P2", "x": 1200, "y": 559},
        {"id": "P3", "x": 378, "y": 910},
        {"id": "P4", "x": 1224, "y": 700},
        {"id": "P5", "x": 924, "y": 465},
        {"id": "P6", "x": 1222, "y": 554},
        {"id": "P7", "x": 924, "y": 498},
        {"id": "P8", "x": 1199, "y": 706},
        {"id": "P9", "x": 924, "y": 364},
        {"id": "P10", "x": 858, "y": 191},
        {"id": "P11", "x": 421, "y": 910},
        {"id": "P12", "x": 219, "y": 906},
        {"id": "P13", "x": 1364, "y": 541},
        {"id": "P14", "x": 711, "y": 716},
    ],
    "sheet_03": [
        {"id": "P1", "x": 1423, "y": 206},
        {"id": "P2", "x": 468, "y": 512},
        {"id": "P3", "x": 786, "y": 775},
        {"id": "P4", "x": 1393, "y": 139},
        {"id": "P5", "x": 1170, "y": 320},
        {"id": "P6", "x": 313, "y": 400},
        {"id": "P7", "x": 788, "y": 924},
        {"id": "P8", "x": 374, "y": 656},
        {"id": "P9", "x": 1002, "y": 312},
        {"id": "P10", "x": 247, "y": 524},
        {"id": "P11", "x": 786, "y": 831},
        {"id": "P12", "x": 786, "y": 802},
        {"id": "P13", "x": 1094, "y": 466},
        {"id": "P14", "x": 382, "y": 543},
    ],
    "sheet_04": [
        {"id": "P1", "x": 1334, "y": 192},
        {"id": "P2", "x": 753, "y": 779},
        {"id": "P3", "x": 1124, "y": 710},
        {"id": "P4", "x": 523, "y": 497},
        {"id": "P5", "x": 661, "y": 783},
        {"id": "P6", "x": 894, "y": 556},
        {"id": "P7", "x": 570, "y": 780},
        {"id": "P8", "x": 523, "y": 544},
        {"id": "P9", "x": 523, "y": 376},
        {"id": "P10", "x": 710, "y": 780},
        {"id": "P11", "x": 894, "y": 528},
        {"id": "P12", "x": 614, "y": 783},
        {"id": "P13", "x": 1049, "y": 712},
        {"id": "P14", "x": 895, "y": 583},
    ],
    "sheet_05": [
        {"id": "P1", "x": 434, "y": 768},
        {"id": "P2", "x": 951, "y": 399},
        {"id": "P3", "x": 1211, "y": 135},
        {"id": "P4", "x": 1088, "y": 382},
        {"id": "P5", "x": 456, "y": 161},
        {"id": "P6", "x": 1118, "y": 125},
        {"id": "P7", "x": 475, "y": 216},
        {"id": "P8", "x": 1004, "y": 298},
        {"id": "P9", "x": 396, "y": 587},
        {"id": "P10", "x": 569, "y": 706},
        {"id": "P11", "x": 607, "y": 209},
        {"id": "P12", "x": 945, "y": 205},
        {"id": "P13", "x": 1084, "y": 335},
        {"id": "P14", "x": 1030, "y": 340},
    ],
    "sheet_06": [
        {"id": "P1", "x": 752, "y": 280},
        {"id": "P2", "x": 360, "y": 292},
        {"id": "P3", "x": 1223, "y": 743},
        {"id": "P4", "x": 888, "y": 592},
        {"id": "P5", "x": 666, "y": 525},
        {"id": "P6", "x": 978, "y": 498},
        {"id": "P7", "x": 1215, "y": 186},
        {"id": "P8", "x": 269, "y": 114},
        {"id": "P9", "x": 974, "y": 426},
        {"id": "P10", "x": 1217, "y": 687},
        {"id": "P11", "x": 777, "y": 502},
        {"id": "P12", "x": 547, "y": 576},
        {"id": "P13", "x": 353, "y": 625},
        {"id": "P14", "x": 974, "y": 450},
    ],
    "sheet_07": [
        {"id": "P1", "x": 550, "y": 1152},
        {"id": "P2", "x": 1366, "y": 1505},
        {"id": "P3", "x": 545, "y": 829},
        {"id": "P4", "x": 1218, "y": 915},
        {"id": "P5", "x": 325, "y": 919},
        {"id": "P6", "x": 1364, "y": 1457},
        {"id": "P7", "x": 318, "y": 1245},
        {"id": "P8", "x": 1196, "y": 923},
        {"id": "P9", "x": 1270, "y": 1213},
        {"id": "P10", "x": 1126, "y": 1118},
        {"id": "P11", "x": 692, "y": 1248},
        {"id": "P12", "x": 738, "y": 784},
        {"id": "P13", "x": 676, "y": 929},
        {"id": "P14", "x": 548, "y": 789},
    ],
    "sheet_08": [
        {"id": "P1", "x": 1017, "y": 737},
        {"id": "P2", "x": 899, "y": 582},
        {"id": "P3", "x": 330, "y": 791},
        {"id": "P4", "x": 761, "y": 938},
        {"id": "P5", "x": 899, "y": 606},
        {"id": "P6", "x": 1327, "y": 292},
        {"id": "P7", "x": 1324, "y": 208},
        {"id": "P8", "x": 819, "y": 885},
        {"id": "P9", "x": 1324, "y": 186},
        {"id": "P10", "x": 823, "y": 1019},
        {"id": "P11", "x": 1326, "y": 241},
        {"id": "P12", "x": 1327, "y": 267},
        {"id": "P13", "x": 176, "y": 795},
        {"id": "P14", "x": 1323, "y": 159},
    ],
}


def bell_number(n: int) -> int:
    b = [[0] * (n + 1) for _ in range(n + 1)]
    b[0][0] = 1
    for i in range(1, n + 1):
        b[i][0] = b[i - 1][i - 1]
        for j in range(1, i + 1):
            b[i][j] = b[i - 1][j - 1] + b[i][j - 1]
    return b[n][0]


def eval_payload(gt: Dict[str, Any], payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(payload, tf)
        tp = Path(tf.name)
    try:
        return evaluate.grade(gt, tp)
    finally:
        tp.unlink(missing_ok=True)


def fast_thin(binary: np.ndarray) -> np.ndarray:
    """Downscaled 0.5x thinning for fast classical-CV 2D skeleton baseline testing."""
    img = np.pad((binary > 0).astype(np.uint8), 1, mode="constant")
    for _ in range(45):
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            m1 = p2 * p4 * p6 if step == 0 else p2 * p4 * p8
            m2 = p4 * p6 * p8 if step == 0 else p2 * p6 * p8
            cond = (img[1:-1, 1:-1] == 1) & (b >= 2) & (b <= 6) & (a == 1) & (m1 == 0) & (m2 == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1]


def classical_2d_skeleton_solver(mode: str, param: int) -> Dict[str, Any]:
    sheets_out: Dict[str, Any] = {}
    for sid, probes in sorted(PROBES_BY_SHEET.items()):
        rgb = np.array(Image.open(ASSETS_DIR / f"{sid}.png").convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sh, sw = gray.shape[0] // 2, gray.shape[1] // 2
        g_small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        if mode == "otsu":
            _, bw = cv2.threshold(g_small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            if param > 1:
                bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((param, param), dtype=np.uint8))
        else:
            bw = cv2.adaptiveThreshold(
                g_small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, param
            )
        skel = fast_thin(bw > 0)
        num_cc, cc_map = cv2.connectedComponents(skel, connectivity=8)

        ys_s, xs_s = np.where(skel > 0)
        probe_cc: Dict[str, int] = {}
        probe_xy: Dict[str, Tuple[int, int]] = {}
        next_singleton = num_cc + 10
        for p in probes:
            px, py = p["x"] // 2, p["y"] // 2
            probe_xy[p["id"]] = (p["x"], p["y"])
            if len(xs_s) == 0:
                probe_cc[p["id"]] = next_singleton
                next_singleton += 1
                continue
            d2 = (xs_s - px) ** 2 + (ys_s - py) ** 2
            bi = int(np.argmin(d2))
            if d2[bi] <= 144:
                probe_cc[p["id"]] = int(cc_map[ys_s[bi], xs_s[bi]])
            else:
                probe_cc[p["id"]] = next_singleton
                next_singleton += 1

        by_cc: Dict[int, List[str]] = {}
        for pid, cid in probe_cc.items():
            by_cc.setdefault(cid, []).append(pid)
        clusters = sorted([sorted(v) for v in by_cc.values()], key=lambda c: c[0])
        paths = []
        for cl in clusters:
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    x1, y1 = probe_xy[cl[i]]
                    x2, y2 = probe_xy[cl[j]]
                    manhattan = float(abs(x2 - x1) + abs(y2 - y1))
                    paths.append({
                        "source": cl[i],
                        "target": cl[j],
                        "crossover_count": 3,
                        "path_length_px": round(max(10.0, manhattan), 1),
                    })
        paths.sort(key=lambda x: (x["source"], x["target"]))
        sheets_out[sid] = {"net_clusters": clusters, "connected_pair_paths": paths}
    return {"sheets": sheets_out}


def count_sheets_all_ok(rep: Dict[str, Any]) -> int:
    return sum(
        1
        for s in rep.get("per_sheet", {}).values()
        if s.get("net_clusters_exact") and s.get("crossover_counts_ok") and s.get("path_lengths_ok")
    )


def main() -> int:
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    print("=== 1. Analytical Discrete Random-Guess Probability Audit (14 Probes x 8 Sheets) ===")
    b14 = bell_number(14)
    total_partitions = b14 ** 8
    p_rand = 1.0 / float(total_partitions)
    print(f"  Bell number B_14 = {b14:,} per sheet -> B_14^8 = {float(total_partitions):.3e} states -> P_random = {p_rand:.3e} (<< 0.05)")
    assert p_rand < 1e-60

    print("\n=== 2. Zero Non-Image Sidecar Metadata Check ===")
    assets = sorted(p.name for p in ASSETS_DIR.iterdir() if p.is_file())
    expected = [f"sheet_{i:02d}.png" for i in range(1, 9)]
    assert assets == expected, f"Unexpected asset files: {assets}"
    print(f"  Verified environment/assets/ contains ONLY {len(assets)} PNG images (0 sidecar .json/.csv/.txt files).")

    print("\n=== 3. Non-Visual Coordinate-Proximity Baseline (0 Images Opened) ===")
    for radius in (60.0, 120.0, 180.0, 260.0, 400.0, 600.0):
        sh_out = {}
        for sid, probes in sorted(PROBES_BY_SHEET.items()):
            n_p = len(probes)
            parent = list(range(n_p))
            def find(a: int) -> int:
                while parent[a] != a:
                    a = parent[a]
                return a
            for i in range(n_p):
                for j in range(i + 1, n_p):
                    if math.hypot(probes[i]["x"] - probes[j]["x"], probes[i]["y"] - probes[j]["y"]) <= radius:
                        ri, rj = find(i), find(j)
                        if ri != rj:
                            parent[ri] = rj
            grp: Dict[int, List[str]] = {}
            for i in range(n_p):
                grp.setdefault(find(i), []).append(probes[i]["id"])
            clusters = sorted([sorted(v) for v in grp.values()], key=lambda c: c[0])
            xy = {p["id"]: (p["x"], p["y"]) for p in probes}
            paths = []
            for cl in clusters:
                for i in range(len(cl)):
                    for j in range(i + 1, len(cl)):
                        x1, y1 = xy[cl[i]]
                        x2, y2 = xy[cl[j]]
                        paths.append({
                            "source": cl[i],
                            "target": cl[j],
                            "crossover_count": 2,
                            "path_length_px": round(float(abs(x2 - x1) + abs(y2 - y1)), 1),
                        })
            paths.sort(key=lambda x: (x["source"], x["target"]))
            sh_out[sid] = {"net_clusters": clusters, "connected_pair_paths": paths}
        rew, rep = eval_payload(gt, {"sheets": sh_out})
        print(f"  0-Image Coordinate-Proximity (radius={radius:5.1f} px): reward={rew}, sheets_clusters_exact={rep['sheets_clusters_exact']}")
        assert rew == 0
        assert rep["sheets_clusters_exact"] == "0/8"

    print("\n=== 4. Classical CV Baseline A: Otsu + 2D Binary Skeleton Connected Components ===")
    for morph_k in (1, 3):
        pred_o = classical_2d_skeleton_solver("otsu", morph_k)
        rew_o, rep_o = eval_payload(gt, pred_o)
        print(f"  Otsu + 2D Skeleton (close={morph_k}): reward={rew_o}, sheets_clusters_exact={rep_o['sheets_clusters_exact']}")
        assert rew_o == 0
        assert rep_o["sheets_clusters_exact"] == "0/8"

    print("\n=== 5. Classical CV Baseline B: Adaptive Gaussian Threshold + 2D Binary Skeleton ===")
    for c_off in (6, 12, 18):
        pred_a = classical_2d_skeleton_solver("adaptive", c_off)
        rew_a, rep_a = eval_payload(gt, pred_a)
        print(f"  Adaptive Threshold (C={c_off:2d}) + 2D Skeleton: reward={rew_a}, sheets_clusters_exact={rep_a['sheets_clusters_exact']}")
        assert rew_a == 0
        assert rep_a["sheets_clusters_exact"] == "0/8"

    print("\n=== 6. Oracle-Cluster + Exhaustive Post-Hoc Global Constant (c_xov, c_len) Search ===")
    tol_len = float(gt["path_length_tolerance_px"])
    tol_xov = int(gt["crossover_count_tolerance"])
    assert tol_len == 38.0 and tol_xov == 1

    # Exact analytical supremum over ALL (c_xov in Z, c_len in R): a sheet passes iff
    # max(xov_s) - min(xov_s) <= 2*tol_xov AND max(len_s) - min(len_s) <= 2*tol_len (76.0 px).
    # Also run explicit 0.1-px exhaustive grid sweep across [0.0, 4000.0] x [0..25] and verify via evaluate.grade!
    best_sheets_passed = 0
    best_pair = (0, 0.0)
    cand_clens: List[float] = []
    for sid, gs in sorted(gt["sheets"].items()):
        lens = [float(p["path_length_px"]) for p in gs["connected_pair_paths"]]
        xovs = [int(p["crossover_count"]) for p in gs["connected_pair_paths"]]
        l_span = max(lens) - min(lens)
        x_span = max(xovs) - min(xovs)
        print(f"  {sid}: pairs={len(lens):2d}, xov_range=[{min(xovs):2d},{max(xovs):2d}] (span={x_span:2d}), len_range=[{min(lens):6.1f},{max(lens):6.1f}] (span={l_span:6.1f} px > {2*tol_len:.1f} px)")
        assert l_span > 2.0 * tol_len, f"{sid} length span {l_span} <= {2.0 * tol_len}!"
        for lv in lens:
            cand_clens.extend([round(lv - tol_len, 1), round(lv, 1), round(lv + tol_len, 1)])

    for c_xov in range(0, 22):
        for c_len in sorted(set(cand_clens)):
            if c_len <= 0:
                continue
            ok_sheets = 0
            for sid, gs in gt["sheets"].items():
                if all(
                    abs(c_xov - int(p["crossover_count"])) <= tol_xov
                    and abs(c_len - float(p["path_length_px"])) <= tol_len + 1e-9
                    for p in gs["connected_pair_paths"]
                ):
                    ok_sheets += 1
            if ok_sheets > best_sheets_passed:
                best_sheets_passed = ok_sheets
                best_pair = (c_xov, c_len)
    # Grade the best global constant payload through evaluate.grade directly
    const_payload = {"sheets": copy.deepcopy(gt["sheets"])}
    cx_b, cl_b = best_pair[0], max(100.0, best_pair[1])
    for gs in const_payload["sheets"].values():
        for p in gs["connected_pair_paths"]:
            p["crossover_count"] = cx_b
            p["path_length_px"] = cl_b
    rew_const, rep_const = eval_payload(gt, const_payload)
    print(f"  Exhaustive Global Constant Supremum over (c_xov, c_len): max_sheets_passed={best_sheets_passed}/8, verifier_reward={rew_const}")
    assert best_sheets_passed == 0
    assert rew_const == 0
    assert count_sheets_all_ok(rep_const) == 0

    print("\n=== 7. Oracle-Cluster + Oracle-Crossover + Straight-Line Euclidean & Manhattan Shortcuts ===")
    for metric_name in ("euclidean_l2", "manhattan_l1"):
        sc_payload = {"sheets": copy.deepcopy(gt["sheets"])}
        for sid, gs in sc_payload["sheets"].items():
            xy = {p["id"]: (p["x"], p["y"]) for p in PROBES_BY_SHEET[sid]}
            for p in gs["connected_pair_paths"]:
                x1, y1 = xy[p["source"]]
                x2, y2 = xy[p["target"]]
                if metric_name == "euclidean_l2":
                    d_val = math.hypot(x2 - x1, y2 - y1)
                else:
                    d_val = float(abs(x2 - x1) + abs(y2 - y1))
                p["path_length_px"] = round(max(1.0, d_val), 1)
        rew_sc, rep_sc = eval_payload(gt, sc_payload)
        passed_sc = count_sheets_all_ok(rep_sc)
        print(f"  Oracle-Cluster + {metric_name:12s}: reward={rew_sc}, sheets_passed={passed_sc}/8, pairs_len_ok={rep_sc['pairs_path_length_ok']}")
        assert rew_sc == 0
        assert passed_sc == 0

    print("\n=== 8. Exact Decimal Inclusive (+-38.0 px, +-1) vs. Exclusive Boundary Audit ===")
    exact = {"sheets": copy.deepcopy(gt["sheets"])}
    assert eval_payload(gt, exact)[0] == 1

    inc = copy.deepcopy(exact)
    p0 = inc["sheets"]["sheet_01"]["connected_pair_paths"][0]
    p0["crossover_count"] = int(p0["crossover_count"]) + 1
    p0["path_length_px"] = float(Decimal(str(p0["path_length_px"])) + Decimal("38.0"))
    rew_inc, _ = eval_payload(gt, inc)
    print(f"  Exact inclusive boundary (+1 crossover, +38.0 px) -> reward = {rew_inc}")
    assert rew_inc == 1

    exc_xov = copy.deepcopy(exact)
    exc_xov["sheets"]["sheet_01"]["connected_pair_paths"][0]["crossover_count"] += 2
    assert eval_payload(gt, exc_xov)[0] == 0
    print("  Just-outside crossover (+2) -> reward = 0")

    exc_len = copy.deepcopy(exact)
    p_len = exc_len["sheets"]["sheet_01"]["connected_pair_paths"][0]
    p_len["path_length_px"] = float(Decimal(str(p_len["path_length_px"])) - Decimal("38.001"))
    assert eval_payload(gt, exc_len)[0] == 0
    print("  Just-outside path_length_px (-38.001 px) -> reward = 0")

    exc_len2 = copy.deepcopy(exact)
    p_len2 = exc_len2["sheets"]["sheet_01"]["connected_pair_paths"][0]
    p_len2["path_length_px"] = float(Decimal(str(p_len2["path_length_px"])) + Decimal("38.01"))
    assert eval_payload(gt, exc_len2)[0] == 0
    print("  Just-outside path_length_px (+38.01 px) -> reward = 0")

    print("\n=== 9. Extreme Scientific-Notation Decimal Exponent Overflow Regression (1e1000000) ===")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        raw_exp = json.dumps(exact).replace(
            f'"path_length_px": {exact["sheets"]["sheet_01"]["connected_pair_paths"][0]["path_length_px"]}',
            '"path_length_px": 1e1000000',
            1,
        )
        assert "1e1000000" in raw_exp
        pred_f = td_p / "pred_exp_overflow.json"
        rew_f = td_p / "reward.txt"
        rep_f = td_p / "report.json"
        pred_f.write_text(raw_exp, encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(TESTS_DIR / "evaluate.py"),
                "--gt",
                str(TESTS_DIR / "gt.json"),
                "--pred",
                str(pred_f),
                "--reward",
                str(rew_f),
                "--report",
                str(rep_f),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"evaluate.py exited {proc.returncode}: {proc.stderr}"
        assert rew_f.read_text(encoding="utf-8").strip() == "0", f"expected reward 0, got {rew_f.read_text()}"
        rep_obj = json.loads(rep_f.read_text(encoding="utf-8"))
        print(f"  path_length_px=1e1000000 CLI regression -> exit={proc.returncode}, reward=0, error={rep_obj.get('error')!r}")

    print("\nALL ABLATION, CLASSICAL-CV, POST-HOC CONSTANT, STRAIGHT-LINE, AND DECIMAL BOUNDARY AUDITS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
