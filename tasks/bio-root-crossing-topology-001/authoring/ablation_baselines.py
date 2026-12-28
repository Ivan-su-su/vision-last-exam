#!/usr/bin/env python3
"""Ablation baselines & exact Decimal inclusive/exclusive boundary verification for bio-root-crossing-topology-001.

Verifies:
  1. Analytic discrete+continuous random-guess baseline < 0.01% (1.9e-61).
  2. Blind text-only nearest-Euclidean collar heuristic (0 images inspected) -> reward = 0.
  3. Naive classical-CV 2D binary skeletonization + 8-connected Dijkstra baseline -> reward = 0
     (merges root-over-root X-crossings into false 4-way graph junctions and overestimates curved lengths).
  4. Exact Decimal inclusive boundary (gt +/- Decimal('20.0')) -> reward = 1, including .99 / .01 values.
  5. Exact Decimal exclusive boundary (gt + Decimal('20.0001')) -> reward = 0.
  6. Malformed / adversarial JSON inputs -> exit 0, reward = 0.
"""
from __future__ import annotations

import copy
from decimal import Decimal
import heapq
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter


TASK_DIR = Path(__file__).resolve().parents[1]


def run_evaluate(pred_bytes: bytes | None) -> tuple[int, int, dict]:
    with tempfile.TemporaryDirectory(prefix="vle_abl_") as td:
        td_p = Path(td)
        pred_p = td_p / "answer.json"
        rew_p = td_p / "reward.txt"
        rep_p = td_p / "report.json"
        if pred_bytes is not None:
            pred_p.write_bytes(pred_bytes)
        proc = subprocess.run(
            [
                sys.executable,
                str(TASK_DIR / "tests" / "evaluate.py"),
                "--gt",
                str(TASK_DIR / "tests" / "gt.json"),
                "--pred",
                str(pred_p),
                "--reward",
                str(rew_p),
                "--report",
                str(rep_p),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        rew = int(rew_p.read_text(encoding="utf-8").strip())
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        assert not (td_p / "reward" ".json").exists()
        return proc.returncode, rew, rep


def zhang_suen(binary: np.ndarray) -> np.ndarray:
    img = (binary > 0).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4, p5 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:], img[2:, 2:]
            p6, p7, p8, p9 = img[2:, 1:-1], img[2:, :-2], img[1:-1, :-2], img[:-2, :-2]
            b_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a_tr = (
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
            cond = (img[1:-1, 1:-1] == 1) & (b_sum >= 2) & (b_sum <= 6) & (a_tr == 1) & (m1 == 0) & (m2 == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img


def build_naive_2d_skeleton_prediction(assets_dir: Path, q_data: dict) -> dict:
    out_plates: dict[str, dict] = {}
    for pid, pspec in q_data["plates"].items():
        gray = cv2.imread(str(assets_dir / f"{pid}.png"), cv2.IMREAD_GRAYSCALE)
        bg = gaussian_filter(gray.astype(np.float32), sigma=25.0)
        mask = ((bg - gray.astype(np.float32)) > 14.0).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        skel = zhang_suen(mask)
        ys, xs = np.where(skel > 0)
        idx_map = {(int(x), int(y)): i for i, (x, y) in enumerate(zip(xs, ys))}
        adj: list[list[tuple[int, float]]] = [[] for _ in range(len(xs))]
        for i, (x, y) in enumerate(zip(xs, ys)):
            ix, iy = int(x), int(y)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    j = idx_map.get((ix + dx, iy + dy))
                    if j is not None:
                        adj[i].append((j, 1.41421356 if (dx != 0 and dy != 0) else 1.0))

        def snap(xy):
            d2 = (xs - xy[0]) ** 2 + (ys - xy[1]) ** 2
            k = int(np.argmin(d2))
            return k, math.sqrt(float(d2[k]))

        dist_by_c = {}
        for cid, cxy in pspec["collars"].items():
            cn, cg = snap(cxy)
            dist = np.full(len(xs), np.inf)
            dist[cn] = cg
            pq = [(cg, cn)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist[u]:
                    continue
                for v, w in adj[u]:
                    if d + w < dist[v]:
                        dist[v] = d + w
                        heapq.heappush(pq, (d + w, v))
            dist_by_c[cid] = dist

        p_out = {}
        for qid, qxy in pspec["query_tips"].items():
            qn, qg = snap(qxy)
            best_c = min(pspec["collars"].keys(), key=lambda c: dist_by_c[c][qn])
            d_val = float(dist_by_c[best_c][qn] + qg)
            if not np.isfinite(d_val):
                d_val = math.hypot(qxy[0] - pspec["collars"][best_c][0], qxy[1] - pspec["collars"][best_c][1])
            ord_guess = 0 if (qxy[1] - pspec["collars"][best_c][1]) >= 260.0 else 1
            ins_guess = 0.0 if ord_guess == 0 else round(0.45 * d_val, 2)
            p_out[qid] = {
                "collar_id": best_c,
                "branching_order": ord_guess,
                "insertion_depth_px": ins_guess,
                "collar_to_tip_px": round(d_val, 2),
            }
        out_plates[pid] = p_out
    return {"plates": out_plates}


def main() -> int:
    assets_dir = TASK_DIR / "environment" / "assets"
    q_data = json.loads((assets_dir / "queries.json").read_text(encoding="utf-8"))
    gt_raw = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"), parse_float=Decimal)
    gt_plates = gt_raw["plates"]

    # 1. Analytic random-guess pass probability (discrete alone, before continuous lengths!)
    p_rand = 1.0
    for pid, pspec in q_data["plates"].items():
        k_collars = len(pspec["collars"])
        n_q = len(pspec["query_tips"])
        # Each query independently has K collars x 2 orders = 2*K discrete choices
        p_rand *= (1.0 / (2.0 * k_collars)) ** n_q
    print(f"[1] Analytic discrete random-guess upper bound: {p_rand:.3e} (< 0.01%)")
    assert p_rand < 1e-4

    # 2. Blind text-only baseline (nearest collar in x, straight-line Euclidean distance, depth threshold for order)
    blind_plates: dict[str, dict] = {}
    for pid, pspec in q_data["plates"].items():
        blind_plates[pid] = {}
        for qid, (qx, qy) in pspec["query_tips"].items():
            best_c = min(pspec["collars"].keys(), key=lambda c: abs(pspec["collars"][c][0] - qx))
            cx, cy = pspec["collars"][best_c]
            euc = math.hypot(qx - cx, qy - cy)
            ord_g = 0 if (qy - cy) >= 260.0 else 1
            blind_plates[pid][qid] = {
                "collar_id": best_c,
                "branching_order": ord_g,
                "insertion_depth_px": 0.0 if ord_g == 0 else round(max(0.0, qy - cy - 40.0), 2),
                "collar_to_tip_px": round(euc * 1.04, 2),
            }
    rc, rew, rep = run_evaluate(json.dumps({"plates": blind_plates}).encode("utf-8"))
    print(f"[2] Blind text-only heuristic baseline: rc={rc}, reward={rew}, matched={rep['matched_queries']}/{rep['total_queries']}")
    assert rc == 0 and rew == 0

    # 3. Naive classical-CV 2D binary skeletonization + Dijkstra baseline
    naive_pred = build_naive_2d_skeleton_prediction(assets_dir, q_data)
    rc, rew, rep = run_evaluate(json.dumps(naive_pred).encode("utf-8"))
    print(
        f"[3] Naive 2D binary skeleton Dijkstra baseline: rc={rc}, reward={rew}, "
        f"matched={rep['matched_queries']}/{rep['total_queries']} (collar_matches={rep['collar_matches']}/{rep['total_queries']})"
    )
    assert rc == 0 and rew == 0

    # 4. Exact Decimal inclusive & exclusive boundary checks (including binary-inexact .99 / .01 values)
    tol = Decimal("20.0")
    exact_plus = {"plates": {}}
    exact_minus = {"plates": {}}
    for pid, qs in gt_plates.items():
        exact_plus["plates"][pid] = {}
        exact_minus["plates"][pid] = {}
        for qid, g in qs.items():
            g_ins = Decimal(str(g["insertion_depth_px"]))
            g_len = Decimal(str(g["collar_to_tip_px"]))
            exact_plus["plates"][pid][qid] = {
                "collar_id": g["collar_id"],
                "branching_order": int(g["branching_order"]),
                "insertion_depth_px": float(g_ins + tol),
                "collar_to_tip_px": float(g_len + tol),
            }
            exact_minus["plates"][pid][qid] = {
                "collar_id": g["collar_id"],
                "branching_order": int(g["branching_order"]),
                "insertion_depth_px": float(max(Decimal("0"), g_ins - tol)),
                "collar_to_tip_px": float(max(Decimal("0"), g_len - tol)),
            }

    # Format Decimal numbers directly as exact decimal JSON literals to prevent any Python float serialization rounding!
    def dump_exact_decimal_json(plates_dec: dict) -> bytes:
        lines = ['{"plates": {']
        p_items = []
        for pid, qs in plates_dec.items():
            q_items = []
            for qid, rec in qs.items():
                q_items.append(
                    f'"{qid}": {{"collar_id": "{rec["collar_id"]}", "branching_order": {rec["branching_order"]}, '
                    f'"insertion_depth_px": {rec["insertion_depth_px"]}, "collar_to_tip_px": {rec["collar_to_tip_px"]}}}'
                )
            p_items.append(f'"{pid}": {{' + ", ".join(q_items) + "}")
        lines.append(", ".join(p_items) + "}}")
        return "".join(lines).encode("utf-8")

    dec_plus_tree = {
        pid: {
            qid: {
                "collar_id": g["collar_id"],
                "branching_order": int(g["branching_order"]),
                "insertion_depth_px": str(Decimal(str(g["insertion_depth_px"])) + tol),
                "collar_to_tip_px": str(Decimal(str(g["collar_to_tip_px"])) + tol),
            }
            for qid, g in qs.items()
        }
        for pid, qs in gt_plates.items()
    }
    dec_minus_tree = {
        pid: {
            qid: {
                "collar_id": g["collar_id"],
                "branching_order": int(g["branching_order"]),
                "insertion_depth_px": str(max(Decimal("0"), Decimal(str(g["insertion_depth_px"])) - tol)),
                "collar_to_tip_px": str(max(Decimal("0"), Decimal(str(g["collar_to_tip_px"])) - tol)),
            }
            for qid, g in qs.items()
        }
        for pid, qs in gt_plates.items()
    }
    rc_p, rew_p, _ = run_evaluate(dump_exact_decimal_json(dec_plus_tree))
    rc_m, rew_m, _ = run_evaluate(dump_exact_decimal_json(dec_minus_tree))
    print(f"[4] Exact Decimal inclusive boundaries (+20.0 -> reward={rew_p}, -20.0 -> reward={rew_m})")
    assert rc_p == 0 and rew_p == 1
    assert rc_m == 0 and rew_m == 1

    # Exclusive boundary: gt + 20.0001 on one .99/.01 or decimal item -> reward = 0
    dec_over = copy.deepcopy(dec_plus_tree)
    dec_over["plate_01"]["Q1"]["collar_to_tip_px"] = str(
        Decimal(str(gt_plates["plate_01"]["Q1"]["collar_to_tip_px"])) + tol + Decimal("0.0001")
    )
    rc_o, rew_o, _ = run_evaluate(dump_exact_decimal_json(dec_over))
    print(f"[5] Exact Decimal exclusive boundary (+20.0001 -> reward={rew_o})")
    assert rc_o == 0 and rew_o == 0

    # 6. Malformed & edge-case checks
    for label, payload in [
        ("missing_file", None),
        ("duplicate_key", b'{"plates": {}, "plates": {}}'),
        ("whitespace_key", b'{" plates ": {}}'),
        ("nan_constant", b'{"plates": {"plate_01": {"Q1": {"collar_id": "C1", "branching_order": 0, "insertion_depth_px": NaN, "collar_to_tip_px": 100.0}}}}'),
        ("surrogate_str", b'{"plates": {"plate_01": {"Q1": {"collar_id": "bad_\\ud800", "branching_order": 0, "insertion_depth_px": 0.0, "collar_to_tip_px": 100.0}}}}'),
    ]:
        rc_b, rew_b, _ = run_evaluate(payload)
        assert rc_b == 0 and rew_b == 0, f"Failed malformed check {label}"
    print("[6] All malformed/duplicate/whitespace/NaN/surrogate checks exited 0 with reward=0.")

    # 7. Replay committed airgapped frontier blind evaluation prediction if present
    fse_path = TASK_DIR / "authoring" / "frontier_self_eval.json"
    if fse_path.is_file():
        fse = json.loads(fse_path.read_text(encoding="utf-8"))
        blind_pred = fse["observed_run_behavior"]["blind_prediction"]
        rc_f, rew_f, rep_f = run_evaluate(json.dumps(blind_pred).encode("utf-8"))
        print(
            f"[7] Frontier blind-eval replay: rc={rc_f}, valid_format={rep_f['valid_format']}, "
            f"reward={rew_f}, matched={rep_f['matched_queries']}/{rep_f['total_queries']}, "
            f"max_arc_len_err_px={rep_f['max_arc_len_err_px']}"
        )
        assert rc_f == 0 and rep_f["valid_format"] is True and rew_f == 0

    print("ALL ABLATION & BOUNDARY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
