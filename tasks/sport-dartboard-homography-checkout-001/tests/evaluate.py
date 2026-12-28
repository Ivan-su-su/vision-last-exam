#!/usr/bin/env python3
"""Strict deterministic verifier for sport-dartboard-homography-checkout-001."""
from __future__ import annotations

import itertools
import json
import math
import os
from decimal import Decimal, InvalidOperation
from pathlib import Path

VALID_OUTCOMES = {"valid_checkout", "bust", "in_play"}
TIP_TOL_MM = Decimal("4.2")
TIP_TOL_SQ_MM = TIP_TOL_MM * TIP_TOL_MM  # 17.64 exact inclusive squared tolerance
R_DO_MM = Decimal("170")


def _no_dup_pairs(pairs: list[tuple[str, object]]) -> dict:
    out: dict = {}
    seen_stripped: set[str] = set()
    for k, v in pairs:
        ks = k.strip()
        if k in out or ks in seen_stripped:
            raise ValueError(f"Duplicate or colliding JSON key: {k!r}")
        out[k] = v
        seen_stripped.add(ks)
    return out


def _strict_int(val: object) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return val


def _strict_decimal(val: object) -> Decimal | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, int) and abs(val) > 10**12:
        return None
    try:
        f = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(f) or abs(f) > 1e6:
        return None
    try:
        return Decimal(str(val))
    except (InvalidOperation, ValueError):
        return None


def _parse_tip_positions(val: object) -> list[tuple[Decimal, Decimal]] | None:
    if not isinstance(val, list) or len(val) != 3:
        return None
    pts: list[tuple[Decimal, Decimal]] = []
    for item in val:
        if not isinstance(item, list) or len(item) != 2:
            return None
        dx = _strict_decimal(item[0])
        dy = _strict_decimal(item[1])
        if dx is None or dy is None:
            return None
        pts.append((dx, dy))
    # Verify non-decreasing lexicographical sort by (x_mm, y_mm)
    for i in range(2):
        if pts[i] > pts[i + 1]:
            return None
    return pts


def _write_result(log_dir: Path, reward: int, report: dict) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    (log_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate(gt_path: Path, pred_path: Path, log_dir: Path) -> int:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_visits: dict = gt["visits"]
    expected_ids = sorted(gt_visits.keys())

    if not pred_path.is_file():
        _write_result(log_dir, 0, {"passed": False, "error": f"Missing {pred_path}"})
        return 0

    try:
        raw = pred_path.read_text(encoding="utf-8")
        pred = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    except Exception as exc:
        _write_result(log_dir, 0, {"passed": False, "error": f"Invalid JSON: {exc}"})
        return 0

    if not isinstance(pred, dict) or set(pred.keys()) != {"visits"}:
        _write_result(log_dir, 0, {"passed": False, "error": "Top-level JSON must have exact key {'visits'}"})
        return 0

    pred_visits = pred["visits"]
    if not isinstance(pred_visits, dict) or sorted(pred_visits.keys()) != expected_ids:
        _write_result(
            log_dir,
            0,
            {
                "passed": False,
                "error": f"'visits' must contain exact keys {expected_ids}",
            },
        )
        return 0

    details: dict = {}
    all_ok = True
    exact_darts = 0
    tips_within_tol = 0
    exact_visits = 0

    for vid in expected_ids:
        g = gt_visits[vid]
        p = pred_visits[vid]
        req_keys = {"tip_positions_mm", "dart_beds", "visit_total", "checkout_outcome", "ending_remaining"}
        if not isinstance(p, dict) or set(p.keys()) != req_keys:
            all_ok = False
            details[vid] = {"passed": False, "error": f"Must have exact keys {sorted(req_keys)}"}
            continue

        pred_tips = _parse_tip_positions(p["tip_positions_mm"])
        beds = p["dart_beds"]
        vtotal = _strict_int(p["visit_total"])
        outcome = p["checkout_outcome"]
        end_rem = _strict_int(p["ending_remaining"])

        if pred_tips is None:
            all_ok = False
            details[vid] = {
                "passed": False,
                "error": "tip_positions_mm must be a lexicographically sorted list of 3 finite [x_mm, y_mm] pairs",
            }
            continue
        if (
            not isinstance(beds, list)
            or len(beds) != 3
            or not all(isinstance(b, str) for b in beds)
            or beds != sorted(beds)
        ):
            all_ok = False
            details[vid] = {"passed": False, "error": "dart_beds must be a lexicographically sorted list of 3 strings"}
            continue
        if vtotal is None or end_rem is None:
            all_ok = False
            details[vid] = {"passed": False, "error": "visit_total and ending_remaining must be integers (not bool/float)"}
            continue
        if not isinstance(outcome, str) or outcome not in VALID_OUTCOMES:
            all_ok = False
            details[vid] = {"passed": False, "error": f"checkout_outcome must be one of {sorted(VALID_OUTCOMES)}"}
            continue

        # Exact Decimal squared-distance optimal 3! bipartite matching against GT board positions
        gt_tips = [
            (Decimal(str(gx)) * R_DO_MM, Decimal(str(gy)) * R_DO_MM)
            for gx, gy in g["gt_board_positions_norm"]
        ]
        best_perm = min(
            itertools.permutations(range(3)),
            key=lambda perm: (
                max(
                    (pred_tips[i][0] - gt_tips[perm[i]][0]) ** 2 + (pred_tips[i][1] - gt_tips[perm[i]][1]) ** 2
                    for i in range(3)
                ),
                sum(
                    (pred_tips[i][0] - gt_tips[perm[i]][0]) ** 2 + (pred_tips[i][1] - gt_tips[perm[i]][1]) ** 2
                    for i in range(3)
                ),
            ),
        )
        sq_dists = [
            (pred_tips[i][0] - gt_tips[best_perm[i]][0]) ** 2 + (pred_tips[i][1] - gt_tips[best_perm[i]][1]) ** 2
            for i in range(3)
        ]
        tip_errs_mm = [round(math.sqrt(float(sd)), 4) for sd in sq_dists]
        n_tips_ok = sum(1 for sd in sq_dists if sd <= TIP_TOL_SQ_MM)
        tips_within_tol += n_tips_ok
        tips_ok = n_tips_ok == 3

        beds_ok = beds == g["dart_beds"]
        total_ok = vtotal == g["visit_total"]
        outcome_ok = outcome == g["checkout_outcome"]
        rem_ok = end_rem == g["ending_remaining"]
        v_ok = tips_ok and beds_ok and total_ok and outcome_ok and rem_ok

        rem_gt = list(g["dart_beds"])
        for b in beds:
            if b in rem_gt:
                exact_darts += 1
                rem_gt.remove(b)
        if v_ok:
            exact_visits += 1
        else:
            all_ok = False

        details[vid] = {
            "passed": v_ok,
            "tips_ok": tips_ok,
            "tip_errors_mm": tip_errs_mm,
            "beds_ok": beds_ok,
            "total_ok": total_ok,
            "outcome_ok": outcome_ok,
            "ending_remaining_ok": rem_ok,
            "pred_beds": beds,
            "gt_beds": g["dart_beds"],
            "pred_total": vtotal,
            "gt_total": g["visit_total"],
            "pred_outcome": outcome,
            "gt_outcome": g["checkout_outcome"],
            "pred_ending_remaining": end_rem,
            "gt_ending_remaining": g["ending_remaining"],
        }

    reward = 1 if all_ok else 0
    report = {
        "passed": all_ok,
        "reward": reward,
        "exact_visits": exact_visits,
        "total_visits": len(expected_ids),
        "tips_within_4p2mm": tips_within_tol,
        "exact_darts": exact_darts,
        "total_darts": 3 * len(expected_ids),
        "details": details,
    }
    _write_result(log_dir, reward, report)
    return reward


def main() -> None:
    gt_path = Path(os.environ.get("VLE_GT_PATH", Path(__file__).resolve().parent / "gt.json"))
    pred_path = Path(os.environ.get("VLE_PRED_PATH", "/workspace/answer.json"))
    log_dir = Path(os.environ.get("VLE_LOG_DIR", "/logs/verifier"))
    evaluate(gt_path, pred_path, log_dir)


if __name__ == "__main__":
    main()
