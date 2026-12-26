#!/usr/bin/env python3
"""Strict deterministic verifier for art-sculpture-turntable-epipolar-001."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

PROGRESS_TOL = 0.055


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


def _strict_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return f


def _write_result(log_dir: Path, reward: int, report: dict) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    (log_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate(gt_path: Path, pred_path: Path, log_dir: Path) -> int:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_order: list[str] = gt["ordered_views"]
    gt_prog: dict[str, float] = gt["normalized_progress"]
    expected_views = sorted(gt_order)

    if not pred_path.is_file():
        _write_result(log_dir, 0, {"passed": False, "error": f"Missing {pred_path}"})
        return 0

    try:
        raw = pred_path.read_text(encoding="utf-8")
        pred = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    except Exception as exc:
        _write_result(log_dir, 0, {"passed": False, "error": f"Invalid JSON: {exc}"})
        return 0

    req_top = {"ordered_views", "normalized_progress"}
    if not isinstance(pred, dict) or set(pred.keys()) != req_top:
        _write_result(log_dir, 0, {"passed": False, "error": f"Top-level JSON must have exact keys {sorted(req_top)}"})
        return 0

    ov = pred["ordered_views"]
    np_map = pred["normalized_progress"]

    if (
        not isinstance(ov, list)
        or len(ov) != len(gt_order)
        or not all(isinstance(x, str) for x in ov)
        or sorted(ov) != expected_views
    ):
        _write_result(log_dir, 0, {"passed": False, "error": "'ordered_views' must be a valid permutation of all view IDs"})
        return 0

    if not isinstance(np_map, dict) or sorted(np_map.keys()) != expected_views:
        _write_result(log_dir, 0, {"passed": False, "error": f"'normalized_progress' must have exact keys {expected_views}"})
        return 0

    parsed_prog: dict[str, float] = {}
    for vid in expected_views:
        val = _strict_float(np_map[vid])
        if val is None or not (0.0 < val < 1.0):
            _write_result(log_dir, 0, {"passed": False, "error": f"Invalid progress value for {vid}: must be finite float in (0, 1)"})
            return 0
        parsed_prog[vid] = val

    order_ok = ov == gt_order
    exact_pos_hits = sum(1 for a, b in zip(ov, gt_order) if a == b)
    monotonic_ok = all(parsed_prog[ov[i]] < parsed_prog[ov[i + 1]] for i in range(len(ov) - 1))

    details: dict = {}
    all_prog_ok = True
    max_err = 0.0
    for vid in expected_views:
        err = abs(parsed_prog[vid] - float(gt_prog[vid]))
        ok = err <= PROGRESS_TOL
        if not ok:
            all_prog_ok = False
        if err > max_err:
            max_err = err
        details[vid] = {
            "passed": ok,
            "pred_progress": round(parsed_prog[vid], 4),
            "gt_progress": round(float(gt_prog[vid]), 4),
            "abs_error": round(err, 4),
        }

    all_ok = order_ok and monotonic_ok and all_prog_ok
    reward = 1 if all_ok else 0
    report = {
        "passed": all_ok,
        "reward": reward,
        "order_ok": order_ok,
        "monotonic_ok": monotonic_ok,
        "exact_position_hits": exact_pos_hits,
        "total_views": len(gt_order),
        "max_progress_abs_error": round(max_err, 4),
        "progress_tolerance": PROGRESS_TOL,
        "pred_order": ov,
        "gt_order": gt_order,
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
