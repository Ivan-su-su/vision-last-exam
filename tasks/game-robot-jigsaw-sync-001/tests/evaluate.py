#!/usr/bin/env python3
"""Strict deterministic verifier for game-robot-jigsaw-sync-001."""
from __future__ import annotations

import json
import os
from pathlib import Path

TOL_FRAMES = 4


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


def _write_result(log_dir: Path, reward: int, report: dict) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    (log_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate(gt_path: Path, pred_path: Path, log_dir: Path) -> int:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_matches: dict = gt["matches"]
    expected_wids = sorted(gt_matches.keys())
    expected_hids = sorted(g["matched_head_id"] for g in gt_matches.values())

    if not pred_path.is_file():
        _write_result(log_dir, 0, {"passed": False, "error": f"Missing {pred_path}"})
        return 0

    try:
        raw = pred_path.read_text(encoding="utf-8")
        pred = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    except Exception as exc:
        _write_result(log_dir, 0, {"passed": False, "error": f"Invalid JSON: {exc}"})
        return 0

    if not isinstance(pred, dict) or set(pred.keys()) != {"matches"}:
        _write_result(log_dir, 0, {"passed": False, "error": "Top-level JSON must have exact key {'matches'}"})
        return 0

    pm = pred["matches"]
    if not isinstance(pm, dict) or sorted(pm.keys()) != expected_wids:
        _write_result(log_dir, 0, {"passed": False, "error": f"'matches' must have exact keys {expected_wids}"})
        return 0

    details: dict = {}
    all_ok = True
    seen_heads: list[str] = []
    exact_id_count = 0
    max_frame_err = 0

    for wid in expected_wids:
        g = gt_matches[wid]
        p = pm[wid]
        if not isinstance(p, dict) or set(p.keys()) != {"matched_head_id", "start_frame"}:
            all_ok = False
            details[wid] = {"passed": False, "error": "Entry must have exact keys {'matched_head_id', 'start_frame'}"}
            continue
        phid = p["matched_head_id"]
        psf = _strict_int(p["start_frame"])
        if not isinstance(phid, str) or psf is None or not (0 <= psf <= 90):
            all_ok = False
            details[wid] = {"passed": False, "error": "Invalid matched_head_id or start_frame (must be int in [0, 90])"}
            continue
        seen_heads.append(phid)
        id_ok = phid == g["matched_head_id"]
        ferr = abs(psf - g["start_frame"])
        lag_ok = ferr <= TOL_FRAMES
        if id_ok:
            exact_id_count += 1
        if ferr > max_frame_err:
            max_frame_err = ferr
        ok = id_ok and lag_ok
        if not ok:
            all_ok = False
        details[wid] = {
            "passed": ok,
            "id_ok": id_ok,
            "lag_ok": lag_ok,
            "pred_head_id": phid,
            "gt_head_id": g["matched_head_id"],
            "pred_start_frame": psf,
            "gt_start_frame": g["start_frame"],
            "abs_frame_error": ferr,
        }

    bijection_ok = sorted(seen_heads) == expected_hids
    if not bijection_ok:
        all_ok = False

    reward = 1 if all_ok else 0
    report = {
        "passed": all_ok,
        "reward": reward,
        "bijection_ok": bijection_ok,
        "exact_head_matches": exact_id_count,
        "total_clips": len(expected_wids),
        "max_abs_frame_error": max_frame_err,
        "tolerance_frames": TOL_FRAMES,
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
