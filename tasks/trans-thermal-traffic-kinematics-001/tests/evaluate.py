#!/usr/bin/env python3
"""Verifier for trans-thermal-traffic-kinematics-001 (12 silent LWIR clips, 73 simultaneous checks)."""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import sys
from typing import Any

MAX_ANSWER_BYTES = 262_144
VALID_DIRECTIONS = {"left_to_right", "right_to_left"}
VALID_REGIMES = {"queued_jam", "moderate_flow", "free_flow"}


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seen_stripped: set[str] = set()
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k!r}")
        sk = k.strip()
        if sk in seen_stripped:
            raise ValueError(f"whitespace-colliding JSON key: {k!r}")
        seen_stripped.add(sk)
        out[k] = v
    return out


def _as_finite_decimal(val: Any) -> Decimal | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if isinstance(val, float) and not math.isfinite(val):
        return None
    try:
        d = Decimal(str(val))
    except (InvalidOperation, ValueError):
        return None
    if not d.is_finite():
        return None
    # Guard against oversized integers that cannot be converted to float
    try:
        f = float(d)
    except OverflowError:
        return None
    if not math.isfinite(f):
        return None
    return d


def evaluate(gt: dict[str, Any], pred: Any) -> tuple[int, dict[str, Any]]:
    report: dict[str, Any] = {
        "task": "vle/trans-thermal-traffic-kinematics-001",
        "valid_format": False,
        "drone_speed_passes": 0,
        "traffic_speed_passes": 0,
        "fastest_speed_passes": 0,
        "slowest_speed_passes": 0,
        "direction_passes": 0,
        "regime_passes": 0,
        "fastest_clip_match": False,
        "per_clip": {},
        "continuous_score": 0.0,
        "passed": False,
        "reward": 0,
        "error": None,
    }

    if not isinstance(pred, dict):
        report["error"] = "root JSON must be an object"
        return 0, report

    expected_top = {"clips", "fastest_clip"}
    if set(pred.keys()) != expected_top:
        report["error"] = f"root keys must be {sorted(expected_top)}, got {sorted(pred.keys())}"
        return 0, report

    clips_pred = pred["clips"]
    fc_pred = pred["fastest_clip"]
    gt_clips: dict[str, Any] = gt["clips"]
    expected_ids = sorted(gt_clips.keys())

    if not isinstance(clips_pred, dict) or sorted(clips_pred.keys()) != expected_ids:
        report["error"] = f"clips must contain exact keys {expected_ids}"
        return 0, report

    if not isinstance(fc_pred, str) or fc_pred not in gt_clips:
        report["error"] = f"fastest_clip must be a valid clip ID string in {expected_ids}"
        return 0, report

    tol_drone = Decimal(str(gt["tolerances"]["drone_speed_abs_kmh"]))
    tol_traffic = Decimal(str(gt["tolerances"]["traffic_speed_abs_kmh"]))
    tol_fast = Decimal(str(gt["tolerances"]["fastest_vehicle_speed_abs_kmh"]))
    tol_slow = Decimal(str(gt["tolerances"]["slowest_vehicle_speed_abs_kmh"]))

    req_fields = {
        "drone_speed_kmh",
        "traffic_ground_speed_kmh",
        "fastest_vehicle_speed_kmh",
        "slowest_vehicle_speed_kmh",
        "traffic_direction",
        "regime",
    }

    drone_pass = traffic_pass = fast_pass = slow_pass = dir_pass = reg_pass = 0
    for cid in expected_ids:
        entry = clips_pred[cid]
        if not isinstance(entry, dict) or set(entry.keys()) != req_fields:
            report["error"] = f"{cid} must be an object with exact keys {sorted(req_fields)}"
            return 0, report

        p_drone = _as_finite_decimal(entry["drone_speed_kmh"])
        p_traf = _as_finite_decimal(entry["traffic_ground_speed_kmh"])
        p_fast = _as_finite_decimal(entry["fastest_vehicle_speed_kmh"])
        p_slow = _as_finite_decimal(entry["slowest_vehicle_speed_kmh"])
        p_dir = entry["traffic_direction"]
        p_reg = entry["regime"]
        if p_drone is None or p_traf is None or p_fast is None or p_slow is None:
            report["error"] = f"{cid} speed fields must be finite numbers (non-boolean)"
            return 0, report
        if not isinstance(p_dir, str) or p_dir not in VALID_DIRECTIONS:
            report["error"] = f"{cid} traffic_direction must be one of {sorted(VALID_DIRECTIONS)}"
            return 0, report
        if not isinstance(p_reg, str) or p_reg not in VALID_REGIMES:
            report["error"] = f"{cid} regime must be one of {sorted(VALID_REGIMES)}"
            return 0, report

        g = gt_clips[cid]
        d_err = abs(p_drone - Decimal(str(g["drone_speed_kmh"])))
        t_err = abs(p_traf - Decimal(str(g["traffic_ground_speed_kmh"])))
        f_err = abs(p_fast - Decimal(str(g["fastest_vehicle_speed_kmh"])))
        s_err = abs(p_slow - Decimal(str(g["slowest_vehicle_speed_kmh"])))

        d_ok = d_err <= tol_drone
        t_ok = t_err <= tol_traffic
        f_ok = f_err <= tol_fast
        s_ok = s_err <= tol_slow
        dir_ok = p_dir == g["traffic_direction"]
        reg_ok = p_reg == g["regime"]

        drone_pass += int(d_ok)
        traffic_pass += int(t_ok)
        fast_pass += int(f_ok)
        slow_pass += int(s_ok)
        dir_pass += int(dir_ok)
        reg_pass += int(reg_ok)

        report["per_clip"][cid] = {
            "drone_err_kmh": round(float(d_err), 4),
            "drone_ok": d_ok,
            "traffic_err_kmh": round(float(t_err), 4),
            "traffic_ok": t_ok,
            "fastest_err_kmh": round(float(f_err), 4),
            "fastest_ok": f_ok,
            "slowest_err_kmh": round(float(s_err), 4),
            "slowest_ok": s_ok,
            "direction_ok": dir_ok,
            "regime_ok": reg_ok,
        }

    fc_ok = fc_pred == gt["fastest_clip"]
    n_clips = len(expected_ids)
    total_checks = 6 * n_clips + 1
    passed_checks = drone_pass + traffic_pass + fast_pass + slow_pass + dir_pass + reg_pass + int(fc_ok)
    all_ok = passed_checks == total_checks

    report["valid_format"] = True
    report["drone_speed_passes"] = drone_pass
    report["traffic_speed_passes"] = traffic_pass
    report["fastest_speed_passes"] = fast_pass
    report["slowest_speed_passes"] = slow_pass
    report["direction_passes"] = dir_pass
    report["regime_passes"] = reg_pass
    report["fastest_clip_match"] = fc_ok
    report["passed_checks"] = passed_checks
    report["total_checks"] = total_checks
    report["continuous_score"] = round(passed_checks / float(total_checks), 4)
    report["passed"] = all_ok
    report["reward"] = 1 if all_ok else 0
    return report["reward"], report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--reward", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    pred_path = Path(args.pred)

    reward = 0
    report: dict[str, Any] = {
        "task": "vle/trans-thermal-traffic-kinematics-001",
        "valid_format": False,
        "passed": False,
        "reward": 0,
        "error": None,
    }

    if not pred_path.is_file():
        report["error"] = f"missing prediction file: {pred_path}"
    else:
        raw = pred_path.read_bytes()
        if len(raw) > MAX_ANSWER_BYTES:
            report["error"] = f"prediction exceeds {MAX_ANSWER_BYTES} bytes"
        else:
            try:
                text = raw.decode("utf-8")
                pred = json.loads(text, object_pairs_hook=_reject_dup_keys)
            except Exception as exc:
                report["error"] = f"invalid JSON: {exc}"
            else:
                reward, report = evaluate(gt, pred)

    Path(args.reward).parent.mkdir(parents=True, exist_ok=True)
    Path(args.reward).write_text(f"{reward}\n", encoding="utf-8")
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
