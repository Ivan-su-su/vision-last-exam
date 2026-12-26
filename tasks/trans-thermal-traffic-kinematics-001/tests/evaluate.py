#!/usr/bin/env python3
"""Deterministic offline binary {0, 1} verifier for trans-thermal-traffic-kinematics-001."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

EXPECTED_CLIPS = [f"highway_{i:02d}" for i in range(1, 7)]
VALID_DIRS = {"left_to_right", "right_to_left"}
VALID_REGIMES = {"queued_jam", "moderate_flow", "free_flow"}
EXPECTED_TOP_FIELDS = {"clips", "ascending_speed_order"}
EXPECTED_ENTRY_FIELDS = {"drone_speed_kmh", "traffic_ground_speed_kmh", "traffic_direction", "regime"}


def unique_object_fields(pairs):
    result = {}
    trimmed = set()
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError("non-string JSON key")
        tk = key.strip()
        if key in result or tk in trimmed:
            raise ValueError(f"duplicate or whitespace-colliding JSON key: {key!r}")
        result[key] = value
        trimmed.add(tk)
    return result


def is_finite_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--reward", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    gt = json.loads(args.gt.read_text(encoding="utf-8"))
    gt_clips = gt["clips"]
    gt_order = gt["ascending_speed_order"]
    tol = gt["tolerances"]
    drone_tol = float(tol["drone_speed_abs_kmh"])
    traffic_tol = float(tol["traffic_speed_abs_kmh"])

    report = {
        "task": "vle/trans-thermal-traffic-kinematics-001",
        "valid_format": False,
        "drone_speed_passes": 0,
        "traffic_speed_passes": 0,
        "direction_passes": 0,
        "regime_passes": 0,
        "order_exact_match": False,
        "per_clip": {},
        "continuous_score": 0.0,
        "passed": False,
        "reward": 0,
        "error": None,
    }

    if not args.pred.is_file():
        report["error"] = f"prediction file not found: {args.pred}"
    else:
        try:
            raw_bytes = args.pred.read_bytes()
            if len(raw_bytes) > 256 * 1024:
                raise ValueError("prediction file exceeds 256 KiB limit")
            pred = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=unique_object_fields)
        except Exception as exc:
            pred = None
            report["error"] = f"invalid JSON: {exc}"

        if report["error"] is None:
            if not isinstance(pred, dict) or set(pred.keys()) != EXPECTED_TOP_FIELDS:
                report["error"] = f"top-level JSON object must contain exact keys {sorted(EXPECTED_TOP_FIELDS)}"
            elif not isinstance(pred.get("clips"), dict) or set(pred["clips"].keys()) != set(EXPECTED_CLIPS):
                report["error"] = f"'clips' must be an object with exact keys {EXPECTED_CLIPS}"
            elif not isinstance(pred.get("ascending_speed_order"), list) or len(pred["ascending_speed_order"]) != len(EXPECTED_CLIPS):
                report["error"] = f"'ascending_speed_order' must be a list of {len(EXPECTED_CLIPS)} clip IDs"
            elif any(not isinstance(x, str) for x in pred["ascending_speed_order"]) or set(pred["ascending_speed_order"]) != set(EXPECTED_CLIPS):
                report["error"] = f"'ascending_speed_order' must be a duplicate-free permutation of {EXPECTED_CLIPS}"
            else:
                schema_ok = True
                for cid in EXPECTED_CLIPS:
                    entry = pred["clips"][cid]
                    if not isinstance(entry, dict) or set(entry.keys()) != EXPECTED_ENTRY_FIELDS:
                        report["error"] = f"{cid} must have exact keys {sorted(EXPECTED_ENTRY_FIELDS)}"
                        schema_ok = False
                        break
                    if not (is_finite_number(entry["drone_speed_kmh"]) and is_finite_number(entry["traffic_ground_speed_kmh"])):
                        report["error"] = f"{cid} speeds must be finite numbers"
                        schema_ok = False
                        break
                    if not isinstance(entry["traffic_direction"], str) or entry["traffic_direction"] not in VALID_DIRS:
                        report["error"] = f"{cid} traffic_direction must be in {sorted(VALID_DIRS)}"
                        schema_ok = False
                        break
                    if not isinstance(entry["regime"], str) or entry["regime"] not in VALID_REGIMES:
                        report["error"] = f"{cid} regime must be in {sorted(VALID_REGIMES)}"
                        schema_ok = False
                        break

                if schema_ok:
                    report["valid_format"] = True
                    d_cnt = t_cnt = dir_cnt = reg_cnt = 0
                    for cid in EXPECTED_CLIPS:
                        pe = pred["clips"][cid]
                        ge = gt_clips[cid]
                        d_err = abs(float(pe["drone_speed_kmh"]) - float(ge["drone_speed_kmh"]))
                        t_err = abs(float(pe["traffic_ground_speed_kmh"]) - float(ge["traffic_ground_speed_kmh"]))
                        d_ok = d_err <= drone_tol
                        t_ok = t_err <= traffic_tol
                        dir_ok = pe["traffic_direction"] == ge["traffic_direction"]
                        reg_ok = pe["regime"] == ge["regime"]
                        d_cnt += int(d_ok)
                        t_cnt += int(t_ok)
                        dir_cnt += int(dir_ok)
                        reg_cnt += int(reg_ok)
                        report["per_clip"][cid] = {
                            "drone_err_kmh": round(d_err, 6),
                            "drone_ok": d_ok,
                            "traffic_err_kmh": round(t_err, 6),
                            "traffic_ok": t_ok,
                            "direction_ok": dir_ok,
                            "regime_ok": reg_ok,
                        }
                    ord_ok = pred["ascending_speed_order"] == gt_order
                    report["drone_speed_passes"] = d_cnt
                    report["traffic_speed_passes"] = t_cnt
                    report["direction_passes"] = dir_cnt
                    report["regime_passes"] = reg_cnt
                    report["order_exact_match"] = ord_ok
                    total_checks = 4 * len(EXPECTED_CLIPS) + 1
                    passed_checks = d_cnt + t_cnt + dir_cnt + reg_cnt + int(ord_ok)
                    report["continuous_score"] = round(passed_checks / total_checks, 6)
                    report["passed"] = passed_checks == total_checks
                    report["reward"] = 1 if report["passed"] else 0

    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{report['reward']}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
