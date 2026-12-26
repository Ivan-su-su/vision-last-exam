#!/usr/bin/env python3
"""Strict deterministic verifier for forensics-prnu-sensor-attribution-001."""
from __future__ import annotations

import json
import os
from pathlib import Path

VALID_ROTATIONS = {0, 90, 180, 270}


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
    gt_ev: dict = gt["evidence"]
    expected_evs = sorted(gt_ev.keys())
    valid_sensors = sorted({g["sensor_id"] for g in gt_ev.values()})

    if not pred_path.is_file():
        _write_result(log_dir, 0, {"passed": False, "error": f"Missing {pred_path}"})
        return 0

    try:
        raw = pred_path.read_text(encoding="utf-8")
        pred = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    except Exception as exc:
        _write_result(log_dir, 0, {"passed": False, "error": f"Invalid JSON: {exc}"})
        return 0

    if not isinstance(pred, dict) or set(pred.keys()) != {"evidence"}:
        _write_result(log_dir, 0, {"passed": False, "error": "Top-level JSON must have exact key {'evidence'}"})
        return 0

    pe = pred["evidence"]
    if not isinstance(pe, dict) or sorted(pe.keys()) != expected_evs:
        _write_result(log_dir, 0, {"passed": False, "error": f"'evidence' must have exact keys {expected_evs}"})
        return 0

    details: dict = {}
    all_ok = True
    sensor_hits = 0
    rot_hits = 0
    joint_hits = 0

    for eid in expected_evs:
        g = gt_ev[eid]
        p = pe[eid]
        req = {"sensor_id", "rotation_deg"}
        if not isinstance(p, dict) or set(p.keys()) != req:
            all_ok = False
            details[eid] = {"passed": False, "error": f"Must have exact keys {sorted(req)}"}
            continue
        sid = p["sensor_id"]
        rot = _strict_int(p["rotation_deg"])
        if not isinstance(sid, str) or sid not in valid_sensors or rot is None or rot not in VALID_ROTATIONS:
            all_ok = False
            details[eid] = {"passed": False, "error": "Invalid sensor_id or rotation_deg (must be in {0, 90, 180, 270})"}
            continue
        s_ok = sid == g["sensor_id"]
        r_ok = rot == g["rotation_deg"]
        if s_ok:
            sensor_hits += 1
        if r_ok:
            rot_hits += 1
        ok = s_ok and r_ok
        if ok:
            joint_hits += 1
        else:
            all_ok = False
        details[eid] = {
            "passed": ok,
            "sensor_ok": s_ok,
            "rotation_ok": r_ok,
            "pred_sensor": sid,
            "gt_sensor": g["sensor_id"],
            "pred_rotation_deg": rot,
            "gt_rotation_deg": g["rotation_deg"],
        }

    reward = 1 if all_ok else 0
    report = {
        "passed": all_ok,
        "reward": reward,
        "joint_exact_hits": joint_hits,
        "sensor_exact_hits": sensor_hits,
        "rotation_exact_hits": rot_hits,
        "total_evidence": len(expected_evs),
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
