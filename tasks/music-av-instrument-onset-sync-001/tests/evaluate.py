#!/usr/bin/env python3
"""Strict deterministic verifier for music-av-instrument-onset-sync-001."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

VALID_REGIMES = {"audio_leads", "synchronized", "audio_lags"}
OFFSET_TOL_MS = 65.0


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
    gt_clips: dict = gt["clips"]
    expected_ids = sorted(gt_clips.keys())

    if not pred_path.is_file():
        _write_result(log_dir, 0, {"passed": False, "error": f"Missing {pred_path}"})
        return 0

    try:
        raw = pred_path.read_text(encoding="utf-8")
        pred = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    except Exception as exc:
        _write_result(log_dir, 0, {"passed": False, "error": f"Invalid JSON: {exc}"})
        return 0

    if not isinstance(pred, dict) or set(pred.keys()) != {"clips"}:
        _write_result(log_dir, 0, {"passed": False, "error": "Top-level JSON must have exact key {'clips'}"})
        return 0

    pc = pred["clips"]
    if not isinstance(pc, dict) or sorted(pc.keys()) != expected_ids:
        _write_result(log_dir, 0, {"passed": False, "error": f"'clips' must contain exact keys {expected_ids}"})
        return 0

    details: dict = {}
    all_ok = True
    exact_regimes = 0
    max_err_ms = 0.0

    for cid in expected_ids:
        g = gt_clips[cid]
        p = pc[cid]
        if not isinstance(p, dict) or set(p.keys()) != {"sync_regime", "audio_offset_ms"}:
            all_ok = False
            details[cid] = {"passed": False, "error": "Entry must have exact keys {'sync_regime', 'audio_offset_ms'}"}
            continue
        reg = p["sync_regime"]
        off = _strict_float(p["audio_offset_ms"])
        if not isinstance(reg, str) or reg not in VALID_REGIMES or off is None:
            all_ok = False
            details[cid] = {"passed": False, "error": "Invalid sync_regime or non-numeric/bool audio_offset_ms"}
            continue

        reg_ok = reg == g["sync_regime"]
        err_ms = abs(off - float(g["audio_offset_ms"]))
        # Apply inclusive <= BEFORE diagnostic rounding
        off_ok = err_ms <= OFFSET_TOL_MS
        if reg_ok:
            exact_regimes += 1
        if err_ms > max_err_ms:
            max_err_ms = err_ms
        ok = reg_ok and off_ok
        if not ok:
            all_ok = False
        details[cid] = {
            "passed": ok,
            "regime_ok": reg_ok,
            "offset_ok": off_ok,
            "pred_regime": reg,
            "gt_regime": g["sync_regime"],
            "pred_offset_ms": round(off, 2),
            "gt_offset_ms": round(float(g["audio_offset_ms"]), 2),
            "abs_error_ms": round(err_ms, 2),
        }

    reward = 1 if all_ok else 0
    report = {
        "passed": all_ok,
        "reward": reward,
        "exact_regimes": exact_regimes,
        "total_clips": len(expected_ids),
        "max_abs_error_ms": round(max_err_ms, 2),
        "tolerance_ms": OFFSET_TOL_MS,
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
