#!/usr/bin/env python3
"""Strict deterministic verifier for music-spectrogram-harmonic-bijection-001."""
from __future__ import annotations

import json
import os
from pathlib import Path

MIDI_TOL = 1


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
    gt_specs: dict = gt["spectrograms"]
    expected_specs = sorted(gt_specs.keys())
    expected_scores = sorted(g["matched_score_id"] for g in gt_specs.values())

    if not pred_path.is_file():
        _write_result(log_dir, 0, {"passed": False, "error": f"Missing {pred_path}"})
        return 0

    try:
        raw = pred_path.read_text(encoding="utf-8")
        pred = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    except Exception as exc:
        _write_result(log_dir, 0, {"passed": False, "error": f"Invalid JSON: {exc}"})
        return 0

    if not isinstance(pred, dict) or set(pred.keys()) != {"spectrograms"}:
        _write_result(log_dir, 0, {"passed": False, "error": "Top-level JSON must have exact key {'spectrograms'}"})
        return 0

    ps = pred["spectrograms"]
    if not isinstance(ps, dict) or sorted(ps.keys()) != expected_specs:
        _write_result(log_dir, 0, {"passed": False, "error": f"'spectrograms' must have exact keys {expected_specs}"})
        return 0

    details: dict = {}
    all_ok = True
    seen_scores: list[str] = []
    exact_matches = 0
    max_hi_err = 0
    max_lo_err = 0

    for sid in expected_specs:
        g = gt_specs[sid]
        p = ps[sid]
        req = {"matched_score_id", "highest_midi", "lowest_midi"}
        if not isinstance(p, dict) or set(p.keys()) != req:
            all_ok = False
            details[sid] = {"passed": False, "error": f"Must have exact keys {sorted(req)}"}
            continue
        msc = p["matched_score_id"]
        hi = _strict_int(p["highest_midi"])
        lo = _strict_int(p["lowest_midi"])
        if not isinstance(msc, str) or hi is None or lo is None or not (36 <= lo <= hi <= 96):
            all_ok = False
            details[sid] = {"passed": False, "error": "Invalid matched_score_id or integer MIDI bounds"}
            continue
        seen_scores.append(msc)
        id_ok = msc == g["matched_score_id"]
        hi_err = abs(hi - g["highest_midi"])
        lo_err = abs(lo - g["lowest_midi"])
        hi_ok = hi_err <= MIDI_TOL
        lo_ok = lo_err <= MIDI_TOL
        if id_ok:
            exact_matches += 1
        max_hi_err = max(max_hi_err, hi_err)
        max_lo_err = max(max_lo_err, lo_err)
        ok = id_ok and hi_ok and lo_ok
        if not ok:
            all_ok = False
        details[sid] = {
            "passed": ok,
            "id_ok": id_ok,
            "highest_ok": hi_ok,
            "lowest_ok": lo_ok,
            "pred_score": msc,
            "gt_score": g["matched_score_id"],
            "pred_highest_midi": hi,
            "gt_highest_midi": g["highest_midi"],
            "pred_lowest_midi": lo,
            "gt_lowest_midi": g["lowest_midi"],
        }

    bijection_ok = sorted(seen_scores) == expected_scores
    if not bijection_ok:
        all_ok = False

    reward = 1 if all_ok else 0
    report = {
        "passed": all_ok,
        "reward": reward,
        "bijection_ok": bijection_ok,
        "exact_matches": exact_matches,
        "total_spectrograms": len(expected_specs),
        "max_highest_midi_err": max_hi_err,
        "max_lowest_midi_err": max_lo_err,
        "midi_tolerance": MIDI_TOL,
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
