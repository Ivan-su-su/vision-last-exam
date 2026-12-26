#!/usr/bin/env python3
"""Strict deterministic verifier for comm-braille-embossed-shadow-001."""
from __future__ import annotations

import json
import os
from pathlib import Path

DOT_TOL = 2
MAX_EDIT_PER_PLATE = 1
MAX_TOTAL_CER = 0.03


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


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def _write_result(log_dir: Path, reward: int, report: dict) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    (log_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate(gt_path: Path, pred_path: Path, log_dir: Path) -> int:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_plates: dict = gt["plates"]
    expected_ids = sorted(gt_plates.keys())

    if not pred_path.is_file():
        _write_result(log_dir, 0, {"passed": False, "error": f"Missing {pred_path}"})
        return 0

    try:
        raw = pred_path.read_text(encoding="utf-8")
        pred = json.loads(raw, object_pairs_hook=_no_dup_pairs)
    except Exception as exc:
        _write_result(log_dir, 0, {"passed": False, "error": f"Invalid JSON: {exc}"})
        return 0

    if not isinstance(pred, dict) or set(pred.keys()) != {"plates"}:
        _write_result(log_dir, 0, {"passed": False, "error": "Top-level JSON must have exact key {'plates'}"})
        return 0

    pp = pred["plates"]
    if not isinstance(pp, dict) or sorted(pp.keys()) != expected_ids:
        _write_result(log_dir, 0, {"passed": False, "error": f"'plates' must have exact keys {expected_ids}"})
        return 0

    details: dict = {}
    all_ok = True
    total_edits = 0
    total_chars = 0
    max_dot_err = 0
    exact_cells = 0

    for pid in expected_ids:
        g = gt_plates[pid]
        p = pp[pid]
        req = {"decoded_text", "cell_count", "raised_dot_count"}
        if not isinstance(p, dict) or set(p.keys()) != req:
            all_ok = False
            details[pid] = {"passed": False, "error": f"Must have exact keys {sorted(req)}"}
            continue
        txt = p["decoded_text"]
        cc = _strict_int(p["cell_count"])
        dc = _strict_int(p["raised_dot_count"])
        if not isinstance(txt, str) or cc is None or dc is None or cc < 0 or dc < 0:
            all_ok = False
            details[pid] = {"passed": False, "error": "Invalid decoded_text or non-negative integer counts"}
            continue

        norm_pred = " ".join(txt.strip().lower().split())
        norm_gt = " ".join(g["decoded_text"].strip().lower().split())
        ed = _levenshtein(norm_pred, norm_gt)
        total_edits += ed
        total_chars += len(norm_gt)

        cell_ok = cc == g["cell_count"]
        if cell_ok:
            exact_cells += 1
        dot_err = abs(dc - g["raised_dot_count"])
        max_dot_err = max(max_dot_err, dot_err)
        dot_ok = dot_err <= DOT_TOL
        text_ok = ed <= MAX_EDIT_PER_PLATE
        ok = cell_ok and dot_ok and text_ok
        if not ok:
            all_ok = False

        details[pid] = {
            "passed": ok,
            "cell_ok": cell_ok,
            "dot_ok": dot_ok,
            "text_ok": text_ok,
            "edit_distance": ed,
            "pred_text": norm_pred,
            "gt_text": norm_gt,
            "pred_cell_count": cc,
            "gt_cell_count": g["cell_count"],
            "pred_raised_dot_count": dc,
            "gt_raised_dot_count": g["raised_dot_count"],
        }

    cer = float(total_edits) / max(1, total_chars)
    cer_ok = cer <= MAX_TOTAL_CER
    if not cer_ok:
        all_ok = False

    reward = 1 if all_ok else 0
    report = {
        "passed": all_ok,
        "reward": reward,
        "exact_cell_plates": exact_cells,
        "total_plates": len(expected_ids),
        "max_dot_abs_error": max_dot_err,
        "dot_tolerance": DOT_TOL,
        "total_edit_distance": total_edits,
        "total_gt_chars": total_chars,
        "cer": round(cer, 4),
        "max_total_cer": MAX_TOTAL_CER,
        "cer_ok": cer_ok,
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
