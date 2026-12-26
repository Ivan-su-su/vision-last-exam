#!/usr/bin/env python3
"""Strict deterministic verifier for sport-dance-uniform-mot-001."""
from __future__ import annotations

import json
import os
from pathlib import Path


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


def _write_result(log_dir: Path, reward: int, report: dict) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    (log_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def evaluate(gt_path: Path, pred_path: Path, log_dir: Path) -> int:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_clips: dict = gt["clips"]
    expected_cids = sorted(gt_clips.keys())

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

    pred_clips = pred["clips"]
    if not isinstance(pred_clips, dict) or sorted(pred_clips.keys()) != expected_cids:
        _write_result(
            log_dir,
            0,
            {"passed": False, "error": f"'clips' must contain exact keys {expected_cids}"},
        )
        return 0

    details: dict = {}
    all_ok = True
    matched_athletes = 0
    total_athletes = 0
    exact_clips = 0

    for cid in expected_cids:
        g = gt_clips[cid]
        p = pred_clips[cid]
        g_map: dict[str, str] = g["identity_mapping"]
        g_ord: list[str] = g["end_left_to_right_order"]
        k = len(g_map)
        total_athletes += k

        req_keys = {"identity_mapping", "end_left_to_right_order"}
        if not isinstance(p, dict) or set(p.keys()) != req_keys:
            all_ok = False
            details[cid] = {"passed": False, "error": f"Must have exact keys {sorted(req_keys)}"}
            continue

        pmap = p["identity_mapping"]
        pord = p["end_left_to_right_order"]
        expected_a = sorted(g_map.keys())
        expected_b = sorted(g_map.values())

        if (
            not isinstance(pmap, dict)
            or sorted(pmap.keys()) != expected_a
            or not all(isinstance(v, str) for v in pmap.values())
            or sorted(pmap.values()) != expected_b
        ):
            all_ok = False
            details[cid] = {
                "passed": False,
                "error": f"identity_mapping must be a valid bijection from {expected_a} to {expected_b}",
            }
            continue

        if (
            not isinstance(pord, list)
            or len(pord) != k
            or not all(isinstance(v, str) for v in pord)
            or sorted(pord) != expected_a
        ):
            all_ok = False
            details[cid] = {
                "passed": False,
                "error": f"end_left_to_right_order must be a permutation of {expected_a}",
            }
            continue

        n_match = sum(1 for a in expected_a if pmap[a] == g_map[a])
        matched_athletes += n_match
        map_ok = n_match == k
        ord_ok = pord == g_ord
        c_ok = map_ok and ord_ok
        if c_ok:
            exact_clips += 1
        else:
            all_ok = False

        details[cid] = {
            "passed": c_ok,
            "mapping_exact": map_ok,
            "order_exact": ord_ok,
            "matched_athletes": n_match,
            "total_athletes": k,
            "pred_order": pord,
            "gt_order": g_ord,
        }

    reward = 1 if all_ok else 0
    report = {
        "passed": all_ok,
        "reward": reward,
        "exact_clips": exact_clips,
        "total_clips": len(expected_cids),
        "matched_athletes": matched_athletes,
        "total_athletes": total_athletes,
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
