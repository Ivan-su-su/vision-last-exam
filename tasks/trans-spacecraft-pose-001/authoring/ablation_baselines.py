#!/usr/bin/env python3
"""Verify negative/shortcut baselines, exact decimal inclusive boundaries, oversized-int safety, and airgapped frontier self-eval replay."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent


def run_eval(pred_bytes: bytes | None) -> tuple[int, dict]:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pred_p = td_p / "answer.json"
        if pred_bytes is not None:
            pred_p.write_bytes(pred_bytes)
        rew_p = td_p / "reward.txt"
        rep_p = td_p / "report.json"
        res = subprocess.run(
            [
                "python3",
                str(TASK_DIR / "tests" / "evaluate.py"),
                "--gt", str(TASK_DIR / "tests" / "gt.json"),
                "--pred", str(pred_p),
                "--reward", str(rew_p),
                "--report", str(rep_p),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.returncode == 0
        return int(rew_p.read_text().strip()), json.loads(rep_p.read_text())


def main() -> None:
    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))["maneuvers"]
    gt_clean = {
        rid: {
            "matched_target": g["matched_target"],
            "relative_rotation_deg": g["relative_rotation_deg"],
            "target_range_m": g["target_range_m"],
            "radial_motion": g["radial_motion"],
        }
        for rid, g in gt.items()
    }

    # 1. Missing output (nop) -> 0
    assert run_eval(None)[0] == 0

    # 2. Malformed JSON -> 0 without crash
    assert run_eval(b"{not valid json")[0] == 0
    assert run_eval(b'{"maneuvers": []}')[0] == 0

    # 3. Duplicate & whitespace-colliding keys -> 0
    r_dup, rep_dup = run_eval(b'{"maneuvers": {}, "maneuvers": {}}')
    assert r_dup == 0 and "duplicate" in (rep_dup.get("error") or "")

    # 4. Boolean masquerading as number -> 0
    prior = json.loads((TASK_DIR / "environment" / "assets" / "navigation_prior.json").read_text(encoding="utf-8"))
    tgts = ["target_A", "target_B", "target_C", "target_D", "target_E", "target_F"]
    bool_man = {
        rid: {
            "matched_target": tgts[i],
            "relative_rotation_deg": True,
            "target_range_m": 3.5,
            "radial_motion": "approaching",
        }
        for i, rid in enumerate(sorted(prior["references"].keys()))
    }
    r_bool, rep_bool = run_eval(json.dumps({"maneuvers": bool_man}).encode())
    assert r_bool == 0 and "finite numbers" in (rep_bool.get("error") or "")

    # 5. Oversized 351-digit integer -> 0 without OverflowError crash
    big_int_raw = json.dumps({"maneuvers": gt_clean}).replace(
        str(gt_clean["ref_01"]["relative_rotation_deg"]), "9" * 351, 1
    )
    r_big, rep_big = run_eval(big_int_raw.encode())
    assert r_big == 0 and "finite numbers" in (rep_big.get("error") or "")

    # 6. Exact decimal inclusive boundary preservation (ref_01: 10.5309 + 4.0 = 14.5309, 3.0305 + 0.30 = 3.3305)
    exact_bnd = json.loads(json.dumps({"maneuvers": gt_clean}))
    exact_bnd["maneuvers"]["ref_01"]["relative_rotation_deg"] = 14.5309
    exact_bnd["maneuvers"]["ref_01"]["target_range_m"] = 3.3305
    assert run_eval(json.dumps(exact_bnd).encode())[0] == 1, "Exact inclusive decimal boundary must score 1"

    outside_bnd = json.loads(json.dumps(exact_bnd))
    outside_bnd["maneuvers"]["ref_01"]["relative_rotation_deg"] = 14.5310
    assert run_eval(json.dumps(outside_bnd).encode())[0] == 0, "Just outside rotation boundary must score 0"

    # 7. Non-bijective duplicate target -> 0
    dup_tgt = {
        rid: {
            "matched_target": "target_A",
            "relative_rotation_deg": 10.0,
            "target_range_m": 3.5,
            "radial_motion": "approaching",
        }
        for rid in sorted(prior["references"].keys())
    }
    r_dupt, rep_dupt = run_eval(json.dumps({"maneuvers": dup_tgt}).encode())
    assert r_dupt == 0 and "bijection" in (rep_dupt.get("error") or "")

    # 8. Constant / identity-order heuristic baseline -> 0
    const_man = {
        rid: {
            "matched_target": tgts[i],
            "relative_rotation_deg": 10.0,
            "target_range_m": float(prior["references"][rid]["ref_range_m"]),
            "radial_motion": "approaching",
        }
        for i, rid in enumerate(sorted(prior["references"].keys()))
    }
    r_const, rep_const = run_eval(json.dumps({"maneuvers": const_man}).encode())
    assert r_const == 0

    # 9. Replay recorded airgapped frontier model self-evaluation prediction & verify sanitized trace -> reward = 0
    feval = json.loads((TASK_DIR / "authoring" / "frontier_self_eval.json").read_text(encoding="utf-8"))
    r_fe, rep_fe = run_eval(json.dumps(feval["prediction"]).encode())
    assert r_fe == 0 and rep_fe["rotation_passes"] == 5, f"Unexpected frontier replay report: {rep_fe}"
    trace = json.loads((TASK_DIR / feval["execution_environment"]["sanitized_trace_path"]).read_text(encoding="utf-8"))
    assert trace["timing"]["elapsed_wall_time_sec"] == 2103 and len(trace["tool_calls"]) == 48
    assert all(float(g["relative_rotation_deg"]) < 25.0 for g in gt.values()), "All intended pairs must satisfy < 25 deg slew bound"

    print(
        "All negative baselines, oversized-int guards, exact decimal inclusive boundaries, <25 deg slew bound, and "
        f"airgapped frontier failure replay + trace verified (frontier reward = {r_fe}, continuous_score = {rep_fe['continuous_score']})."
    )


if __name__ == "__main__":
    main()
