#!/usr/bin/env python3
"""Verify negative/shortcut baselines, exact Decimal inclusive speed boundaries (e.g. 35.99 vs 29.99), oversized-int safety, and airgapped frontier failure replay."""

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
    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    gt_clean = {
        "clips": gt["clips"],
        "ascending_speed_order": gt["ascending_speed_order"],
    }
    cids = [f"highway_{i:02d}" for i in range(1, 7)]

    # 1. Missing / malformed / duplicate JSON
    assert run_eval(None)[0] == 0
    assert run_eval(b"{bad")[0] == 0
    assert run_eval(b'{"clips": {}, "ascending_speed_order": []}')[0] == 0
    r_dup, rep_dup = run_eval(b'{"clips": {}, "clips": {}, "ascending_speed_order": []}')
    assert r_dup == 0 and "duplicate" in (rep_dup.get("error") or "")

    # 2. Boolean masquerading as number
    bool_c = {
        c: {
            "drone_speed_kmh": True,
            "traffic_ground_speed_kmh": 50.0,
            "traffic_direction": "left_to_right",
            "regime": "moderate_flow",
        }
        for c in cids
    }
    r_bool, rep_bool = run_eval(json.dumps({"clips": bool_c, "ascending_speed_order": cids}).encode())
    assert r_bool == 0 and "finite numbers" in (rep_bool.get("error") or "")

    # 3. Oversized 351-digit integer -> reward = 0 without OverflowError crash
    big_int_raw = json.dumps(gt_clean).replace("29.99", "9" * 351, 1)
    r_big, rep_big = run_eval(big_int_raw.encode())
    assert r_big == 0 and "finite numbers" in (rep_big.get("error") or "")

    # 4. Reviewer regression case: highway_01 traffic_ground_speed_kmh = 35.99 vs GT 29.99 (exact 6.0 km/h inclusive boundary)
    exact_bnd = json.loads(json.dumps(gt_clean))
    exact_bnd["clips"]["highway_01"]["traffic_ground_speed_kmh"] = 35.99
    exact_bnd["clips"]["highway_01"]["drone_speed_kmh"] = 19.64  # exact 15.64 + 4.0 km/h inclusive boundary
    r_bnd, rep_bnd = run_eval(json.dumps(exact_bnd).encode())
    assert r_bnd == 1, f"Exact inclusive boundary 35.99 vs 29.99 must score 1, got {rep_bnd}"

    outside_bnd = json.loads(json.dumps(gt_clean))
    outside_bnd["clips"]["highway_01"]["traffic_ground_speed_kmh"] = 35.9901
    assert run_eval(json.dumps(outside_bnd).encode())[0] == 0, "35.9901 vs 29.99 must score 0"

    # 5. Static-drone assumption heuristic (drone_speed=0, constant speed=50)
    const_c = {
        c: {
            "drone_speed_kmh": 0.0,
            "traffic_ground_speed_kmh": 50.0,
            "traffic_direction": "left_to_right",
            "regime": "moderate_flow",
        }
        for c in cids
    }
    assert run_eval(json.dumps({"clips": const_c, "ascending_speed_order": cids}).encode())[0] == 0

    # 6. Replay recorded airgapped frontier model self-evaluation prediction -> reward = 0
    feval = json.loads((TASK_DIR / "authoring" / "frontier_self_eval.json").read_text(encoding="utf-8"))
    r_fe, rep_fe = run_eval(json.dumps(feval["prediction"]).encode())
    assert r_fe == 0 and rep_fe["traffic_speed_passes"] == 5, f"Unexpected frontier replay report: {rep_fe}"

    # 7. Verify independent per-vehicle trajectory validation script exists (TASK_DESIGN.md §3.2 tolerance justification)
    pv_script = TASK_DIR / "authoring" / "per_vehicle_validation.py"
    assert pv_script.is_file(), "Missing authoring/per_vehicle_validation.py"

    print(
        "All Task 12 negative baselines, 35.99-vs-29.99 inclusive Decimal boundary regression, oversized-int guard, "
        f"per-vehicle validation hook, and airgapped frontier failure replay verified (frontier reward = {r_fe}, continuous_score = {rep_fe['continuous_score']})."
    )


if __name__ == "__main__":
    main()
