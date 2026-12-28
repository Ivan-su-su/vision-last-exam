#!/usr/bin/env python3
"""Verify negative/shortcut baselines, exact Decimal inclusive/exclusive boundaries across all 4 speed tolerances, oversized-int safety, bulk FFT shortcut failure, and airgapped frontier replay."""

from __future__ import annotations

from decimal import Decimal
import json
import subprocess
import sys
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
                sys.executable,
                str(TASK_DIR / "tests" / "evaluate.py"),
                "--gt",
                str(TASK_DIR / "tests" / "gt.json"),
                "--pred",
                str(pred_p),
                "--reward",
                str(rew_p),
                "--report",
                str(rep_p),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.returncode == 0
        return int(rew_p.read_text().strip()), json.loads(rep_p.read_text())


def main() -> None:
    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    gt_clean = {"clips": gt["clips"], "fastest_clip": gt["fastest_clip"]}
    tols = gt["tolerances"]
    cids = sorted(gt["clips"].keys())

    # 0. Exact GT sanity check
    assert run_eval(json.dumps(gt_clean).encode())[0] == 1

    # 1. Missing / malformed / duplicate JSON
    assert run_eval(None)[0] == 0
    assert run_eval(b"{bad")[0] == 0
    assert run_eval(b'{"clips": {}, "fastest_clip": "highway_04"}')[0] == 0
    r_dup, rep_dup = run_eval(b'{"clips": {}, "clips": {}, "fastest_clip": "highway_04"}')
    assert r_dup == 0 and "duplicate" in (rep_dup.get("error") or "")

    # 2. Boolean masquerading as number
    bool_c = json.loads(json.dumps(gt_clean))
    bool_c["clips"]["highway_01"]["drone_speed_kmh"] = True
    r_bool, rep_bool = run_eval(json.dumps(bool_c).encode())
    assert r_bool == 0 and "finite numbers" in (rep_bool.get("error") or "")

    # 3. Oversized 351-digit integer -> reward = 0 without OverflowError crash
    first_spd = str(gt_clean["clips"]["highway_01"]["traffic_ground_speed_kmh"])
    big_int_raw = json.dumps(gt_clean).replace(first_spd, "9" * 351, 1)
    r_big, rep_big = run_eval(big_int_raw.encode())
    assert r_big == 0 and "finite numbers" in (rep_big.get("error") or "")

    # 4. Exact Decimal inclusive/exclusive boundaries across all 4 tolerances
    d_tol = Decimal(str(tols["drone_speed_abs_kmh"]))
    t_tol = Decimal(str(tols["traffic_speed_abs_kmh"]))
    f_tol = Decimal(str(tols["fastest_vehicle_speed_abs_kmh"]))
    s_tol = Decimal(str(tols["slowest_vehicle_speed_abs_kmh"]))

    for sgn_mult in (1, -1):
        exact_bnd = json.loads(json.dumps(gt_clean))
        for cid in cids:
            c0 = exact_bnd["clips"][cid]
            c0["drone_speed_kmh"] = float(Decimal(str(c0["drone_speed_kmh"])) + sgn_mult * d_tol)
            c0["traffic_ground_speed_kmh"] = float(Decimal(str(c0["traffic_ground_speed_kmh"])) + sgn_mult * t_tol)
            c0["fastest_vehicle_speed_kmh"] = float(Decimal(str(c0["fastest_vehicle_speed_kmh"])) + sgn_mult * f_tol)
            c0["slowest_vehicle_speed_kmh"] = float(Decimal(str(c0["slowest_vehicle_speed_kmh"])) + sgn_mult * s_tol)
        r_bnd, rep_bnd = run_eval(json.dumps(exact_bnd).encode())
        assert r_bnd == 1, f"Exact inclusive boundary ({sgn_mult:+d}*tol) must score 1, got {rep_bnd}"

    for field, tol_d in [
        ("drone_speed_kmh", d_tol),
        ("traffic_ground_speed_kmh", t_tol),
        ("fastest_vehicle_speed_kmh", f_tol),
        ("slowest_vehicle_speed_kmh", s_tol),
    ]:
        outside = json.loads(json.dumps(gt_clean))
        base_d = Decimal(str(outside["clips"]["highway_01"][field]))
        outside["clips"]["highway_01"][field] = float(base_d + tol_d + Decimal("0.0001"))
        assert run_eval(json.dumps(outside).encode())[0] == 0, f"Outside boundary on {field} must score 0"

    # 5. Bulk single-mode shortcut (ignoring intra-clip speed spread & cool-roofed fast cars) -> reward = 0
    bulk_pred = json.loads(json.dumps(gt_clean))
    for cid in cids:
        e = bulk_pred["clips"][cid]["traffic_ground_speed_kmh"]
        bulk_pred["clips"][cid]["fastest_vehicle_speed_kmh"] = e
        bulk_pred["clips"][cid]["slowest_vehicle_speed_kmh"] = e
    assert run_eval(json.dumps(bulk_pred).encode())[0] == 0

    # 6. Zero ego-motion compensation shortcut (ignoring +-13.5..17.1 km/h drone speed) -> reward = 0
    no_ego = json.loads(json.dumps(gt_clean))
    for cid in cids:
        no_ego["clips"][cid]["drone_speed_kmh"] = 0.0
    assert run_eval(json.dumps(no_ego).encode())[0] == 0

    # 7. Replay recorded airgapped frontier model self-evaluation prediction if present
    fe_path = TASK_DIR / "authoring" / "frontier_self_eval.json"
    if fe_path.is_file():
        feval = json.loads(fe_path.read_text(encoding="utf-8"))
        if "slowest_vehicle_speed_kmh" in feval["prediction"]["clips"].get("highway_01", {}):
            r_fe, rep_fe = run_eval(json.dumps(feval["prediction"]).encode())
            expected_r = int(feval["verifier_report"]["reward"])
            assert r_fe == expected_r, f"Frontier self-eval replay mismatch: got {r_fe}, expected {expected_r} ({rep_fe})"
            hb = feval.get("harbor_budget_outcome", {})
            assert hb.get("reward_within_timeout") == 0, f"Expected reward_within_timeout=0, got {hb}"
            print(
                f"Frontier self-eval replay verified: harbor_7200s_reward = {hb.get('reward_within_timeout')}, "
                f"unbounded_14753s_reward = {r_fe} ({rep_fe['passed_checks']}/{rep_fe['total_checks']}, "
                f"continuous_score = {rep_fe['continuous_score']})"
            )

    pv_script = TASK_DIR / "authoring" / "per_vehicle_validation.py"
    assert pv_script.is_file(), "Missing authoring/per_vehicle_validation.py"
    print("All negative baselines, exact +-Decimal inclusive/exclusive boundaries across all 4 tolerances, bulk-mode/no-ego shortcuts, and oversized-int guard PASSED.")


if __name__ == "__main__":
    main()
