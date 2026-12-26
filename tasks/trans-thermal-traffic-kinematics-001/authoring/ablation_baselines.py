#!/usr/bin/env python3
"""Verify that nop, malformed, duplicate-key, bool-spoofed, and uncompensated/constant baselines score reward = 0."""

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
    cids = [f"highway_{i:02d}" for i in range(1, 7)]
    assert run_eval(None)[0] == 0
    assert run_eval(b"{bad")[0] == 0
    assert run_eval(b'{"clips": {}, "ascending_speed_order": []}')[0] == 0
    r_dup, rep_dup = run_eval(b'{"clips": {}, "clips": {}, "ascending_speed_order": []}')
    assert r_dup == 0 and "duplicate" in (rep_dup.get("error") or "")

    bool_c = {c: {"drone_speed_kmh": True, "traffic_ground_speed_kmh": 50.0, "traffic_direction": "left_to_right", "regime": "moderate_flow"} for c in cids}
    r_bool, rep_bool = run_eval(json.dumps({"clips": bool_c, "ascending_speed_order": cids}).encode())
    assert r_bool == 0 and "finite numbers" in (rep_bool.get("error") or "")

    # Static-drone assumption heuristic (drone_speed=0, constant speed=50)
    const_c = {c: {"drone_speed_kmh": 0.0, "traffic_ground_speed_kmh": 50.0, "traffic_direction": "left_to_right", "regime": "moderate_flow"} for c in cids}
    r_const, _ = run_eval(json.dumps({"clips": const_c, "ascending_speed_order": cids}).encode())
    assert r_const == 0

    print("All Task 12 negative/ablation baselines verified: reward = 0")


if __name__ == "__main__":
    main()
