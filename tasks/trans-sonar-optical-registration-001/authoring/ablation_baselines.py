#!/usr/bin/env python3
"""Verify that nop, malformed, duplicate-key, bool-spoofed, non-bijective, and heuristic baselines score reward = 0."""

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
    sids = [f"station_{i:02d}" for i in range(1, 8)]
    sonars = [f"sonar_{c}" for c in ("A", "B", "C", "D", "E", "F", "G")]

    assert run_eval(None)[0] == 0
    assert run_eval(b"{broken")[0] == 0
    assert run_eval(b'{"stations": []}')[0] == 0
    r_dup, rep_dup = run_eval(b'{"stations": {}, "stations": {}}')
    assert r_dup == 0 and "duplicate" in (rep_dup.get("error") or "")

    bool_s = {sid: {"matched_sonar": sonars[i], "range_m": True, "bearing_deg": 0.0} for i, sid in enumerate(sids)}
    r_bool, rep_bool = run_eval(json.dumps({"stations": bool_s}).encode())
    assert r_bool == 0 and "finite numbers" in (rep_bool.get("error") or "")

    nonbij = {sid: {"matched_sonar": "sonar_A", "range_m": 5.8, "bearing_deg": 0.0} for sid in sids}
    r_nb, rep_nb = run_eval(json.dumps({"stations": nonbij}).encode())
    assert r_nb == 0 and "bijection" in (rep_nb.get("error") or "")

    const_s = {sid: {"matched_sonar": sonars[i], "range_m": 5.8, "bearing_deg": 0.0} for i, sid in enumerate(sids)}
    r_const, rep_const = run_eval(json.dumps({"stations": const_s}).encode())
    assert r_const == 0 and rep_const["match_passes"] == 0

    print("All Task 11 negative/ablation baselines verified: reward = 0")


if __name__ == "__main__":
    main()
