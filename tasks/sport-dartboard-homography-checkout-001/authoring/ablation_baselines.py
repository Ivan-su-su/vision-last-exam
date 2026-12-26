#!/usr/bin/env python3
"""Ablation & adversarial negative baselines for sport-dartboard-homography-checkout-001."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
EVAL_SCRIPT = TASK_DIR / "tests" / "evaluate.py"
GT_PATH = TASK_DIR / "tests" / "gt.json"
STATE_PATH = TASK_DIR / "environment" / "assets" / "match_state.json"


def run_eval(payload: str | None) -> int:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pred_path = tdp / "answer.json"
        log_dir = tdp / "logs"
        if payload is not None:
            pred_path.write_text(payload, encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "VLE_GT_PATH": str(GT_PATH),
            "VLE_PRED_PATH": str(pred_path),
            "VLE_LOG_DIR": str(log_dir),
        }
        res = subprocess.run([sys.executable, str(EVAL_SCRIPT)], env=env, capture_output=True, text=True)
        assert res.returncode == 0, f"Evaluator crashed: {res.stderr}"
        rew = int((log_dir / "reward.txt").read_text(encoding="utf-8").strip())
        assert not (log_dir / "reward.json").exists(), "Must not emit reward.json"
        return rew


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    vids = sorted(gt["visits"].keys())

    # 1. Missing answer file
    assert run_eval(None) == 0, "Missing file must fail"
    # 2. Malformed JSON
    assert run_eval("{broken json") == 0, "Malformed JSON must fail"
    # 3. Duplicate key smuggling
    gt_clean = {
        vid: {
            "dart_beds": g["dart_beds"],
            "visit_total": g["visit_total"],
            "checkout_outcome": g["checkout_outcome"],
            "ending_remaining": g["ending_remaining"],
        }
        for vid, g in gt["visits"].items()
    }
    dup_json = '{"visits": ' + json.dumps(gt_clean) + ', "visits": ' + json.dumps(gt_clean) + "}"
    assert run_eval(dup_json) == 0, "Duplicate key must fail"

    # 4. Bool masquerading as integer (visit_total=True / ending_remaining=False)
    bool_fake = json.loads(json.dumps({"visits": gt_clean}))
    bool_fake["visits"]["visit_02"]["ending_remaining"] = False
    assert run_eval(json.dumps(bool_fake)) == 0, "Boolean masquerading as int must fail"

    # 5. Constant naive 3xS20 baseline
    const_pred = {"visits": {}}
    for v in state["visits"]:
        rem = v["starting_remaining"]
        const_pred["visits"][v["visit_id"]] = {
            "dart_beds": ["S20", "S20", "S20"],
            "visit_total": 60,
            "checkout_outcome": "in_play" if rem - 60 >= 2 else "bust",
            "ending_remaining": rem - 60 if rem - 60 >= 2 else rem,
        }
    assert run_eval(json.dumps(const_pred)) == 0, "Constant S20 baseline must fail"

    # 6. Double-Out rule bug: treating Single Bull (SB) in visit_07 as a valid double checkout
    sb_bug = json.loads(json.dumps({"visits": gt_clean}))
    sb_bug["visits"]["visit_07"]["checkout_outcome"] = "valid_checkout"
    sb_bug["visits"]["visit_07"]["ending_remaining"] = 0
    assert run_eval(json.dumps(sb_bug)) == 0, "SB-as-double misconception must fail"

    # 7. Unsorted dart_beds list must fail
    unsorted = json.loads(json.dumps({"visits": gt_clean}))
    unsorted["visits"]["visit_01"]["dart_beds"] = ["T20", "S5", "S5"]
    assert run_eval(json.dumps(unsorted)) == 0, "Unsorted dart_beds must fail"

    # 8. Positive sanity check (exact GT)
    assert run_eval(json.dumps({"visits": gt_clean})) == 1, "Exact GT must pass"
    print("All 7 negative/ablation baselines scored 0 and exact GT scored 1.")


if __name__ == "__main__":
    main()
