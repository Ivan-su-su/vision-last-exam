#!/usr/bin/env python3
"""Ablation & adversarial negative baselines for game-robot-jigsaw-sync-001."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
EVAL_SCRIPT = TASK_DIR / "tests" / "evaluate.py"
GT_PATH = TASK_DIR / "tests" / "gt.json"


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
    gt_clean = {
        wid: {"matched_head_id": g["matched_head_id"], "start_frame": g["start_frame"]}
        for wid, g in gt["matches"].items()
    }
    wids = sorted(gt_clean.keys())

    # 1. Missing file
    assert run_eval(None) == 0, "Missing file must fail"
    # 2. Malformed JSON
    assert run_eval("{bad json") == 0, "Malformed JSON must fail"
    # 3. Duplicate key
    dup = '{"matches": ' + json.dumps(gt_clean) + ', "matches": ' + json.dumps(gt_clean) + "}"
    assert run_eval(dup) == 0, "Duplicate key must fail"
    # 4. Bool masquerading as int
    bf = json.loads(json.dumps({"matches": gt_clean}))
    bf["matches"]["wrist_A"]["start_frame"] = True
    assert run_eval(json.dumps(bf)) == 0, "Bool as int must fail"
    # 5. Identity ordering A->head_01..F->head_06 with midpoint lag=45
    ident = {
        "matches": {
            wids[i]: {"matched_head_id": f"head_0{i+1}", "start_frame": 45}
            for i in range(6)
        }
    }
    assert run_eval(json.dumps(ident)) == 0, "Identity order + constant lag baseline must fail"
    # 6. Correct bijection but constant midpoint start_frame=45
    const_lag = {
        "matches": {
            wid: {"matched_head_id": g["matched_head_id"], "start_frame": 45}
            for wid, g in gt_clean.items()
        }
    }
    assert run_eval(json.dumps(const_lag)) == 0, "Constant start_frame baseline must fail"
    # 7. Just outside tolerance (+5 frames on one clip)
    out_tol = json.loads(json.dumps({"matches": gt_clean}))
    out_tol["matches"]["wrist_A"]["start_frame"] += 5
    assert run_eval(json.dumps(out_tol)) == 0, "Out-of-tolerance (+5 frames) must fail"
    # 8. Exact GT sanity check
    assert run_eval(json.dumps({"matches": gt_clean})) == 1, "Exact GT must pass"
    print("All 7 negative/ablation baselines scored 0 and exact GT scored 1.")


if __name__ == "__main__":
    main()
