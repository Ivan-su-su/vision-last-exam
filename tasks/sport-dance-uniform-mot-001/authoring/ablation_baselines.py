#!/usr/bin/env python3
"""Ablation & adversarial negative baselines for sport-dance-uniform-mot-001."""
from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parent.parent
EVAL_SCRIPT = TASK_DIR / "tests" / "evaluate.py"
GT_PATH = TASK_DIR / "tests" / "gt.json"
MANIFEST_PATH = TASK_DIR / "environment" / "assets" / "formations.json"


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
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # 1. Missing answer file
    assert run_eval(None) == 0, "Missing file must fail"
    # 2. Malformed JSON
    assert run_eval("{invalid json") == 0, "Malformed JSON must fail"

    gt_clean = {
        cid: {
            "identity_mapping": g["identity_mapping"],
            "end_left_to_right_order": g["end_left_to_right_order"],
        }
        for cid, g in gt["clips"].items()
    }
    # 3. Duplicate key smuggling
    dup = '{"clips": ' + json.dumps(gt_clean) + ', "clips": ' + json.dumps(gt_clean) + "}"
    assert run_eval(dup) == 0, "Duplicate key must fail"

    # 4. Non-bijective mapping (two athletes mapped to same B box)
    non_bij = json.loads(json.dumps({"clips": gt_clean}))
    non_bij["clips"]["formation_01"]["identity_mapping"]["A2"] = non_bij["clips"]["formation_01"]["identity_mapping"]["A1"]
    assert run_eval(json.dumps(non_bij)) == 0, "Non-bijective mapping must fail"

    # 5. Naive identity-order baseline (assumes left-to-right order never changes!)
    no_cross = {"clips": {}}
    for c in manifest["clips"]:
        a_keys = sorted(c["start_athletes"].keys(), key=lambda s: int(s[1:]))
        b_lr = sorted(c["end_boxes"].keys(), key=lambda b: c["end_boxes"][b][0] + 0.5 * c["end_boxes"][b][2])
        no_cross["clips"][c["clip_id"]] = {
            "identity_mapping": {a_keys[i]: b_lr[i] for i in range(len(a_keys))},
            "end_left_to_right_order": a_keys,
        }
    assert run_eval(json.dumps(no_cross)) == 0, "No-crossover left-to-right baseline must fail"

    # 6. Nearest-Euclidean frame0->frame_end k! endpoint baseline (JSON-only shortcut attempt!)
    near_pred = {"clips": {}}
    for c in manifest["clips"]:
        a_keys = sorted(c["start_athletes"].keys(), key=lambda s: int(s[1:]))
        b_keys = sorted(c["end_boxes"].keys(), key=lambda s: int(s[1:]))
        c0 = [(c["start_athletes"][a][0] + 0.5 * c["start_athletes"][a][2], c["start_athletes"][a][1] + 0.5 * c["start_athletes"][a][3]) for a in a_keys]
        c1 = [(c["end_boxes"][b][0] + 0.5 * c["end_boxes"][b][2], c["end_boxes"][b][1] + 0.5 * c["end_boxes"][b][3]) for b in b_keys]
        k = len(a_keys)
        best_p = min(itertools.permutations(range(k)), key=lambda p: sum(math.hypot(c0[i][0] - c1[p[i]][0], c0[i][1] - c1[p[i]][1]) for i in range(k)))
        imap = {a_keys[i]: b_keys[best_p[i]] for i in range(k)}
        eord = sorted(a_keys, key=lambda a: c["end_boxes"][imap[a]][0] + 0.5 * c["end_boxes"][imap[a]][2])
        near_pred["clips"][c["clip_id"]] = {"identity_mapping": imap, "end_left_to_right_order": eord}
    assert run_eval(json.dumps(near_pred)) == 0, "JSON-only nearest-endpoint baseline must fail"

    # 7. Exact GT sanity check
    assert run_eval(json.dumps({"clips": gt_clean})) == 1, "Exact GT must pass"
    print("All 6 negative/ablation baselines scored 0 and exact GT scored 1.")


if __name__ == "__main__":
    main()
