#!/usr/bin/env python3
"""Ablation & adversarial negative baselines for music-av-instrument-onset-sync-001."""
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
        cid: {"sync_regime": g["sync_regime"], "audio_offset_ms": g["audio_offset_ms"]}
        for cid, g in gt["clips"].items()
    }

    # 1. Missing answer file
    assert run_eval(None) == 0, "Missing file must fail"
    # 2. Malformed JSON
    assert run_eval("{bad json") == 0, "Malformed JSON must fail"
    # 3. Duplicate JSON key
    dup = '{"clips": ' + json.dumps(gt_clean) + ', "clips": ' + json.dumps(gt_clean) + "}"
    assert run_eval(dup) == 0, "Duplicate key must fail"
    # 4. Bool masquerading as float
    bf = json.loads(json.dumps({"clips": gt_clean}))
    bf["clips"]["perf_03"]["audio_offset_ms"] = False
    assert run_eval(json.dumps(bf)) == 0, "Bool as float must fail"
    # 5. All-synchronized (0 ms) naive baseline
    all_sync = {"clips": {cid: {"sync_regime": "synchronized", "audio_offset_ms": 0.0} for cid in gt_clean}}
    assert run_eval(json.dumps(all_sync)) == 0, "All-synchronized baseline must fail"
    # 6. Sign-inverted baseline (swaps audio_leads <-> audio_lags and negates offset!)
    inv = {"clips": {}}
    for cid, g in gt_clean.items():
        neg = -g["audio_offset_ms"]
        reg = "audio_lags" if g["sync_regime"] == "audio_leads" else ("audio_leads" if g["sync_regime"] == "audio_lags" else "synchronized")
        inv["clips"][cid] = {"sync_regime": reg, "audio_offset_ms": neg}
    assert run_eval(json.dumps(inv)) == 0, "Sign-inverted baseline must fail"
    # 7. Just outside tolerance (+65.01 ms on one clip -> must fail BEFORE rounding!)
    out_tol = json.loads(json.dumps({"clips": gt_clean}))
    out_tol["clips"]["perf_01"]["audio_offset_ms"] += 65.01
    assert run_eval(json.dumps(out_tol)) == 0, "Out-of-tolerance (+65.01 ms) must fail"
    # 8. Exact GT sanity check
    assert run_eval(json.dumps({"clips": gt_clean})) == 1, "Exact GT must pass"
    print("All 7 negative/ablation baselines scored 0 and exact GT scored 1.")


if __name__ == "__main__":
    main()
