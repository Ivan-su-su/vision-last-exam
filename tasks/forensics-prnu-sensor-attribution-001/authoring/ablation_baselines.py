#!/usr/bin/env python3
"""Anti-shortcut & negative-baseline ablation suite for forensics-prnu-sensor-attribution-001."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image

TASK_DIR = Path(__file__).resolve().parents[1]
EVAL_PY = TASK_DIR / "tests" / "evaluate.py"
GT_PATH = TASK_DIR / "tests" / "gt.json"
ASSETS_DIR = TASK_DIR / "environment" / "assets"


def run_eval(payload: str | None) -> tuple[int, dict]:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pred_p = td_p / "answer.json"
        if payload is not None:
            pred_p.write_text(payload, encoding="utf-8")
        log_d = td_p / "logs"
        env = dict(os.environ)
        env["VLE_GT_PATH"] = str(GT_PATH)
        env["VLE_PRED_PATH"] = str(pred_p)
        env["VLE_LOG_DIR"] = str(log_d)
        subprocess.run([sys.executable, str(EVAL_PY)], check=True, env=env)
        reward = int((log_d / "reward.txt").read_text(encoding="utf-8").strip())
        report = json.loads((log_d / "report.json").read_text(encoding="utf-8"))
        return reward, report


def hist_vec(p: Path) -> list[float]:
    h = Image.open(p).convert("L").histogram()
    # Bin 256 -> 16 bins
    v = [float(sum(h[i * 16 : (i + 1) * 16])) for i in range(16)]
    n = math.sqrt(sum(x * x for x in v)) + 1e-8
    return [x / n for x in v]


def lowres_vec(im: Image.Image) -> list[float]:
    raw = [float(x) for x in im.resize((32, 32), Image.BILINEAR).get_flattened_data()]
    m = sum(raw) / len(raw)
    c = [x - m for x in raw]
    n = math.sqrt(sum(x * x for x in c)) + 1e-8
    return [x / n for x in c]


def main() -> None:
    manifest = json.loads((ASSETS_DIR / "manifest.json").read_text(encoding="utf-8"))
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    ev_ids = sorted(gt["evidence"].keys())
    sids = sorted(manifest["gallery"].keys())

    # 1. Missing answer.json
    r, _ = run_eval(None)
    assert r == 0

    # 2. Malformed JSON
    r, _ = run_eval("{bad json")
    assert r == 0

    # 3. Duplicate key rejection
    dup = '{"evidence": {"ev_01": {"sensor_id": "sensor_A", "rotation_deg": 0}, "ev_01": {"sensor_id": "sensor_C", "rotation_deg": 90}}}'
    r, _ = run_eval(dup)
    assert r == 0

    # 4. Bool masquerading as int (False for 0!)
    gt_bool = json.loads(json.dumps(gt))
    gt_bool["evidence"]["ev_04"]["rotation_deg"] = False
    r, _ = run_eval(json.dumps(gt_bool))
    assert r == 0

    # 5. Constant guess (sensor_A, 0 deg)
    r, _ = run_eval(json.dumps({"evidence": {e: {"sensor_id": "sensor_A", "rotation_deg": 0} for e in ev_ids}}))
    assert r == 0

    # 6. Oracle sensors + 0-deg rotation-blind guess
    gt_r0 = {"evidence": {e: {"sensor_id": gt["evidence"][e]["sensor_id"], "rotation_deg": 0} for e in ev_ids}}
    r, rep_r0 = run_eval(json.dumps(gt_r0))
    assert r == 0, f"Rotation-blind baseline must fail: {rep_r0}"

    # 7. Intensity-histogram nearest-neighbor baseline (ignores PRNU noise residual)
    gal_hists = {}
    for sid, rels in manifest["gallery"].items():
        hs = [hist_vec(ASSETS_DIR / rel) for rel in rels]
        avg = [sum(col) / len(hs) for col in zip(*hs)]
        n = math.sqrt(sum(x * x for x in avg)) + 1e-8
        gal_hists[sid] = [x / n for x in avg]
    pred_hist = {"evidence": {}}
    for rel in manifest["evidence"]:
        eid = Path(rel).stem
        vh = hist_vec(ASSETS_DIR / rel)
        best_s = max(sids, key=lambda s: sum(a * b for a, b in zip(vh, gal_hists[s])))
        pred_hist["evidence"][eid] = {"sensor_id": best_s, "rotation_deg": 0}
    r, rep_hist = run_eval(json.dumps(pred_hist))
    assert r == 0, f"Histogram baseline must fail: {rep_hist}"

    # 8. Low-frequency raw-pixel cosine similarity across all 5 sensors x 4 rotations (no PRNU!)
    gal_pix = {}
    for sid, rels in manifest["gallery"].items():
        vs = [lowres_vec(Image.open(ASSETS_DIR / rel).convert("L")) for rel in rels]
        avg = [sum(col) / len(vs) for col in zip(*vs)]
        n = math.sqrt(sum(x * x for x in avg)) + 1e-8
        gal_pix[sid] = [x / n for x in avg]
    pred_pix = {"evidence": {}}
    for rel in manifest["evidence"]:
        eid = Path(rel).stem
        im = Image.open(ASSETS_DIR / rel).convert("L")
        best_sc, best_s, best_r = -1e9, sids[0], 0
        for rot in (0, 90, 180, 270):
            v = lowres_vec(im.rotate(rot, expand=False))
            for sid in sids:
                sc = sum(a * b for a, b in zip(v, gal_pix[sid]))
                if sc > best_sc:
                    best_sc, best_s, best_r = sc, sid, rot
        pred_pix["evidence"][eid] = {"sensor_id": best_s, "rotation_deg": best_r}
    r, rep_pix = run_eval(json.dumps(pred_pix))
    assert r == 0, f"Raw-pixel scene-matching baseline must fail: {rep_pix}"

    print(
        f"ALL 8 NEGATIVE/SHORTCUT BASELINES SCORED 0 "
        f"(hist_sensor_hits={rep_hist['sensor_exact_hits']}/10, "
        f"raw_pix_joint_hits={rep_pix['joint_exact_hits']}/10, "
        f"rot0_joint_hits={rep_r0['joint_exact_hits']}/10)."
    )


if __name__ == "__main__":
    main()
