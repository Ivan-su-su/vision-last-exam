#!/usr/bin/env python3
"""Anti-shortcut & negative-baseline ablation suite for art-sculpture-turntable-epipolar-001."""
from __future__ import annotations

import itertools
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


def img_vec(p: Path) -> list[float]:
    im = Image.open(p).convert("RGB").resize((48, 36), Image.BILINEAR)
    raw = [float(c) for rgb in im.get_flattened_data() for c in rgb]
    m = sum(raw) / len(raw)
    centered = [x - m for x in raw]
    norm = math.sqrt(sum(x * x for x in centered)) + 1e-8
    return [x / norm for x in centered]


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_order = gt["ordered_views"]
    alpha = [f"view_{chr(ord('A') + i)}" for i in range(8)]

    # 1. Missing answer.json
    r, _ = run_eval(None)
    assert r == 0

    # 2. Malformed JSON
    r, _ = run_eval("{bad json")
    assert r == 0

    # 3. Duplicate key rejection
    dup = '{"ordered_views": ["view_A","view_B","view_C","view_D","view_E","view_F","view_G","view_H"], "ordered_views": [], "normalized_progress": {}}'
    r, _ = run_eval(dup)
    assert r == 0

    # 4. Bool masquerading as float
    gt_bool = json.loads(json.dumps(gt))
    gt_bool["normalized_progress"]["view_A"] = True
    r, _ = run_eval(json.dumps(gt_bool))
    assert r == 0

    # 5. Alphabetical order + uniform spacing
    r, _ = run_eval(json.dumps({
        "ordered_views": alpha,
        "normalized_progress": {v: round((i + 1) / 9.0, 4) for i, v in enumerate(alpha)},
    }))
    assert r == 0

    # 6. Reversed true order + reversed progress
    rev = list(reversed(gt_order))
    r, _ = run_eval(json.dumps({
        "ordered_views": rev,
        "normalized_progress": {v: round(1.0 - gt["normalized_progress"][v], 4) for v in rev},
    }))
    assert r == 0

    # 7. Oracle order + uniform k/9 spacing (must fail due to irregular orbital step!)
    r, rep_unif = run_eval(json.dumps({
        "ordered_views": gt_order,
        "normalized_progress": {v: round((i + 1) / 9.0, 4) for i, v in enumerate(gt_order)},
    }))
    assert r == 0, f"Uniform progress with oracle order must fail: {rep_unif}"

    # 8. Pixel-L2 TSP order + pixel-L2 step distance integration (no 3D epipolar geometry!)
    paths = [ASSETS_DIR / "anchor_start.jpg"] + [ASSETS_DIR / "views" / f"{v}.jpg" for v in alpha] + [ASSETS_DIR / "anchor_end.jpg"]
    vecs = [img_vec(p) for p in paths]
    dist = [[math.sqrt(sum((a - b) ** 2 for a, b in zip(vecs[i], vecs[j]))) for j in range(10)] for i in range(10)]
    best_p, best_d = None, 1e18
    for p in itertools.permutations(range(1, 9)):
        path = (0,) + p + (9,)
        d = sum(dist[path[k]][path[k + 1]] for k in range(9))
        if d < best_d:
            best_d = d
            best_p = p
    assert best_p is not None
    full_p = (0,) + best_p + (9,)
    steps = [dist[full_p[k]][full_p[k + 1]] for k in range(9)]
    tot = sum(steps)
    acc = 0.0
    pix_order = [alpha[idx - 1] for idx in best_p]
    pix_prog = {}
    for k, vid in enumerate(pix_order):
        acc += steps[k]
        pix_prog[vid] = round(acc / tot, 4)
    r, rep_pix = run_eval(json.dumps({"ordered_views": pix_order, "normalized_progress": pix_prog}))
    assert r == 0, f"Pixel-L2 TSP baseline must fail: {rep_pix}"

    print(
        f"ALL 8 NEGATIVE/SHORTCUT BASELINES SCORED 0 "
        f"(oracle_order+uniform_max_err={rep_unif['max_progress_abs_error']:.4f}, "
        f"pixel_l2_tsp_max_err={rep_pix['max_progress_abs_error']:.4f})."
    )


if __name__ == "__main__":
    main()
