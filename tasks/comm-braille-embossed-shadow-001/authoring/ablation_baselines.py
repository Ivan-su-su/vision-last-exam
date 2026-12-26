#!/usr/bin/env python3
"""Anti-shortcut & negative-baseline ablation suite for comm-braille-embossed-shadow-001."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageFilter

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


def naive_raw_intensity_baseline() -> dict:
    """Naive dark-dot thresholding on raw blurred paper grayscale (no grazing-light dipole or skew)."""
    manifest = json.loads((ASSETS_DIR / "manifest.json").read_text(encoding="utf-8"))
    out = {"plates": {}}
    for item in manifest["plates"]:
        pid = item["plate_id"]
        im = Image.open(ASSETS_DIR / item["image_path"]).convert("L")
        blur = im.filter(ImageFilter.GaussianBlur(radius=4))
        w, h = im.size
        a = list(im.get_flattened_data())
        b = list(blur.get_flattened_data())
        # Count dark local pixels (threshold -12) and estimate crude dots/cells
        dark = sum(1 for x, y in zip(a, b) if (x - y) < -12)
        est_dots = max(1, dark // 12)
        est_cells = max(1, est_dots // 3)
        out["plates"][pid] = {
            "decoded_text": "e" * est_cells,
            "cell_count": est_cells,
            "raised_dot_count": est_dots,
        }
    return out


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    pids = sorted(gt["plates"].keys())

    # 1. Missing answer.json
    r, _ = run_eval(None)
    assert r == 0

    # 2. Malformed JSON
    r, _ = run_eval("{bad json")
    assert r == 0

    # 3. Duplicate key rejection
    dup = '{"plates": {"plate_01": {"decoded_text": "a", "cell_count": 1, "raised_dot_count": 1}, "plate_01": {"decoded_text": "b", "cell_count": 1, "raised_dot_count": 2}}}'
    r, _ = run_eval(dup)
    assert r == 0

    # 4. Bool masquerading as int
    gt_bool = json.loads(json.dumps(gt))
    gt_bool["plates"]["plate_01"]["cell_count"] = True
    r, _ = run_eval(json.dumps(gt_bool))
    assert r == 0

    # 5. Constant placeholder guess
    const_pred = {"plates": {pid: {"decoded_text": "hello world", "cell_count": 13, "raised_dot_count": 39} for pid in pids}}
    r, _ = run_eval(json.dumps(const_pred))
    assert r == 0

    # 6. Raw intensity thresholding baseline (no dipole or deskew)
    r, rep_raw = run_eval(json.dumps(naive_raw_intensity_baseline()))
    assert r == 0, f"Raw intensity baseline must fail: {rep_raw}"

    # 7. Exact counts + 2-character-corrupted text on one plate (tests strict per-plate edit <= 1)
    gt_ed2 = json.loads(json.dumps(gt))
    gt_ed2["plates"]["plate_01"]["decoded_text"] = "there happxxx."
    r, _ = run_eval(json.dumps(gt_ed2))
    assert r == 0

    # 8. Exact text + off-by-1 cell_count (tests strict 6/6 exact cell_count)
    gt_c = json.loads(json.dumps(gt))
    gt_c["plates"]["plate_02"]["cell_count"] += 1
    r, _ = run_eval(json.dumps(gt_c))
    assert r == 0

    # 9. Exact text/cells + off-by-3 raised_dot_count (tests strict +-2 dot tolerance)
    gt_d = json.loads(json.dumps(gt))
    gt_d["plates"]["plate_03"]["raised_dot_count"] += 3
    r, _ = run_eval(json.dumps(gt_d))
    assert r == 0

    print(f"ALL 9 NEGATIVE/SHORTCUT BASELINES SCORED 0 (raw_intensity_cer={rep_raw['cer']:.4f}).")


if __name__ == "__main__":
    main()
