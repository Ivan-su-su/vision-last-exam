#!/usr/bin/env python3
"""Anti-shortcut & negative-baseline ablation suite for music-spectrogram-harmonic-bijection-001."""
from __future__ import annotations

import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image

TASK_DIR = Path(__file__).resolve().parents[1]
EVAL_PY = TASK_DIR / "tests" / "evaluate.py"
GT_PATH = TASK_DIR / "tests" / "gt.json"
ASSETS_DIR = TASK_DIR / "environment" / "assets"

MIDI_MIN, MIDI_MAX = 40, 88
N_MIDI = MIDI_MAX - MIDI_MIN + 1
N_COLS = 80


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


def cos_sim_vec(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def best_perm(sim: list[list[float]]) -> list[int]:
    n = len(sim)
    best_p: tuple[int, ...] | None = None
    best_s = -1e18
    for p in itertools.permutations(range(n)):
        s = sum(sim[i][p[i]] for i in range(n))
        if s > best_s:
            best_s = s
            best_p = p
    assert best_p is not None
    return list(best_p)


def parse_score(p: Path) -> tuple[list[float], list[float], int, int]:
    im = Image.open(p).convert("RGB")
    w, h = im.size
    # Downsample width to N_COLS horizontally while keeping full height
    px = im.resize((N_COLS, h), Image.BILINEAR)
    data = list(px.getdata())
    lane_h = h / float(N_MIDI)
    flat_mat: list[float] = []
    col_act = [0.0] * N_COLS
    active_midis: list[int] = []
    for mi in range(N_MIDI):
        m = MIDI_MIN + mi
        y0 = int(round((MIDI_MAX - m) * lane_h)) + 2
        y1 = max(y0 + 1, int(round((MIDI_MAX - m + 1) * lane_h)) - 2)
        row_cnt = 0
        for c in range(N_COLS):
            hits = 0
            for y in range(y0, y1):
                r, g, b = data[y * N_COLS + c]
                if r < 115 and g < 135 and b < 175:
                    hits += 1
            val = 1.0 if hits > 0.35 * (y1 - y0) else 0.0
            flat_mat.append(val)
            if val > 0.5:
                col_act[c] = 1.0
                row_cnt += 1
        if row_cnt >= 1:
            active_midis.append(m)
    return flat_mat, col_act, min(active_midis), max(active_midis)


def main() -> None:
    spec_ids = [f"spec_{i:02d}" for i in range(1, 9)]
    score_ids = [f"score_{chr(ord('A') + i)}" for i in range(8)]

    scores = [parse_score(ASSETS_DIR / "scores" / f"{sc}.png") for sc in score_ids]
    spec_imgs = [Image.open(ASSETS_DIR / "spectrograms" / f"{sid}.png").convert("L") for sid in spec_ids]

    # 1. Missing answer.json
    r, _ = run_eval(None)
    assert r == 0

    # 2. Malformed JSON
    r, _ = run_eval("{bad json")
    assert r == 0

    # 3. Duplicate key rejection
    dup = '{"spectrograms": {"spec_01": {"matched_score_id": "score_A", "highest_midi": 70, "lowest_midi": 60}, "spec_01": {"matched_score_id": "score_E", "highest_midi": 66, "lowest_midi": 59}}}'
    r, _ = run_eval(dup)
    assert r == 0

    # 4. Identity alphabetical baseline (spec_01 -> score_A, ...)
    ident = {"spectrograms": {}}
    for sid, sc, (_, _, lo, hi) in zip(spec_ids, score_ids, scores):
        ident["spectrograms"][sid] = {"matched_score_id": sc, "highest_midi": hi, "lowest_midi": lo}
    r, _ = run_eval(json.dumps(ident))
    assert r == 0

    # 5. Bool masquerading as int on GT payload
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_bool = json.loads(json.dumps(gt))
    gt_bool["spectrograms"]["spec_01"]["highest_midi"] = True
    r, _ = run_eval(json.dumps(gt_bool))
    assert r == 0

    # 6. 1D Rhythm-Only envelope baseline
    S_rhy = [[0.0] * 8 for _ in range(8)]
    for i, im in enumerate(spec_imgs):
        v1 = [float(x) for x in im.resize((N_COLS, 1), Image.BILINEAR).getdata()]
        m1 = sum(v1) / len(v1)
        v1 = [x - m1 for x in v1]
        for j, (_, v2, _, _) in enumerate(scores):
            m2 = sum(v2) / len(v2)
            S_rhy[i][j] = cos_sim_vec(v1, [x - m2 for x in v2])
    p_rhy = best_perm(S_rhy)
    pred_rhy = {"spectrograms": {
        spec_ids[i]: {"matched_score_id": score_ids[p_rhy[i]], "highest_midi": scores[p_rhy[i]][3], "lowest_midi": scores[p_rhy[i]][2]}
        for i in range(8)
    }}
    r, rep_rhy = run_eval(json.dumps(pred_rhy))
    assert r == 0, f"1D rhythm-only baseline must fail: {rep_rhy}"

    # 7. Raw 2D image template NCC baseline
    S_2d = [[0.0] * 8 for _ in range(8)]
    for i, im in enumerate(spec_imgs):
        v1 = [float(x) for x in im.resize((N_COLS, N_MIDI), Image.BILINEAR).getdata()]
        m1 = sum(v1) / len(v1)
        v1 = [x - m1 for x in v1]
        for j, (v2, _, _, _) in enumerate(scores):
            m2 = sum(v2) / len(v2)
            S_2d[i][j] = cos_sim_vec(v1, [x - m2 for x in v2])
    p_2d = best_perm(S_2d)
    pred_2d = {"spectrograms": {
        spec_ids[i]: {"matched_score_id": score_ids[p_2d[i]], "highest_midi": scores[p_2d[i]][3], "lowest_midi": scores[p_2d[i]][2]}
        for i in range(8)
    }}
    r, rep_2d = run_eval(json.dumps(pred_2d))
    assert r == 0, f"Raw 2D NCC baseline must fail: {rep_2d}"

    # 8. Fixed-scale HPS baseline (ignores cyan 440 Hz calibration tick, assumes F_max = 2400 Hz)
    S_fix = [[0.0] * 8 for _ in range(8)]
    for i, im in enumerate(spec_imgs):
        h = im.height
        sm = im.resize((N_COLS, h), Image.BILINEAR)
        raw = list(sm.getdata())
        # Per-column median subtraction
        grid = [[raw[y * N_COLS + c] / 255.0 for c in range(N_COLS)] for y in range(h)]
        meds = [statistics.median(grid[y][c] for y in range(h)) for c in range(N_COLS)]
        clean = [[max(0.0, grid[y][c] - meds[c]) for c in range(N_COLS)] for y in range(h)]
        hps_flat: list[float] = []
        weights = [1.0, 1.0, 0.85, 0.65, 0.45]
        for mi in range(N_MIDI):
            f0 = 440.0 * (2.0 ** ((MIDI_MIN + mi - 69.0) / 12.0))
            ys = []
            for hk, wt in enumerate(weights, start=1):
                fh = f0 * hk
                if fh >= 2400.0 * 0.98:
                    break
                yi = int(round((h - 1.0) * (1.0 - fh / 2400.0)))
                ys.append((wt, max(0, yi - 1), min(h, yi + 2)))
            for c in range(N_COLS):
                if len(ys) < 2:
                    hps_flat.append(0.0)
                    continue
                vals = []
                comb = 0.0
                wsum = 0.0
                for wt, y0, y1 in ys:
                    mv = max(clean[y][c] for y in range(y0, y1))
                    vals.append(mv)
                    comb += wt * mv
                    wsum += wt
                vals.sort()
                hps_flat.append((comb / wsum) * math.sqrt(vals[-1] * vals[-2]))
        for j, (v2, _, _, _) in enumerate(scores):
            S_fix[i][j] = cos_sim_vec(hps_flat, v2)
    p_fix = best_perm(S_fix)
    pred_fix = {"spectrograms": {
        spec_ids[i]: {"matched_score_id": score_ids[p_fix[i]], "highest_midi": scores[p_fix[i]][3], "lowest_midi": scores[p_fix[i]][2]}
        for i in range(8)
    }}
    r, rep_fix = run_eval(json.dumps(pred_fix))
    assert r == 0, f"Fixed F_max HPS baseline must fail: {rep_fix}"

    print(
        f"ALL 8 NEGATIVE/SHORTCUT BASELINES SCORED 0 "
        f"(rhythm_hits={rep_rhy['exact_matches']}/8, raw2d_hits={rep_2d['exact_matches']}/8, fixed_fmax_hits={rep_fix['exact_matches']}/8)."
    )


if __name__ == "__main__":
    main()
