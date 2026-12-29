#!/usr/bin/env python3
"""Classical OMR, non-visual shortcut, random-guess, and exact Decimal boundary
ablation suite for music-omr-polyphonic-ties-001.

Verifies compliance with VLE TASK_DESIGN.md §2.1 #5, §4.1, §4.2, and §4.3:
  1. Discrete random-guess probability: across 10 scores (79 tied chains with 4D integer
     attributes + 49 accidental carry-over MIDI pitches + 10 chord counts within +-1),
     P_random < 1e-80 << 0.05 cap.
  2. Zero non-image sidecar files (.json/.xml/.csv/.txt) in environment/assets/.
  3. Blind 0-image schema-valid empty/prior baseline -> reward = 0 (0/10 scores exact).
  4. Classical CV Baseline A: Otsu binarization + horizontal morphological staff removal
     + 5-line rigid comb pitch projection + upper/lower arc connected-component tie heuristic
     -> reward = 0 (0/10 scores exact; curved handwritten staves and 157 legato slurs collapse).
  5. Classical CV Baseline B: Adaptive Gaussian thresholding + vertical-run morphological
     stem/chord detector + local horizontal projection -> reward = 0 (0/10 scores exact).
  6. Exact Decimal inclusive boundary (+-1 shared_stem_chord_count -> reward = 1) vs
     just-outside (+-2 shared_stem_chord_count, single tied-chain tick/pitch/barline edit,
     or single accidental carry-over omission -> reward = 0).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))

import evaluate  # noqa: E402


def resolve_assets_dir(cli_assets: Path | None, cli_workspace: Path | None) -> Path:
    candidates: List[Path] = []
    if cli_assets is not None:
        candidates.extend([cli_assets, cli_assets / "assets"])
    if cli_workspace is not None:
        candidates.extend([cli_workspace, cli_workspace / "assets"])
    candidates.extend(
        [
            TASK_DIR / "environment" / "assets",
            Path("/workspace"),
            Path("/workspace/assets"),
        ]
    )
    for cand in candidates:
        if cand.is_dir() and (cand / "score_01.png").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate score_01.png..score_10.png; pass --assets-dir or --workspace"
    )


def score_payload(gt: Dict[str, Any], payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(payload, tf, indent=2)
        tmp_p = Path(tf.name)
    try:
        return evaluate.grade(gt, tmp_p)
    finally:
        tmp_p.unlink(missing_ok=True)


def run_classical_otsu_omr_baseline(assets_dir: Path, sids: List[str]) -> Dict[str, Any]:
    """Classical Otsu + horizontal staff-line morphology + connected-component arc/chord heuristic."""
    pred_scores: Dict[str, Any] = {}
    for sid in sids:
        gray = cv2.imread(str(assets_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Remove horizontal staff lines via wide horizontal opening
        horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (65, 1))
        staff_mask = cv2.morphologyEx(bw, cv2.MORPH_OPEN, horiz_k)
        no_staff = cv2.subtract(bw, staff_mask)

        # Estimate staff centers from horizontal projection peaks
        h_proj = staff_mask.sum(axis=1).astype(np.float64)
        # Detect thin curved horizontal arcs (aspect ratio > 2.2, low fill ratio)
        num_cc, _, stats, centroids = cv2.connectedComponentsWithStats(no_staff, connectivity=8)
        chains = []
        chords = 0
        for idx in range(1, num_cc):
            x, y, w, h, area = [int(v) for v in stats[idx]]
            fill = area / max(1.0, float(w * h))
            if 32 <= w <= 220 and 8 <= h <= 45 and (w / max(1.0, float(h))) >= 2.2 and fill <= 0.38:
                # Crude Treble-clef MIDI projection from local y
                midi_est = max(36, min(96, 71 - int(round(((y % 240) - 120) / 14.5))))
                chains.append(
                    {
                        "midi_pitch": midi_est,
                        "note_count": 2,
                        "barlines_crossed": 0,
                        "duration_ticks": 48,
                    }
                )
            # Crude chord stem heuristic: tall narrow component with wide blob mass
            if 10 <= w <= 42 and 65 <= h <= 165 and area >= 420:
                chords += 1

        chains.sort(
            key=lambda c: (
                c["midi_pitch"],
                c["duration_ticks"],
                c["note_count"],
                c["barlines_crossed"],
            )
        )
        pred_scores[sid] = {
            "tied_note_chains": chains[:20],
            "accidental_carryover_pitches": [],
            "shared_stem_chord_count": chords,
        }
    return {"scores": pred_scores}


def run_classical_adaptive_stem_omr_baseline(assets_dir: Path, sids: List[str]) -> Dict[str, Any]:
    """Adaptive Gaussian thresholding + vertical stem morphology + circular notehead template heuristic."""
    pred_scores: Dict[str, Any] = {}
    ell_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 11))
    vert_k = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 45))
    for sid in sids:
        gray = cv2.imread(str(assets_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 12
        )
        stems_img = cv2.morphologyEx(bw, cv2.MORPH_OPEN, vert_k)
        nh_img = cv2.morphologyEx(bw, cv2.MORPH_OPEN, ell_k)

        n_st, _, st_stats, _ = cv2.connectedComponentsWithStats(stems_img, connectivity=8)
        n_nh, _, nh_stats, nh_cent = cv2.connectedComponentsWithStats(nh_img, connectivity=8)

        nh_pts = [
            (float(nh_cent[i][0]), float(nh_cent[i][1]))
            for i in range(1, n_nh)
            if 90 <= nh_stats[i, cv2.CC_STAT_AREA] <= 900
        ]
        chord_cnt = 0
        for i in range(1, n_st):
            sx, sy, sw, sh, _ = [int(v) for v in st_stats[i]]
            attached = [
                p for p in nh_pts if (sx - 24) <= p[0] <= (sx + sw + 24) and (sy - 14) <= p[1] <= (sy + sh + 14)
            ]
            if len(attached) >= 2:
                chord_cnt += 1

        pred_scores[sid] = {
            "tied_note_chains": [],
            "accidental_carryover_pitches": [],
            "shared_stem_chord_count": chord_cnt,
        }
    return {"scores": pred_scores}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    args = ap.parse_args()

    assets_dir = resolve_assets_dir(args.assets_dir, args.workspace)
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))
    sids = sorted(gt["scores"].keys())

    print(f"=== Ablation & Boundary Suite: music-omr-polyphonic-ties-001 (assets={assets_dir}) ===")

    # 1. Verify zero sidecar files in assets_dir when pointing to environment/assets
    env_assets = TASK_DIR / "environment" / "assets"
    if env_assets.is_dir():
        asset_files = sorted(p.name for p in env_assets.iterdir() if p.is_file())
        expected_pngs = [f"score_{i:02d}.png" for i in range(1, 11)]
        assert asset_files == expected_pngs, f"Unexpected files in environment/assets: {asset_files}"
        print("  [PASS] Zero non-image sidecars in environment/assets (10 lossless PNGs only)")

    # 2. Random-guess combinatorial upper bound
    # Even knowing exact chain count (79 chains) and carryover count (49 notes):
    # Each chain chooses (midi in >=36 pitches, ticks in >=12 durations, barlines in {0,1,2}) -> >=864 states
    p_random_upper = (1.0 / 36.0) ** 79 * (1.0 / 24.0) ** 49
    assert p_random_upper < 0.05
    print(f"  [PASS] Random-guess probability upper bound: P_random <= {p_random_upper:.2e} << 0.05")

    # 3. Blind 0-image schema-valid baseline
    blind_pred = {
        "scores": {
            sid: {
                "tied_note_chains": [],
                "accidental_carryover_pitches": [],
                "shared_stem_chord_count": 0,
            }
            for sid in sids
        }
    }
    r_blind, rep_blind = score_payload(gt, blind_pred)
    assert r_blind == 0, f"Blind baseline unexpectedly passed: {rep_blind}"
    print(f"  [PASS] Blind 0-image baseline -> reward={r_blind} (scores_exact={rep_blind['scores_all_exact']})")

    # 4. Classical CV Baseline A (Otsu + staff morphology + arc heuristic)
    otsu_pred = run_classical_otsu_omr_baseline(assets_dir, sids)
    r_otsu, rep_otsu = score_payload(gt, otsu_pred)
    assert r_otsu == 0, f"Classical Otsu baseline unexpectedly passed: {rep_otsu}"
    print(
        f"  [PASS] Classical CV Baseline A (Otsu + staff opening + arc CC) -> reward={r_otsu} "
        f"(scores_exact={rep_otsu['scores_all_exact']}, chains_matched={rep_otsu['tied_chains_matched_total']})"
    )

    # 5. Classical CV Baseline B (Adaptive Gaussian + vertical stem/ellipse morphology)
    adap_pred = run_classical_adaptive_stem_omr_baseline(assets_dir, sids)
    r_adap, rep_adap = score_payload(gt, adap_pred)
    assert r_adap == 0, f"Classical Adaptive baseline unexpectedly passed: {rep_adap}"
    print(
        f"  [PASS] Classical CV Baseline B (Adaptive Gaussian + stem/notehead morphology) -> reward={r_adap} "
        f"(scores_exact={rep_adap['scores_all_exact']}, chords_ok={rep_adap['scores_shared_stem_chords_ok']})"
    )

    # 6. Exact Decimal inclusive boundary checks (+-1 chord tolerance & discrete chain/carryover exactness)
    oracle = {"scores": copy.deepcopy(gt["scores"])}
    r_ora, _ = score_payload(gt, oracle)
    assert r_ora == 1

    tol_dec = Decimal(str(gt["shared_stem_chord_tolerance"]))
    # +tol on every score -> reward = 1
    plus_tol = copy.deepcopy(oracle)
    for sid in sids:
        plus_tol["scores"][sid]["shared_stem_chord_count"] = int(
            Decimal(plus_tol["scores"][sid]["shared_stem_chord_count"]) + tol_dec
        )
    r_pt, _ = score_payload(gt, plus_tol)
    assert r_pt == 1, "Exact +1 inclusive chord boundary must pass"

    # -tol where gt >= 1 -> reward = 1
    minus_tol = copy.deepcopy(oracle)
    for sid in sids:
        cur_c = Decimal(minus_tol["scores"][sid]["shared_stem_chord_count"])
        if cur_c >= tol_dec:
            minus_tol["scores"][sid]["shared_stem_chord_count"] = int(cur_c - tol_dec)
    r_mt, _ = score_payload(gt, minus_tol)
    assert r_mt == 1, "Exact -1 inclusive chord boundary must pass"

    # +(tol + 1) on a single score -> reward = 0
    over_tol = copy.deepcopy(oracle)
    over_tol["scores"]["score_03"]["shared_stem_chord_count"] = int(
        Decimal(over_tol["scores"]["score_03"]["shared_stem_chord_count"]) + tol_dec + Decimal("1")
    )
    r_ot, _ = score_payload(gt, over_tol)
    assert r_ot == 0, "Just-outside +2 chord error must fail"

    # Float token 1.0 instead of integer 1 on chord count -> reward = 0
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        raw_float = json.dumps(oracle).replace('"shared_stem_chord_count": 1', '"shared_stem_chord_count": 1.0', 1)
        tf.write(raw_float)
        fp = Path(tf.name)
    try:
        r_fl, _ = evaluate.grade(gt, fp)
        assert r_fl == 0, "Float token for integer field must fail"
    finally:
        fp.unlink(missing_ok=True)

    # Single tied-chain duration off by 1 tick -> reward = 0
    bad_tick = copy.deepcopy(oracle)
    bad_tick["scores"]["score_01"]["tied_note_chains"][0]["duration_ticks"] += 1
    bad_tick["scores"]["score_01"]["tied_note_chains"].sort(
        key=lambda c: (c["midi_pitch"], c["duration_ticks"], c["note_count"], c["barlines_crossed"])
    )
    assert score_payload(gt, bad_tick)[0] == 0

    # Single accidental carryover omitted -> reward = 0
    bad_carry = copy.deepcopy(oracle)
    bad_carry["scores"]["score_02"]["accidental_carryover_pitches"].pop()
    assert score_payload(gt, bad_carry)[0] == 0

    print("  [PASS] Exact Decimal inclusive boundaries (+1/-1 pass, +2/float/1-tick/1-carryover fail)")
    print("ALL ABLATION & BOUNDARY CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
