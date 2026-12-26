#!/usr/bin/env bash
set -euo pipefail

python3 - << 'PYEOF'
"""Reference visual-physics solver for music-spectrogram-harmonic-bijection-001.

Recovers each spectrogram's linear Hz/pixel scale directly from the left-border
cyan 440.0 Hz (A4) calibration tick, inverts the overtone harmonic comb via a
Harmonic Product Spectrum (HPS) onto chromatic MIDI 40..88, extracts the dark
note-bar occupancy matrix from each shuffled graphical piano-roll score card,
and solves the exact 8! global maximum cosine-similarity bijection.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

WS = Path("/workspace")
MANIFEST = json.loads((WS / "manifest.json").read_text(encoding="utf-8"))

MIDI_MIN = int(MANIFEST["score_card_grid"]["midi_min_bottom"])
MIDI_MAX = int(MANIFEST["score_card_grid"]["midi_max_top"])
N_MIDI = MIDI_MAX - MIDI_MIN + 1
N_COLS = 160
CAL_HZ = float(MANIFEST["spectrogram_calibration"]["calibration_tick_hz"])


def decode_spectrogram(spec_path: Path) -> tuple[np.ndarray, float]:
    """Locate cyan 440 Hz border tick, infer linear f_max, and return luminance + f_max."""
    rgb = np.asarray(Image.open(spec_path).convert("RGB"), dtype=np.uint8)
    h, w, _ = rgb.shape
    cyan_mask = (rgb[:, :60, 0] < 40) & (rgb[:, :60, 1] > 210) & (rgb[:, :60, 2] > 210)
    ys, _ = np.where(cyan_mask)
    if len(ys) < 10:
        raise RuntimeError(f"440 Hz calibration tick not detected in {spec_path}")
    y_440 = float(np.median(ys))
    f_max = CAL_HZ * (h - 1.0) / ((h - 1.0) - y_440)

    # Inpaint left-border tick pixels from adjacent clean spectrogram column before luminance conversion
    rgb_clean = rgb.copy()
    y0 = max(0, int(ys.min()) - 1)
    y1 = min(h, int(ys.max()) + 2)
    rgb_clean[y0:y1, :40] = rgb_clean[y0:y1, 40:41]
    gray = (
        0.299 * rgb_clean[:, :, 0]
        + 0.587 * rgb_clean[:, :, 1]
        + 0.114 * rgb_clean[:, :, 2]
    ).astype(np.float32) / 255.0
    return gray, f_max


def compute_hps_midi_roll(gray: np.ndarray, f_max: float) -> np.ndarray:
    """Invert linear-frequency harmonic combs (1f..5f) into chromatic MIDI 40..88 activation."""
    h, _ = gray.shape
    small = cv2.resize(gray, (N_COLS, h), interpolation=cv2.INTER_AREA)
    # Suppress broadband vertical pluck transients by subtracting per-column spectral median
    clean = np.maximum(0.0, small - np.median(small, axis=0, keepdims=True))

    hps = np.zeros((N_MIDI, N_COLS), dtype=np.float32)
    ys_max = h - 1.0
    weights = [1.0, 1.0, 0.85, 0.65, 0.45]

    for mi in range(N_MIDI):
        midi = MIDI_MIN + mi
        f0 = CAL_HZ * (2.0 ** ((midi - 69.0) / 12.0))
        h_vals = []
        for h_idx, wt in enumerate(weights, start=1):
            fh = f0 * h_idx
            if fh >= f_max * 0.98:
                break
            yi = int(round(ys_max * (1.0 - fh / f_max)))
            y0 = max(0, yi - 1)
            y1 = min(h, yi + 2)
            h_vals.append((wt, clean[y0:y1].max(axis=0)))
        if len(h_vals) >= 2:
            comb = np.zeros(N_COLS, dtype=np.float32)
            wsum = 0.0
            for wt, v in h_vals:
                comb += wt * v
                wsum += wt
            comb /= wsum
            stacked = np.stack([v for _, v in h_vals], axis=0)
            part = np.sort(stacked, axis=0)
            g2 = np.sqrt(np.maximum(0.0, part[-1] * part[-2]))
            hps[mi] = comb * g2
    return hps


def parse_score_card(score_path: Path) -> tuple[np.ndarray, int, int]:
    """Extract binary (N_MIDI, N_COLS) note-bar matrix and pitch extrema from a score PNG."""
    rgb = np.asarray(Image.open(score_path).convert("RGB"), dtype=np.uint8)
    h, _, _ = rgb.shape
    bar_mask = (rgb[:, :, 0] < 90) & (rgb[:, :, 1] < 110) & (rgb[:, :, 2] < 160)
    lane_h = h / float(N_MIDI)
    mat = np.zeros((N_MIDI, N_COLS), dtype=np.float32)
    active_midis: list[int] = []
    for mi in range(N_MIDI):
        m = MIDI_MIN + mi
        y0 = int(round((MIDI_MAX - m) * lane_h)) + 2
        y1 = max(y0 + 1, int(round((MIDI_MAX - m + 1) * lane_h)) - 2)
        band = bar_mask[y0:y1, :].mean(axis=0)
        cols = cv2.resize(band[None, :].astype(np.float32), (N_COLS, 1), interpolation=cv2.INTER_AREA)[0]
        active = (cols > 0.35).astype(np.float32)
        mat[mi] = active
        if active.sum() >= 2:
            active_midis.append(m)
    if not active_midis:
        raise RuntimeError(f"No note bars found in {score_path}")
    return mat, min(active_midis), max(active_midis)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.sum(a * b) / (na * nb))


def main() -> None:
    spec_paths = [WS / p for p in MANIFEST["spectrograms"]]
    score_paths = [WS / p for p in MANIFEST["scores"]]
    spec_ids = [p.stem for p in spec_paths]
    score_ids = [p.stem for p in score_paths]

    spec_rolls = []
    for sp in spec_paths:
        gray, f_max = decode_spectrogram(sp)
        spec_rolls.append(compute_hps_midi_roll(gray, f_max))

    score_rolls = []
    score_bounds = {}
    for sc_id, sc_p in zip(score_ids, score_paths):
        mat, lo, hi = parse_score_card(sc_p)
        score_rolls.append(mat)
        score_bounds[sc_id] = (lo, hi)

    n = len(spec_ids)
    sim_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            sim_mat[i, j] = cosine_sim(spec_rolls[i], score_rolls[j])

    best_perm = None
    best_total = -1e18
    for perm in itertools.permutations(range(n)):
        total = sum(float(sim_mat[i, perm[i]]) for i in range(n))
        if total > best_total:
            best_total = total
            best_perm = perm

    assert best_perm is not None
    out = {"spectrograms": {}}
    for i, sid in enumerate(spec_ids):
        matched_sc = score_ids[best_perm[i]]
        lo, hi = score_bounds[matched_sc]
        out["spectrograms"][sid] = {
            "matched_score_id": matched_sc,
            "highest_midi": int(hi),
            "lowest_midi": int(lo),
        }

    (WS / "answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PYEOF
