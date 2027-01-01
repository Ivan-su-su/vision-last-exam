#!/usr/bin/env python3
"""Independent Second Pure-Pixel Centerline Estimator & Perturbation/Blank-Image Audit.

Implements a genuinely independent pixel-only schematic netlist & centerline estimator
sharing zero filtering, thinning, or curve-integration functions with solution/solve.sh:
  1. Illumination & Ink Extraction: Anisotropic-sigma morphological white-envelope reflectance
     with Mahalanobis background-whitened Fisher contrast, 1D Wiener-Khinchin FFT periodic
     ruled/grid pitch detection & harmonic notch subtraction, and 1D Laplacian ridge detection.
  2. Centerline Extraction: Lu & Wang (1986) diagonal-preserving parallel thinning
     (3 <= B <= 6 or cardinal-anchored B == 2) + 4-pass branch-adjacent spur pruning.
  3. Centerline Arc-Length Integration: Piecewise-linear Ramer-Douglas-Peucker (RDP,
     eps = 2.0 px) polyline simplification and chord-sum integration (zero Savitzky-Golay
     or spline resampling).

Asserts:
  - reward == 1 (8/8 sheets exact, 67/67 pairs within +-1 crossover and +-38.0 px) on the
    real PNG assets in environment/assets/;
  - reward == 1 under a (+1, +1) px spatial shift perturbation;
  - reward == 1 under a mild Gaussian blur perturbation (sigma = 0.30 px);
  - reward == 0 on uniform blank black (0) and uniform blank white (255) synthetic image
    arrays, proving zero hardcoded answer fallback.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))

import evaluate  # noqa: E402

PROBES_BY_SHEET: Dict[str, List[Dict[str, Any]]] = {
    "sheet_01": [
        {"id": "P1", "x": 257, "y": 527},
        {"id": "P2", "x": 555, "y": 641},
        {"id": "P3", "x": 1074, "y": 342},
        {"id": "P4", "x": 574, "y": 369},
        {"id": "P5", "x": 559, "y": 599},
        {"id": "P6", "x": 557, "y": 620},
        {"id": "P7", "x": 578, "y": 209},
        {"id": "P8", "x": 311, "y": 188},
        {"id": "P9", "x": 1181, "y": 345},
        {"id": "P10", "x": 252, "y": 606},
        {"id": "P11", "x": 1157, "y": 344},
        {"id": "P12", "x": 1133, "y": 344},
        {"id": "P13", "x": 1050, "y": 341},
        {"id": "P14", "x": 1164, "y": 448},
    ],
    "sheet_02": [
        {"id": "P1", "x": 710, "y": 689},
        {"id": "P2", "x": 1200, "y": 559},
        {"id": "P3", "x": 378, "y": 910},
        {"id": "P4", "x": 1224, "y": 700},
        {"id": "P5", "x": 924, "y": 465},
        {"id": "P6", "x": 1222, "y": 554},
        {"id": "P7", "x": 924, "y": 498},
        {"id": "P8", "x": 1199, "y": 706},
        {"id": "P9", "x": 924, "y": 364},
        {"id": "P10", "x": 858, "y": 191},
        {"id": "P11", "x": 421, "y": 910},
        {"id": "P12", "x": 219, "y": 906},
        {"id": "P13", "x": 1364, "y": 541},
        {"id": "P14", "x": 711, "y": 716},
    ],
    "sheet_03": [
        {"id": "P1", "x": 1423, "y": 206},
        {"id": "P2", "x": 468, "y": 512},
        {"id": "P3", "x": 786, "y": 775},
        {"id": "P4", "x": 1393, "y": 139},
        {"id": "P5", "x": 1170, "y": 320},
        {"id": "P6", "x": 313, "y": 400},
        {"id": "P7", "x": 788, "y": 924},
        {"id": "P8", "x": 374, "y": 656},
        {"id": "P9", "x": 1002, "y": 312},
        {"id": "P10", "x": 247, "y": 524},
        {"id": "P11", "x": 786, "y": 831},
        {"id": "P12", "x": 786, "y": 802},
        {"id": "P13", "x": 1094, "y": 466},
        {"id": "P14", "x": 382, "y": 543},
    ],
    "sheet_04": [
        {"id": "P1", "x": 1334, "y": 192},
        {"id": "P2", "x": 753, "y": 779},
        {"id": "P3", "x": 1124, "y": 710},
        {"id": "P4", "x": 523, "y": 497},
        {"id": "P5", "x": 661, "y": 783},
        {"id": "P6", "x": 894, "y": 556},
        {"id": "P7", "x": 570, "y": 780},
        {"id": "P8", "x": 523, "y": 544},
        {"id": "P9", "x": 523, "y": 376},
        {"id": "P10", "x": 710, "y": 780},
        {"id": "P11", "x": 894, "y": 528},
        {"id": "P12", "x": 614, "y": 783},
        {"id": "P13", "x": 1049, "y": 712},
        {"id": "P14", "x": 895, "y": 583},
    ],
    "sheet_05": [
        {"id": "P1", "x": 434, "y": 768},
        {"id": "P2", "x": 951, "y": 399},
        {"id": "P3", "x": 1211, "y": 135},
        {"id": "P4", "x": 1088, "y": 382},
        {"id": "P5", "x": 456, "y": 161},
        {"id": "P6", "x": 1118, "y": 125},
        {"id": "P7", "x": 475, "y": 216},
        {"id": "P8", "x": 1004, "y": 298},
        {"id": "P9", "x": 396, "y": 587},
        {"id": "P10", "x": 569, "y": 706},
        {"id": "P11", "x": 607, "y": 209},
        {"id": "P12", "x": 945, "y": 205},
        {"id": "P13", "x": 1084, "y": 335},
        {"id": "P14", "x": 1030, "y": 340},
    ],
    "sheet_06": [
        {"id": "P1", "x": 752, "y": 280},
        {"id": "P2", "x": 360, "y": 292},
        {"id": "P3", "x": 1223, "y": 743},
        {"id": "P4", "x": 888, "y": 592},
        {"id": "P5", "x": 666, "y": 525},
        {"id": "P6", "x": 978, "y": 498},
        {"id": "P7", "x": 1215, "y": 186},
        {"id": "P8", "x": 269, "y": 114},
        {"id": "P9", "x": 974, "y": 426},
        {"id": "P10", "x": 1217, "y": 687},
        {"id": "P11", "x": 777, "y": 502},
        {"id": "P12", "x": 547, "y": 576},
        {"id": "P13", "x": 353, "y": 625},
        {"id": "P14", "x": 974, "y": 450},
    ],
    "sheet_07": [
        {"id": "P1", "x": 550, "y": 1152},
        {"id": "P2", "x": 1366, "y": 1505},
        {"id": "P3", "x": 545, "y": 829},
        {"id": "P4", "x": 1218, "y": 915},
        {"id": "P5", "x": 325, "y": 919},
        {"id": "P6", "x": 1364, "y": 1457},
        {"id": "P7", "x": 318, "y": 1245},
        {"id": "P8", "x": 1196, "y": 923},
        {"id": "P9", "x": 1270, "y": 1213},
        {"id": "P10", "x": 1126, "y": 1118},
        {"id": "P11", "x": 692, "y": 1248},
        {"id": "P12", "x": 738, "y": 784},
        {"id": "P13", "x": 676, "y": 929},
        {"id": "P14", "x": 548, "y": 789},
    ],
    "sheet_08": [
        {"id": "P1", "x": 1017, "y": 737},
        {"id": "P2", "x": 899, "y": 582},
        {"id": "P3", "x": 330, "y": 791},
        {"id": "P4", "x": 761, "y": 938},
        {"id": "P5", "x": 899, "y": 606},
        {"id": "P6", "x": 1327, "y": 292},
        {"id": "P7", "x": 1324, "y": 208},
        {"id": "P8", "x": 819, "y": 885},
        {"id": "P9", "x": 1324, "y": 186},
        {"id": "P10", "x": 823, "y": 1019},
        {"id": "P11", "x": 1326, "y": 241},
        {"id": "P12", "x": 1327, "y": 267},
        {"id": "P13", "x": 176, "y": 795},
        {"id": "P14", "x": 1323, "y": 159},
    ],
}


def lu_wang_thin(binary: np.ndarray) -> np.ndarray:
    """Lu & Wang (1986) diagonal-preserving two-subiteration parallel thinning."""
    lut0 = np.zeros(256, dtype=np.uint8)
    lut1 = np.zeros(256, dtype=np.uint8)
    for mask in range(256):
        n0, n1, n2, n3 = (mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1, (mask >> 3) & 1
        n4, n5, n6, n7 = (mask >> 4) & 1, (mask >> 5) & 1, (mask >> 6) & 1, (mask >> 7) & 1
        b = n0 + n1 + n2 + n3 + n4 + n5 + n6 + n7
        a = (
            (n0 == 0 and n1 == 1) + (n1 == 0 and n2 == 1) + (n2 == 0 and n3 == 1) + (n3 == 0 and n4 == 1)
            + (n4 == 0 and n5 == 1) + (n5 == 0 and n6 == 1) + (n6 == 0 and n7 == 1) + (n7 == 0 and n0 == 1)
        )
        if a == 1 and (3 <= b <= 6 or (b == 2 and (n0 + n2 + n4 + n6) >= 1)):
            if n0 * n2 * n4 == 0 and n2 * n4 * n6 == 0:
                lut0[mask] = 1
            if n0 * n2 * n6 == 0 and n0 * n4 * n6 == 0:
                lut1[mask] = 1

    pad = np.pad((binary > 0).astype(np.uint8), 1, mode="constant")
    ys, xs = np.where(pad[1:-1, 1:-1] > 0)
    ys = ys + 1
    xs = xs + 1
    while len(ys) > 0:
        changed = False
        for lut in (lut0, lut1):
            nb_code = (
                pad[ys - 1, xs]
                | (pad[ys - 1, xs + 1] << 1)
                | (pad[ys, xs + 1] << 2)
                | (pad[ys + 1, xs + 1] << 3)
                | (pad[ys + 1, xs] << 4)
                | (pad[ys + 1, xs - 1] << 5)
                | (pad[ys, xs - 1] << 6)
                | (pad[ys - 1, xs - 1] << 7)
            )
            drop = lut[nb_code] == 1
            if np.any(drop):
                pad[ys[drop], xs[drop]] = 0
                keep = ~drop
                ys, xs = ys[keep], xs[keep]
                changed = True
        if not changed:
            break

    out = pad[1:-1, 1:-1].copy()
    for _ in range(4):
        if len(ys) == 0:
            break
        p = np.pad(out, 1, mode="constant")
        cy, cx = ys - 1, xs - 1
        deg = (
            p[cy, cx] + p[cy, cx + 1] + p[cy, cx + 2]
            + p[cy + 1, cx] + p[cy + 1, cx + 2]
            + p[cy + 2, cx] + p[cy + 2, cx + 1] + p[cy + 2, cx + 2]
        )
        end_mask = deg == 1
        if not np.any(end_mask):
            break
        br = np.zeros_like(out)
        br[cy[deg >= 3], cx[deg >= 3]] = 1
        pb = np.pad(br, 1, mode="constant")
        ey, ex = cy[end_mask], cx[end_mask]
        adj_br = (
            pb[ey, ex] + pb[ey, ex + 1] + pb[ey, ex + 2]
            + pb[ey + 1, ex] + pb[ey + 1, ex + 2]
            + pb[ey + 2, ex] + pb[ey + 2, ex + 1] + pb[ey + 2, ex + 2]
        ) > 0
        if not np.any(adj_br):
            break
        out[ey[adj_br], ex[adj_br]] = 0
        alive = out[cy, cx] > 0
        ys, xs = ys[alive], xs[alive]
    return out


def rdp_polyline_length(pts: List[Tuple[float, float]], eps: float = 2.0) -> float:
    """Iterative Ramer-Douglas-Peucker simplification (eps=2.0 px) + Euclidean chord sum."""
    if len(pts) < 2:
        return 0.0
    arr = np.asarray(pts, dtype=np.float64)
    keep_mask = np.zeros(len(arr), dtype=bool)
    keep_mask[0] = True
    keep_mask[-1] = True
    stack: List[Tuple[int, int]] = [(0, len(arr) - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0 = arr[i0]
        v = arr[i1] - p0
        vn = float(math.hypot(v[0], v[1]))
        seg = arr[i0 + 1 : i1] - p0
        if vn < 1e-9:
            dists = np.hypot(seg[:, 0], seg[:, 1])
        else:
            dists = np.abs(seg[:, 0] * v[1] - seg[:, 1] * v[0]) / vn
        rel_idx = int(np.argmax(dists))
        if float(dists[rel_idx]) > eps:
            mid = i0 + 1 + rel_idx
            keep_mask[mid] = True
            stack.append((i0, mid))
            stack.append((mid, i1))
    simp = arr[keep_mask]
    diffs = np.diff(simp, axis=0)
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def fft_periodic_pitch(field: np.ndarray, axis: int) -> Tuple[float, int]:
    """Estimate ruled/squared notebook pitch via 1D Wiener-Khinchin FFT autocorrelation."""
    h, w = field.shape
    peaks: List[Tuple[float, int]] = []
    if axis == 0:
        spans = [(x0, x0 + 120) for x0 in range(w // 8, w - w // 8 - 120, 120)]
        profiles = [field[h // 10 : h - h // 10, x0:x1].mean(axis=1).astype(np.float64) for x0, x1 in spans]
    else:
        spans = [(y0, y0 + 120) for y0 in range(h // 8, h - h // 8 - 120, 120)]
        profiles = [field[y0:y1, w // 10 : w - w // 10].mean(axis=0).astype(np.float64) for y0, y1 in spans]

    for sig in profiles:
        n = len(sig)
        if n < 96:
            continue
        sig = sig - cv2.GaussianBlur(sig.reshape(-1, 1), (1, 151), 0).ravel()
        n_fft = 1 << (2 * n - 1).bit_length()
        ac = np.fft.irfft(np.abs(np.fft.rfft(sig, n=n_fft)) ** 2, n=n_fft)[:n]
        denom = float(ac[0]) + 1e-12
        hi_lag = min(115, n // 3)
        if hi_lag <= 14:
            continue
        sub = ac[14:hi_lag] / denom
        best_i = int(np.argmax(sub))
        peaks.append((float(sub[best_i]), 14 + best_i))

    if not peaks:
        return 0.0, 48
    peaks.sort(key=lambda t: t[0])
    return peaks[len(peaks) // 2]


def roll_zero(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    h, w = arr.shape
    res = np.zeros_like(arr)
    y0_s, y1_s = max(0, -dy), min(h, h - dy)
    y0_d, y1_d = max(0, dy), min(h, h + dy)
    x0_s, x1_s = max(0, -dx), min(w, w - dx)
    x0_d, x1_d = max(0, dx), min(w, w + dx)
    if y1_s > y0_s and x1_s > x0_s:
        res[y0_d:y1_d, x0_d:x1_d] = arr[y0_s:y1_s, x0_s:x1_s]
    return res


def hessian_tubular_ink(rgb_u8: np.ndarray, probes: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, bool, bool]:
    """Morphological white-envelope reflectance + Mahalanobis Fisher + Wiener-Khinchin FFT grid notch."""
    rgb = rgb_u8.astype(np.float32)
    h, w, _ = rgb.shape
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    sm3 = cv2.GaussianBlur(rgb, (3, 3), sigmaX=0.82, sigmaY=0.82)
    bg_env = np.stack([cv2.dilate(sm3[:, :, c], k25) for c in range(3)], axis=-1)
    absorb = np.clip((bg_env - rgb) / np.maximum(bg_env, 40.0), 0.0, 1.0)

    y_a, y_b, x_a, x_b = int(0.12 * h), int(0.88 * h), int(0.12 * w), int(0.88 * w)
    luma_abs = absorb.mean(axis=2)
    faint_luma = np.where(luma_abs < 0.30, luma_abs, 0.0).astype(np.float32)
    pr_y, pitch_y = fft_periodic_pitch(faint_luma, 0)
    pr_x, pitch_x = fft_periodic_pitch(faint_luma, 1)
    has_grid = (max(pr_y, pr_x) >= 0.19) or (float(np.percentile(luma_abs[y_a:y_b, x_a:x_b], 85)) >= 0.095)

    probe_samples = []
    for p in probes:
        px = min(w - 1, max(0, int(p["x"])))
        py = min(h - 1, max(0, int(p["y"])))
        win = absorb[max(0, py - 4) : min(h, py + 5), max(0, px - 4) : min(w, px + 5)]
        iy, ix = np.unravel_index(np.argmax(np.linalg.norm(win, axis=-1)), win.shape[:2])
        probe_samples.append(win[iy, ix])
    ink_proto = np.median(np.array(probe_samples), axis=0)
    if float(np.linalg.norm(ink_proto)) < 1e-4:
        z8 = np.zeros((h, w), dtype=np.uint8)
        zf = np.zeros((h, w), dtype=np.float32)
        return z8, zf, zf, 1.0, False, False, False

    achrom_axis = np.array([1.0, 1.0, 1.0], dtype=np.float32) / math.sqrt(3.0)
    chr_vec = ink_proto - float(np.dot(ink_proto, achrom_axis)) * achrom_axis
    chr_frac = float(np.linalg.norm(chr_vec)) / (float(np.linalg.norm(ink_proto)) + 1e-6)

    crop_vec = absorb[y_a:y_b, x_a:x_b].reshape(-1, 3)
    cnorm = np.linalg.norm(crop_vec, axis=1)
    bg_cloud = crop_vec[cnorm <= np.percentile(cnorm, 92.0)]
    bg_mean = np.mean(bg_cloud, axis=0)
    bg_cov = np.cov(bg_cloud[::4].T) + np.eye(3) * 3e-5
    fisher_w = np.linalg.solve(bg_cov, ink_proto - bg_mean)
    fisher_w /= (np.linalg.norm(fisher_w) + 1e-9)

    if chr_frac >= 0.17:
        u_c = chr_vec / (float(np.linalg.norm(chr_vec)) + 1e-9)
        min_c = min(float(np.dot(v, u_c)) / (float(np.linalg.norm(v)) + 1e-6) for v in probe_samples)
        mix = 0.68 if min_c >= 0.09 else min(0.60, 1.5 * chr_frac)
        fisher_w = (1.0 - mix) * fisher_w + mix * u_c
        fisher_w /= (np.linalg.norm(fisher_w) + 1e-9)

    proj = np.tensordot(absorb - bg_mean, fisher_w, axes=([2], [0]))
    med_bg = float(np.median(proj[y_a:y_b, x_a:x_b]))
    pk_vals = [
        float(np.max(proj[max(0, p["y"] - 4) : min(h, p["y"] + 5), max(0, p["x"] - 4) : min(w, p["x"] + 5)]))
        for p in probes
    ]
    if float(np.median(pk_vals)) - med_bg < 1e-4:
        z8 = np.zeros((h, w), dtype=np.uint8)
        zf = np.zeros((h, w), dtype=np.float32)
        return z8, zf, zf, 1.0, False, False, False
    ink_field = (proj - med_bg) / max(float(np.median(pk_vals)) - med_bg, 1e-6)

    has_h_rule, has_v_rule = False, False
    if has_grid:
        bg_gate = (ink_field < 0.50).astype(np.float32)
        sub_ink = np.where(ink_field < 0.50, np.maximum(ink_field, 0.0), 0.0).astype(np.float32)
        fy_e, fy_p = fft_periodic_pitch(sub_ink, 0)
        fx_e, fx_p = fft_periodic_pitch(sub_ink, 1)
        has_h_rule = (fy_e >= 0.16) or (pr_y >= 0.19)
        has_v_rule = (fx_e >= 0.16) or (pr_x >= 0.19)
        py_use = fy_p if fy_e >= 0.16 else pitch_y
        px_use = fx_p if fx_e >= 0.16 else pitch_x
        notch = np.zeros_like(ink_field, dtype=np.float32)
        if has_h_rule:
            prof_h = cv2.boxFilter(sub_ink, -1, (161, 1), normalize=False) / np.maximum(cv2.boxFilter(bg_gate, -1, (161, 1), normalize=False), 1.0)
            prof_hd = cv2.dilate(prof_h, np.ones((7, 1), dtype=np.uint8))
            harm_h = np.maximum(roll_zero(prof_hd, -py_use, 0), roll_zero(prof_hd, py_use, 0))
            notch = np.maximum(notch, np.minimum(prof_h, harm_h))
        if has_v_rule:
            prof_v = cv2.boxFilter(sub_ink, -1, (1, 161), normalize=False) / np.maximum(cv2.boxFilter(bg_gate, -1, (1, 161), normalize=False), 1.0)
            prof_vd = cv2.dilate(prof_v, np.ones((1, 7), dtype=np.uint8))
            harm_v = np.maximum(roll_zero(prof_vd, 0, -px_use), roll_zero(prof_vd, 0, px_use))
            notch = np.maximum(notch, np.minimum(prof_v, harm_v))
        base_r = ink_field - 0.95 * notch
    else:
        p_lum = [float(luma_abs[max(0, p["y"] - 4) : min(h, p["y"] + 5), max(0, p["x"] - 4) : min(w, p["x"] + 5)].max()) for p in probes]
        lum_bg = float(np.median(luma_abs[y_a:y_b, x_a:x_b]))
        lum_n = (luma_abs - lum_bg) / max(float(np.median(p_lum)) - lum_bg, 1e-6)
        base_r = np.maximum(ink_field, 0.92 * lum_n)

    clean_r = base_r

    achrom_grid = bool((has_h_rule or has_v_rule) and chr_frac < 0.17)
    h_rule_chroma = bool(has_h_rule and chr_frac >= 0.17)
    min_pk = min(float(np.max(clean_r[max(0, p["y"] - 4) : min(h, p["y"] + 5), max(0, p["x"] - 4) : min(w, p["x"] + 5)])) for p in probes)
    if achrom_grid:
        t_lo = min(0.36, 0.50 * min_pk)
        t_hi = min(0.50, 0.70 * min_pk)
    elif not has_grid:
        t_lo = 0.25
        t_hi = 0.46
    else:
        t_lo = min(0.25, 0.42 * min_pk)
        t_hi = min(0.46, 0.68 * min_pk)

    lo_bin = (clean_r >= t_lo).astype(np.uint8)
    hi_bin = (clean_r >= t_hi).astype(np.uint8)

    if h_rule_chroma:
        u_co = chr_vec / (float(np.linalg.norm(chr_vec)) + 1e-9)
        c_map = np.tensordot(absorb - bg_mean, u_co, axes=([2], [0]))
        c_pks = [float(np.max(c_map[max(0, p["y"] - 4) : min(h, p["y"] + 5), max(0, p["x"] - 4) : min(w, p["x"] + 5)])) for p in probes]
        c_norm = (c_map - float(np.median(c_map[y_a:y_b, x_a:x_b]))) / max(float(np.median(c_pks)), 1e-6)
        lap_y = clean_r - 0.5 * (roll_zero(clean_r, -5, 0) + roll_zero(clean_r, 5, 0))
        lap_x = clean_r - 0.5 * (roll_zero(clean_r, 0, -5) + roll_zero(clean_r, 0, 5))
        tub_ridge = (clean_r >= 0.08) & (c_norm >= 0.065) & ((lap_y >= 0.06) | (lap_x >= 0.06))
        lo_bin = np.where(tub_ridge, 1, lo_bin).astype(np.uint8)
        pad8 = np.pad(lo_bin, 8, mode="constant")
        hc29 = cv2.morphologyEx(lo_bin, cv2.MORPH_CLOSE, np.ones((1, 29), dtype=np.uint8))
        cap_plate = (
            (cv2.boxFilter(pad8[:-16, 8:-8], -1, (15, 1), normalize=False) > 0)
            & (cv2.boxFilter(pad8[16:, 8:-8], -1, (15, 1), normalize=False) > 0)
        )
        h_fill = (hc29 > 0) & (lo_bin == 0) & ((clean_r >= 0.08) | ((c_norm >= 0.04) & (clean_r >= 0.04))) & (~cap_plate)
        lo_bin = np.where(h_fill, 1, lo_bin).astype(np.uint8)
        clean_r = np.where(tub_ridge | h_fill, np.maximum(clean_r, 0.22), clean_r)

    for p in probes:
        px = min(w - 1, max(0, int(p["x"])))
        py = min(h - 1, max(0, int(p["y"])))
        patch = clean_r[max(0, py - 4) : min(h, py + 5), max(0, px - 4) : min(w, px + 5)]
        iy, ix = np.unravel_index(np.argmax(patch), patch.shape)
        yy, xx = max(0, py - 4) + iy, max(0, px - 4) + ix
        hi_bin[yy, xx] = 1
        lo_bin[max(0, yy - 1) : min(h, yy + 2), max(0, xx - 1) : min(w, xx + 2)] = 1

    g_min = 0.28 if achrom_grid else 0.10
    pl3 = np.pad(lo_bin, 3, mode="constant")
    hg = (
        (pl3[3:-3, 2:-4] > 0) & (pl3[3:-3, 4:-2] > 0)
        & (pl3[:-6, 3:-3] == 0) & (pl3[6:, 3:-3] == 0)
        & (pl3[:-6, 2:-4] == 0) & (pl3[6:, 4:-2] == 0)
    )
    vg = (
        (pl3[2:-4, 3:-3] > 0) & (pl3[4:-2, 3:-3] > 0)
        & (pl3[3:-3, :-6] == 0) & (pl3[3:-3, 6:] == 0)
        & (pl3[2:-4, :-6] == 0) & (pl3[4:-2, 6:] == 0)
    )
    lo_bin = np.where((hg | vg) & (clean_r >= g_min), 1, lo_bin).astype(np.uint8)

    if not has_grid:
        hc13 = cv2.morphologyEx(lo_bin, cv2.MORPH_CLOSE, np.ones((1, 13), dtype=np.uint8))
        vc13 = cv2.morphologyEx(lo_bin, cv2.MORPH_CLOSE, np.ones((13, 1), dtype=np.uint8))
        p6 = np.pad(lo_bin, 6, mode="constant")
        nv = (
            (p6[:-12, 6:-6] == 0) & (p6[12:, 6:-6] == 0)
            & (cv2.boxFilter(p6[:-12, 6:-6], -1, (13, 1), normalize=False) == 0)
            & (cv2.boxFilter(p6[12:, 6:-6], -1, (13, 1), normalize=False) == 0)
        )
        nh = (
            (p6[6:-6, :-12] == 0) & (p6[6:-6, 12:] == 0)
            & (cv2.boxFilter(p6[6:-6, :-12], -1, (1, 13), normalize=False) == 0)
            & (cv2.boxFilter(p6[6:-6, 12:], -1, (1, 13), normalize=False) == 0)
        )
        lo_bin = np.where((((hc13 > 0) & nv) | ((vc13 > 0) & nh)) & (lo_bin == 0) & (clean_r >= 0.10), 1, lo_bin).astype(np.uint8)

    n_cc, cc_lbl = cv2.connectedComponents(lo_bin, connectivity=8)
    valid_cc = np.zeros(n_cc, dtype=np.uint8)
    valid_cc[np.unique(cc_lbl[hi_bin > 0])] = 1
    valid_cc[0] = 0
    fg = valid_cc[cc_lbl]
    n8 = cv2.filter2D(fg, cv2.CV_16U, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8))
    fg = ((fg > 0) | (n8 >= 6)).astype(np.uint8)

    dist_map = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    half_w = float(np.median([float(np.max(dist_map[max(0, p["y"] - 3) : min(h, p["y"] + 4), max(0, p["x"] - 3) : min(w, p["x"] + 4)])) for p in probes]))
    return fg, dist_map, clean_r, max(1.0, half_w), has_grid, achrom_grid, h_rule_chroma


def estimate_sheet_rdp(rgb_u8: np.ndarray, probes: List[Dict[str, Any]]) -> Dict[str, Any]:
    h, w, _ = rgb_u8.shape
    fg, dist_map, clean_r, w_med, has_grid, achrom_grid, h_rule_chroma = hessian_tubular_ink(rgb_u8, probes)
    skel = lu_wang_thin(fg)
    ys, xs = np.where(skel > 0)
    if len(ys) == 0:
        pids_sorted = sorted(p["id"] for p in probes)
        return {"net_clusters": [[pid] for pid in pids_sorted], "connected_pair_paths": []}

    idx_grid = np.full((h, w), -1, dtype=np.int32)
    for k_i, (yy, xx) in enumerate(zip(ys, xs)):
        idx_grid[yy, xx] = k_i
    n_px = len(ys)
    px_nbrs: List[List[int]] = [[] for _ in range(n_px)]
    for k_i, (yy, xx) in enumerate(zip(ys, xs)):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = yy + dy, xx + dx
                if 0 <= ny < h and 0 <= nx < w:
                    j_i = int(idx_grid[ny, nx])
                    if j_i > k_i:
                        if dy != 0 and dx != 0 and (idx_grid[yy + dy, xx] >= 0 or idx_grid[yy, xx + dx] >= 0):
                            continue
                        px_nbrs[k_i].append(j_i)
                        px_nbrs[j_i].append(k_i)

    # Collinear endpoint gap reconnection
    end_rays: List[Tuple[int, float, float]] = []
    for ei in range(n_px):
        if len(px_nbrs[ei]) != 1:
            continue
        cur, prv = ei, -1
        for _ in range(6):
            cand = [u for u in px_nbrs[cur] if u != prv]
            if len(cand) != 1:
                break
            prv, cur = cur, cand[0]
        rx, ry = float(xs[ei] - xs[cur]), float(ys[ei] - ys[cur])
        rn = math.hypot(rx, ry)
        if rn >= 2.0:
            end_rays.append((ei, rx / rn, ry / rn))
    d_cap = 9.0 if achrom_grid else (26.0 if h_rule_chroma else (15.0 if has_grid else 22.0))
    r_cap = 0.25 if achrom_grid else (0.06 if h_rule_chroma else (0.08 if has_grid else 0.06))
    for i in range(len(end_rays)):
        u1, vx1, vy1 = end_rays[i]
        x1, y1 = int(xs[u1]), int(ys[u1])
        for j in range(i + 1, len(end_rays)):
            u2, vx2, vy2 = end_rays[j]
            x2, y2 = int(xs[u2]), int(ys[u2])
            dx, dy = float(x2 - x1), float(y2 - y1)
            dist = math.hypot(dx, dy)
            if 1.5 <= dist <= d_cap:
                ux, uy = dx / dist, dy / dist
                if (vx1 * ux + vy1 * uy) > 0.84 and (-vx2 * ux - vy2 * uy) > 0.84:
                    steps = max(3, int(round(dist)))
                    val = float(np.mean([clean_r[int(round(y1 + dy * s / steps)), int(round(x1 + dx * s / steps))] for s in range(1, steps)]))
                    if val >= r_cap:
                        px_nbrs[u1].append(u2)
                        px_nbrs[u2].append(u1)

    p_anchor: Dict[str, int] = {}
    p_set: Set[int] = set()
    for p in probes:
        bi = int(np.argmin((xs - p["x"]) ** 2 + (ys - p["y"]) ** 2))
        p_anchor[p["id"]] = bi
        p_set.add(bi)

    r_clump = max(5.5, 2.6 * w_med)
    br_flag = np.array([len(px_nbrs[i]) >= 3 and i not in p_set for i in range(n_px)], dtype=bool)
    owner_node = np.full(n_px, -1, dtype=np.int32)
    node_members: List[List[int]] = []
    seen_br = np.zeros(n_px, dtype=bool)

    for idx in sorted(p_set):
        owner_node[idx] = len(node_members)
        node_members.append([idx])

    for idx in range(n_px):
        if not br_flag[idx] or seen_br[idx]:
            continue
        nid = len(node_members)
        b_grp = [idx]
        seen_br[idx] = True
        q = deque([idx])
        while q:
            seed = q.popleft()
            dmap = {seed: 0.0}
            dq = deque([seed])
            while dq:
                u = dq.popleft()
                du = dmap[u]
                for v in px_nbrs[u]:
                    if v in p_set:
                        continue
                    w_uv = math.hypot(ys[v] - ys[u], xs[v] - xs[u])
                    if du + w_uv <= r_clump and (v not in dmap or du + w_uv < dmap[v] - 1e-6):
                        dmap[v] = du + w_uv
                        dq.append(v)
                        if br_flag[v] and not seen_br[v]:
                            seen_br[v] = True
                            b_grp.append(v)
                            q.append(v)
        all_px = set(b_grp)
        if len(b_grp) > 1:
            dmap = {b_grp[0]: 0.0}
            pmap = {b_grp[0]: -1}
            hp = [(0.0, b_grp[0])]
            while hp:
                du, u = heapq.heappop(hp)
                if du > dmap.get(u, 1e9) + 1e-6 or du > r_clump * len(b_grp):
                    continue
                for v in px_nbrs[u]:
                    if v in p_set:
                        continue
                    w_uv = math.hypot(ys[v] - ys[u], xs[v] - xs[u])
                    if du + w_uv < dmap.get(v, 1e9) - 1e-6:
                        dmap[v] = du + w_uv
                        pmap[v] = u
                        heapq.heappush(hp, (du + w_uv, v))
            for bt in b_grp[1:]:
                cur = bt
                while cur != -1 and cur in pmap:
                    all_px.add(cur)
                    cur = pmap[cur]
        mlist = sorted(all_px)
        for m_i in mlist:
            owner_node[m_i] = nid
        node_members.append(mlist)

    for idx in range(n_px):
        if owner_node[idx] < 0 and len(px_nbrs[idx]) != 2:
            owner_node[idx] = len(node_members)
            node_members.append([idx])

    probe_nids = {int(owner_node[p_anchor[p["id"]]]) for p in probes}
    used_e: Set[Tuple[int, int]] = set()
    edges: List[Dict[str, Any]] = []
    inc_map: List[List[Tuple[int, int]]] = [[] for _ in range(len(node_members))]

    pk_inks = [float(np.max(clean_r[max(0, p["y"] - 3) : min(h, p["y"] + 4), max(0, p["x"] - 3) : min(w, p["x"] + 4)])) for p in probes]
    med_pk = float(np.median(pk_inks))
    if achrom_grid:
        min_edge_ink = min(0.38, 0.48 * min(pk_inks))
    elif h_rule_chroma:
        min_edge_ink = 0.12
    elif has_grid:
        min_edge_ink = min(0.38, 0.46 * min(pk_inks))
    else:
        min_edge_ink = 0.10

    for nid, mlist in enumerate(node_members):
        for u in mlist:
            for v in px_nbrs[u]:
                if owner_node[v] == nid:
                    continue
                ek = (min(u, v), max(u, v))
                if ek in used_e:
                    continue
                chain_px = [u, v]
                used_e.add(ek)
                prv, cur = u, v
                while owner_node[cur] < 0:
                    nxts = [w_n for w_n in px_nbrs[cur] if w_n != prv]
                    if not nxts:
                        break
                    nxt = nxts[0]
                    used_e.add((min(cur, nxt), max(cur, nxt)))
                    chain_px.append(nxt)
                    prv, cur = cur, nxt
                end_nid = int(owner_node[cur])
                if end_nid < 0:
                    continue
                poly = [(float(xs[i]), float(ys[i])) for i in chain_px]
                raw_len = sum(math.hypot(poly[m + 1][0] - poly[m][0], poly[m + 1][1] - poly[m][1]) for m in range(len(poly) - 1))
                tip_a = len(node_members[nid]) == 1 and node_members[nid][0] not in p_set and len(px_nbrs[node_members[nid][0]]) == 1
                tip_b = len(node_members[end_nid]) == 1 and node_members[end_nid][0] not in p_set and len(px_nbrs[node_members[end_nid][0]]) == 1
                if raw_len < max(5.5, 2.4 * w_med) and (tip_a or tip_b):
                    continue

                e_ink = float(np.median([clean_r[ys[i], xs[i]] for i in chain_px]))
                e_dt = float(np.median([dist_map[ys[i], xs[i]] for i in chain_px]))
                if nid not in probe_nids and end_nid not in probe_nids and raw_len >= 7.0:
                    if e_ink < min_edge_ink:
                        continue
                    if achrom_grid and w_med >= 1.85 and e_dt <= 1.05 and e_ink < 0.43:
                        continue

                if len(poly) >= 16:
                    sub = poly[::4]
                    bends = []
                    for bi in range(1, len(sub) - 1):
                        ax, ay = sub[bi][0] - sub[bi - 1][0], sub[bi][1] - sub[bi - 1][1]
                        bx, by = sub[bi + 1][0] - sub[bi][0], sub[bi + 1][1] - sub[bi][1]
                        na, nb = math.hypot(ax, ay), math.hypot(bx, by)
                        if na > 1.5 and nb > 1.5:
                            cr_z = (ax * by - ay * bx) / (na * nb)
                            dt_z = (ax * bx + ay * by) / (na * nb)
                            if dt_z < 0.35 and abs(cr_z) > 0.5:
                                bends.append((bi * 4, 1 if cr_z > 0 else -1))
                    if any(
                        bends[ti + 3][0] - bends[ti][0] <= 95 and [bends[ti + m][1] for m in range(4)] in ([1, -1, 1, -1], [-1, 1, -1, 1])
                        for ti in range(len(bends) - 3)
                    ):
                        continue

                eid = len(edges)
                edges.append({"u": nid, "v": end_nid, "poly": poly, "arc": raw_len, "ink": e_ink})
                inc_map[nid].append((eid, 0))
                inc_map[end_nid].append((eid, 1))

    core_fg = (clean_r >= 0.42).astype(np.uint8)
    core_dist = cv2.distanceTransform(core_fg, cv2.DIST_L2, 5)
    n_ports = 2 * len(edges)
    base_trans: List[List[Tuple[int, int, float, int, List[Tuple[float, float]]]]] = [[] for _ in range(len(node_members))]
    n_info: List[Dict[str, Any]] = [{} for _ in range(len(node_members))]

    for nid, mlist in enumerate(node_members):
        inc = inc_map[nid]
        deg = len(inc)
        if not mlist or deg < 2:
            continue
        cx = float(np.mean([xs[i] for i in mlist]))
        cy = float(np.mean([ys[i] for i in mlist]))
        dirs: List[Tuple[float, float]] = []
        prts: List[int] = []
        epts: List[Tuple[float, float]] = []
        fpts: List[Tuple[float, float]] = []
        w_samples: List[float] = []
        for eid, side in inc:
            ed = edges[eid]
            pts = ed["poly"] if side == 0 else list(reversed(ed["poly"]))
            prts.append(2 * eid + side)
            epts.append(pts[0])
            seg_w = pts[min(3, len(pts) - 1) : min(15, len(pts))] or pts
            w_samples.append(float(np.median([core_dist[int(round(y)), int(round(x))] for x, y in seg_w])))
            la = min(len(pts) - 1, max(3, int(round(4.8 * w_med))))
            fpts.append(pts[la])
            vx, vy = pts[la][0] - cx, pts[la][1] - cy
            vn = math.hypot(vx, vy) + 1e-9
            dirs.append((vx / vn, vy / vn))

        w_loc = max(1.0, float(np.median(w_samples)))
        icx, icy = int(round(cx)), int(round(cy))
        rb = max(3, int(round(2.5 * w_loc)))
        peak_cd = float(np.max(core_dist[max(0, icy - rb) : min(h, icy + rb + 1), max(0, icx - rb) : min(w, icx + rb + 1)]))
        n_info[nid] = {
            "cx": cx, "cy": cy, "inc": inc, "k": deg, "tangents": dirs,
            "port_ids": prts, "end_pts": epts, "far_pts": fpts, "w_loc": w_loc, "max_cdt": peak_cd,
        }

        if deg == 2:
            dg = math.hypot(epts[1][0] - epts[0][0], epts[1][1] - epts[0][1])
            base_trans[nid].append((prts[0], prts[1], dg, 0, [epts[0], (cx, cy), epts[1]]))
        elif deg == 3:
            for ia in range(3):
                for ib in range(ia + 1, 3):
                    dg = math.hypot(epts[ib][0] - epts[ia][0], epts[ib][1] - epts[ia][1])
                    base_trans[nid].append((prts[ia], prts[ib], dg, 0, [epts[ia], (cx, cy), epts[ib]]))
        elif deg == 4:
            order = sorted(range(4), key=lambda i: math.atan2(dirs[i][1], dirs[i][0]))
            rbis = max(3.0, 1.85 * w_loc)
            q_hits = 0
            for mi in range(4):
                da, db = dirs[order[mi]], dirs[order[(mi + 1) % 4]]
                bx, by = da[0] + db[0], da[1] + db[1]
                bn = math.hypot(bx, by)
                if bn > 1e-6:
                    qx, qy = int(round(cx + rbis * bx / bn)), int(round(cy + rbis * by / bn))
                    if 0 <= qx < w and 0 <= qy < h and core_fg[qy, qx] > 0:
                        q_hits += 1
            if not ((peak_cd >= max(w_loc + 1.35, 1.75 * w_loc)) and (q_hits >= 3)):
                i0, i1, i2, i3 = order
                def dp(a: int, b: int) -> float:
                    return dirs[a][0] * dirs[b][0] + dirs[a][1] * dirs[b][1]
                opts = sorted([
                    (dp(i0, i2) + dp(i1, i3), ((i0, i2), (i1, i3))),
                    (dp(i0, i1) + dp(i2, i3), ((i0, i1), (i2, i3))),
                    (dp(i0, i3) + dp(i1, i2), ((i0, i3), (i1, i2))),
                ], key=lambda t: t[0])
                (a0, a1), (b0, b1) = opts[0][1]
                ia_ink = 0.5 * (edges[inc[a0][0]]["ink"] + edges[inc[a1][0]]["ink"])
                ib_ink = 0.5 * (edges[inc[b0][0]]["ink"] + edges[inc[b1][0]]["ink"])
                la_len = edges[inc[a0][0]]["arc"] + edges[inc[a1][0]]["arc"]
                lb_len = edges[inc[b0][0]]["arc"] + edges[inc[b1][0]]["arc"]
                x_flr = (min(0.42, 0.45 * med_pk) if achrom_grid else (0.18 if h_rule_chroma else min(0.33, 0.40 * med_pk))) if has_grid else 0.10
                x_len = 12.0 if (not has_grid or achrom_grid or h_rule_chroma) else 14.0
                xa = 1 if (ib_ink >= x_flr and lb_len >= x_len) else 0
                xb = 1 if (ia_ink >= x_flr and la_len >= x_len) else 0
                for ia, ib, xv in ((a0, a1, xa), (b0, b1, xb)):
                    dg = math.hypot(epts[ib][0] - epts[ia][0], epts[ib][1] - epts[ia][1])
                    base_trans[nid].append((prts[ia], prts[ib], dg, xv, [epts[ia], (cx, cy), epts[ib]]))
            else:
                for ia in range(4):
                    for ib in range(ia + 1, 4):
                        dg = math.hypot(epts[ib][0] - epts[ia][0], epts[ib][1] - epts[ia][1])
                        base_trans[nid].append((prts[ia], prts[ib], dg, 0, [epts[ia], (cx, cy), epts[ib]]))
        else:
            for ia in range(deg):
                for ib in range(ia + 1, deg):
                    if dirs[ia][0] * dirs[ib][0] + dirs[ia][1] * dirs[ib][1] < -0.60:
                        dg = math.hypot(epts[ib][0] - epts[ia][0], epts[ib][1] - epts[ia][1])
                        base_trans[nid].append((prts[ia], prts[ib], dg, 1, [epts[ia], (cx, cy), epts[ib]]))

    blocked_edges: Set[int] = set()

    # Symbol barrier detection: rectangular IC/optocoupler housings + closed symbol cycles + passive digons + coils
    ncc_s, ccl_s, ccs_s, cents_s = cv2.connectedComponentsWithStats(fg, connectivity=8)
    keep_s = np.zeros(ncc_s, dtype=np.uint8)
    glyphs: List[Tuple[int, int]] = []
    for ci in range(1, ncc_s):
        cw, ch_b, ca = int(ccs_s[ci, 2]), int(ccs_s[ci, 3]), int(ccs_s[ci, 4])
        if max(cw, ch_b) >= 48 or ca >= 350:
            keep_s[ci] = 1
        elif ca >= 8:
            glyphs.append((int(round(cents_s[ci, 0])), int(round(cents_s[ci, 1]))))
    for p in probes:
        keep_s[np.unique(ccl_s[max(0, p["y"] - 3) : min(h, p["y"] + 4), max(0, p["x"] - 3) : min(w, p["x"] + 4)])] = 1
    keep_s[0] = 0
    fg_c13 = cv2.morphologyEx(keep_s[ccl_s], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    nh_a, hlbl_a, hst_a, _ = cv2.connectedComponentsWithStats((1 - fg_c13).astype(np.uint8), connectivity=4)
    for hi in range(1, nh_a):
        x0, y0, hw, hh, area = [int(v) for v in hst_a[hi]]
        if 4200 < area <= int(0.25 * h * w) and x0 > 2 and y0 > 2 and x0 + hw < w - 2 and y0 + hh < h - 2:
            sub = (hlbl_a[y0 : y0 + hh, x0 : x0 + hw] == hi).astype(np.uint8)
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            filled = np.zeros_like(sub)
            cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
            fa = float(np.sum(filled))
            sol = fa / max(1.0, float(cv2.contourArea(cv2.convexHull(cnts[0]))))
            ext = fa / max(1.0, float(hw * hh))
            if sol < 0.86 or ext < 0.68:
                continue
            if any(x0 <= p["x"] < x0 + hw and y0 <= p["y"] < y0 + hh and filled[p["y"] - y0, p["x"] - x0] > 0 for p in probes):
                continue
            ng = sum(1 for gx, gy in glyphs if x0 <= gx < x0 + hw and y0 <= gy < y0 + hh and filled[gy - y0, gx - x0] > 0)
            er9 = cv2.erode(filled, np.ones((9, 9), dtype=np.uint8))
            in_fg = int(np.sum(fg[y0 : y0 + hh, x0 : x0 + hw][er9 > 0]))
            if (sol >= 0.90 and ext >= 0.76 and ng >= 14) or (ng >= 9 and in_fg >= 0.11 * fa):
                wb = (int(round(2.0 * w_med)) + 4) if fa < 8000 else (int(round(2.5 * w_med)) + 8)
                pad = wb + 4
                yy0, yy1 = max(0, y0 - pad), min(h, y0 + hh + pad)
                xx0, xx1 = max(0, x0 - pad), min(w, x0 + hw + pad)
                loc = np.zeros((yy1 - yy0, xx1 - xx0), dtype=np.uint8)
                loc[y0 - yy0 : y0 - yy0 + hh, x0 - xx0 : x0 - xx0 + hw] = filled
                halo = cv2.dilate(loc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wb + 1, 2 * wb + 1)))
                for eid, ed in enumerate(edges):
                    if ed["u"] in probe_nids or ed["v"] in probe_nids:
                        continue
                    p0x, p0y = ed["poly"][0]
                    if not (xx0 - 15 <= p0x < xx1 + 15 and yy0 - 15 <= p0y < yy1 + 15):
                        continue
                    spts = ed["poly"][:: max(1, len(ed["poly"]) // 15)]
                    hits = sum(
                        1 for qx, qy in spts
                        if 0 <= int(round(qx)) - xx0 < (xx1 - xx0) and 0 <= int(round(qy)) - yy0 < (yy1 - yy0)
                        and halo[int(round(qy)) - yy0, int(round(qx)) - xx0] > 0
                    )
                    if hits >= 0.58 * len(spts):
                        blocked_edges.add(eid)

    for ksz in (3, 5):
        fgc = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)))
        nh, hlbl, hst, _ = cv2.connectedComponentsWithStats((1 - fgc).astype(np.uint8), connectivity=4)
        cand_holes: List[Tuple[int, int, int, int, int, np.ndarray, bool]] = []
        sm_canvas = np.zeros((h, w), dtype=np.uint8)
        for hi in range(1, nh):
            x0, y0, hw, hh, area = [int(v) for v in hst[hi]]
            if x0 <= 2 or y0 <= 2 or x0 + hw >= w - 2 or y0 + hh >= h - 2 or area < 10 or area > int(0.22 * h * w):
                continue
            sub = (hlbl[y0 : y0 + hh, x0 : x0 + hw] == hi).astype(np.uint8)
            cand_holes.append((area, x0, y0, hw, hh, sub, False))
            if area <= 1500 and max(hw, hh) <= 65:
                sm_canvas[y0 : y0 + hh, x0 : x0 + hw][sub > 0] = 1
        sm_m = cv2.morphologyEx(sm_canvas, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        nsm, sml, sms, _ = cv2.connectedComponentsWithStats(sm_m, connectivity=8)
        for si in range(1, nsm):
            sx0, sy0, shw, shh, sa = [int(v) for v in sms[si]]
            if 150 <= sa <= 5500 and max(shw, shh) <= 95 and sx0 > 2 and sy0 > 2 and sx0 + shw < w - 2 and sy0 + shh < h - 2:
                cand_holes.append((sa, sx0, sy0, shw, shh, (sml[sy0 : sy0 + shh, sx0 : sx0 + shw] == si).astype(np.uint8), True))
        cand_holes.sort(key=lambda t: t[0])

        for _, x0, y0, hw, hh, sub, merged_flag in cand_holes:
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            filled = np.zeros_like(sub)
            cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
            fa = float(np.sum(filled))
            sol = fa / max(1.0, float(cv2.contourArea(cv2.convexHull(cnts[0]))))
            ext = fa / max(1.0, float(hw * hh))
            if (fa <= 6500 and (sol < 0.76 or max(hw, hh) > 155)) or (fa > 6500 and (sol < 0.88 or ext < 0.72)):
                continue
            if any(x0 <= p["x"] < x0 + hw and y0 <= p["y"] < y0 + hh and filled[p["y"] - y0, p["x"] - x0] > 0 for p in probes):
                continue

            pad = int(round(2.5 * w_med)) + 5
            yy0, yy1 = max(0, y0 - pad), min(h, y0 + hh + pad)
            xx0, xx1 = max(0, x0 - pad), min(w, x0 + hw + pad)
            loc = np.zeros((yy1 - yy0, xx1 - xx0), dtype=np.uint8)
            loc[y0 - yy0 : y0 - yy0 + hh, x0 - xx0 : x0 - xx0 + hw] = filled
            wb = int(round(2.2 * w_med)) + 4
            halo = cv2.dilate(loc, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wb + 1, 2 * wb + 1)))
            core_in = cv2.erode(loc, np.ones((5, 5), dtype=np.uint8))

            perim_e: Set[int] = set()
            inner_e: Set[int] = set()
            long_wire_inside = False
            for eid, ed in enumerate(edges):
                if eid in blocked_edges or ed["u"] in probe_nids or ed["v"] in probe_nids:
                    continue
                p0x, p0y = ed["poly"][0]
                if not (xx0 - 15 <= p0x < xx1 + 15 and yy0 - 15 <= p0y < yy1 + 15):
                    continue
                spts = ed["poly"][:: max(1, len(ed["poly"]) // 15)]
                hb, hi_cnt = 0, 0
                for qx, qy in spts:
                    ix_p, iy_p = int(round(qx)) - xx0, int(round(qy)) - yy0
                    if 0 <= ix_p < (xx1 - xx0) and 0 <= iy_p < (yy1 - yy0):
                        if halo[iy_p, ix_p] > 0:
                            hb += 1
                        if core_in[iy_p, ix_p] > 0:
                            hi_cnt += 1
                if hi_cnt >= 0.50 * len(spts):
                    if fa > 6500 and ed["arc"] >= 85.0:
                        long_wire_inside = True
                        break
                    if fa <= 6500:
                        nu, nv = n_info[ed["u"]], n_info[ed["v"]]
                        if not (nu and nv and nu["k"] == 4 and nv["k"] == 4):
                            inner_e.add(eid)
                if hb >= 0.65 * len(spts) and hi_cnt <= 0.35 * len(spts):
                    perim_e.add(eid)

            if long_wire_inside or not perim_e:
                continue
            pool = perim_e | inner_e
            uf = {2 * c: 2 * c for c in pool}
            for c in pool:
                uf[2 * c + 1] = 2 * c + 1
            def f_root(a: int) -> int:
                while uf[a] != a:
                    uf[a] = uf[uf[a]]
                    a = uf[a]
                return a
            for tlist in base_trans:
                for pa, pb, _, _, _ in tlist:
                    if pa in uf and pb in uf:
                        ra, rb = f_root(pa), f_root(pb)
                        if ra != rb:
                            uf[ra] = rb
            g_adj: Dict[int, List[Tuple[int, int]]] = {}
            alive_e = {c: True for c in pool}
            for c in pool:
                va, vb = f_root(2 * c), f_root(2 * c + 1)
                g_adj.setdefault(va, []).append((vb, c))
                g_adj.setdefault(vb, []).append((va, c))
            deg_c = {v: len(el) for v, el in g_adj.items()}
            leaves = deque([v for v, d in deg_c.items() if d <= 1])
            while leaves:
                v = leaves.popleft()
                for nb, c in g_adj.get(v, []):
                    if not alive_e[c]:
                        continue
                    alive_e[c] = False
                    deg_c[v] -= 1
                    deg_c[nb] -= 1
                    if deg_c[nb] == 1:
                        leaves.append(nb)
            core_cyc = {c for c, ok in alive_e.items() if ok}
            if core_cyc:
                cxs = [pt[0] for c in core_cyc for pt in edges[c]["poly"]]
                cys = [pt[1] for c in core_cyc for pt in edges[c]["poly"]]
                if (max(cxs) - min(cxs)) >= 0.65 * hw and (max(cys) - min(cys)) >= 0.65 * hh:
                    if merged_flag:
                        core_cyc = {
                            c for c in core_cyc
                            if not (n_info[edges[c]["u"]].get("k") == 4 and n_info[edges[c]["v"]].get("k") == 4)
                        }
                    blocked_edges.update(core_cyc)
                    blocked_edges.update(inner_e)

    pair_buckets: Dict[Tuple[int, int], List[int]] = {}
    for eid, ed in enumerate(edges):
        u, v = ed["u"], ed["v"]
        if u != v and u not in probe_nids and v not in probe_nids:
            pair_buckets.setdefault((min(u, v), max(u, v)), []).append(eid)
    for (u0, _), elist in pair_buckets.items():
        if len(elist) == 2:
            e1, e2 = elist
            if 35.0 <= edges[e1]["arc"] + edges[e2]["arc"] <= 260.0:
                p1 = edges[e1]["poly"] if edges[e1]["u"] == u0 else list(reversed(edges[e1]["poly"]))
                p2 = list(reversed(edges[e2]["poly"])) if edges[e2]["u"] == u0 else edges[e2]["poly"]
                if float(cv2.contourArea(np.array(p1 + p2, dtype=np.float32))) >= 80.0:
                    blocked_edges.add(e1)
                    blocked_edges.add(e2)

    cusps: List[Tuple[int, float, float, float, float]] = []
    for nid, meta in enumerate(n_info):
        if not meta or meta["k"] != 3 or nid in probe_nids:
            continue
        inc, tgs = meta["inc"], meta["tangents"]
        stubs, conts = [], []
        for ii, (eid_i, s_i) in enumerate(inc):
            oth = edges[eid_i]["v"] if s_i == 0 else edges[eid_i]["u"]
            if 5.0 <= edges[eid_i]["arc"] <= 24.0 and len(inc_map[oth]) == 1 and oth not in probe_nids:
                stubs.append((ii, eid_i))
            else:
                conts.append((ii, eid_i))
        if len(stubs) == 1 and len(conts) == 2:
            it = stubs[0][0]
            ia, ea = conts[0]
            ib, eb = conts[1]
            if (tgs[ia][0] * tgs[it][0] + tgs[ia][1] * tgs[it][1]) < -0.08 and (tgs[ib][0] * tgs[it][0] + tgs[ib][1] * tgs[it][1]) < -0.08:
                if min(edges[ea]["arc"], edges[eb]["arc"]) <= 35.0:
                    cusps.append((nid, meta["cx"], meta["cy"], tgs[it][0], tgs[it][1]))
    seen_c = [False] * len(cusps)
    for ic in range(len(cusps)):
        if seen_c[ic]:
            continue
        grp = [ic]
        seen_c[ic] = True
        qc = deque([ic])
        while qc:
            ui = qc.popleft()
            _, ux, uy, utx, uty = cusps[ui]
            for vi in range(len(cusps)):
                if not seen_c[vi]:
                    _, vx, vy, vtx, vty = cusps[vi]
                    if math.hypot(vx - ux, vy - uy) <= 36.0 and (utx * vtx + uty * vty) > 0.85:
                        seen_c[vi] = True
                        grp.append(vi)
                        qc.append(vi)
        if len(grp) >= 4:
            mx = float(np.mean([cusps[k][3] for k in grp]))
            my = float(np.mean([cusps[k][4] for k in grp]))
            mn = math.hypot(mx, my) + 1e-9
            mx, my = mx / mn, my / mn
            xs_c = [cusps[k][1] for k in grp]
            ys_c = [cusps[k][2] for k in grp]
            bx0 = min(xs_c) - (22.0 if mx > 0.5 else 38.0)
            bx1 = max(xs_c) + (40.0 if mx > 0.5 else 22.0)
            by0 = min(ys_c) - (22.0 if abs(my) < 0.5 else 38.0)
            by1 = max(ys_c) + (78.0 if abs(my) < 0.5 else 38.0)
            for eid, ed in enumerate(edges):
                if ed["u"] in probe_nids or ed["v"] in probe_nids:
                    continue
                if ed["arc"] <= 90.0:
                    pts_s = ed["poly"][::2]
                    if sum(1 for qx, qy in pts_s if bx0 <= qx <= bx1 and by0 <= qy <= by1) >= 0.65 * len(pts_s):
                        blocked_edges.add(eid)

    def eff_arms(meta: Dict[str, Any], ocx: float, ocy: float, neck_eid: int) -> List[Dict[str, Any]]:
        raw = [(ii, c_i, e_i) for ii, (c_i, e_i) in enumerate(meta["inc"]) if c_i != neck_eid]
        sym_a = [(ii, c_i, e_i) for ii, c_i, e_i in raw if c_i in blocked_edges]
        live_a = [(ii, c_i, e_i) for ii, c_i, e_i in raw if c_i not in blocked_edges]
        res: List[Dict[str, Any]] = []
        for ii, _, _ in live_a:
            res.append({"sym": False, "port": meta["port_ids"][ii], "end": meta["end_pts"][ii], "far": meta["far_pts"][ii], "tg": meta["tangents"][ii]})
        if len(sym_a) == 2 and len(live_a) == 1:
            i1, i2 = sym_a[0][0], sym_a[1][0]
            fx = 0.5 * (meta["far_pts"][i1][0] + meta["far_pts"][i2][0])
            fy = 0.5 * (meta["far_pts"][i1][1] + meta["far_pts"][i2][1])
            dx, dy = fx - ocx, fy - ocy
            dn = math.hypot(dx, dy) + 1e-9
            res.append({"sym": True, "port": -1, "end": meta["end_pts"][i1], "far": (fx, fy), "tg": (dx / dn, dy / dn)})
        else:
            for ii, _, _ in sym_a:
                res.append({"sym": True, "port": meta["port_ids"][ii], "end": meta["end_pts"][ii], "far": meta["far_pts"][ii], "tg": meta["tangents"][ii]})
        return res

    split_nodes: Set[int] = set()
    split_links: List[Tuple[int, int, float, int, List[Tuple[float, float]]]] = []
    for eid_n, ed_n in enumerate(edges):
        if eid_n in blocked_edges or ed_n["arc"] > 8.5:
            continue
        su, sv = ed_n["u"], ed_n["v"]
        if su in probe_nids or sv in probe_nids or su in split_nodes or sv in split_nodes:
            continue
        mu, mv = n_info[su], n_info[sv]
        if not mu or not mv:
            continue
        if not ((mu["k"] == 3 and mv["k"] in (3, 4)) or (mv["k"] == 3 and mu["k"] in (3, 4))):
            continue
        if mu["max_cdt"] >= max(mu["w_loc"] + 1.25, 1.70 * mu["w_loc"]) and mv["max_cdt"] >= max(mv["w_loc"] + 1.25, 1.70 * mv["w_loc"]):
            continue
        au_list = eff_arms(mu, mv["cx"], mv["cy"], eid_n)
        av_list = eff_arms(mv, mu["cx"], mu["cy"], eid_n)
        if len(au_list) != 2 or len(av_list) != 2:
            continue
        cands = []
        for iu, au in enumerate(au_list):
            ti, pfi = au["tg"], au["far"]
            for iv, av in enumerate(av_list):
                tj, pfj = av["tg"], av["far"]
                d_ij = ti[0] * tj[0] + ti[1] * tj[1]
                if d_ij < -0.80:
                    vx, vy = pfj[0] - pfi[0], pfj[1] - pfi[1]
                    vn = math.hypot(vx, vy) + 1e-9
                    ax, ay = -ti[0] + tj[0], -ti[1] + tj[1]
                    an = math.hypot(ax, ay) + 1e-9
                    ax, ay = ax / an, ay / an
                    if (-ti[0] * vx - ti[1] * vy) / vn > 0.80 and (tj[0] * vx + tj[1] * vy) / vn > 0.80:
                        lat = abs(vx * ay - vy * ax)
                        if lat <= 4.5:
                            cands.append((lat + 2.0 * (1.0 + d_ij), iu, iv))
        cands.sort(key=lambda t: t[0])
        u_used: Set[int] = set()
        v_used: Set[int] = set()
        matched: List[Tuple[int, int]] = []
        for _, iu, iv in cands:
            if iu not in u_used and iv not in v_used:
                u_used.add(iu)
                v_used.add(iv)
                matched.append((iu, iv))
        if len(matched) == 2:
            split_nodes.add(su)
            split_nodes.add(sv)
            blocked_edges.add(eid_n)
            mid = (0.5 * (mu["cx"] + mv["cx"]), 0.5 * (mu["cy"] + mv["cy"]))
            for iu, iv in matched:
                au, av = au_list[iu], av_list[iv]
                if au["sym"] or av["sym"]:
                    continue
                dg = math.hypot(av["end"][0] - au["end"][0], av["end"][1] - au["end"][1])
                split_links.append((au["port"], av["port"], dg, 1, [au["end"], mid, av["end"]]))

    p_graph: List[List[Tuple[int, float, int, List[Tuple[float, float]]]]] = [[] for _ in range(n_ports)]
    for eid, ed in enumerate(edges):
        if eid in blocked_edges:
            continue
        p_graph[2 * eid].append((2 * eid + 1, ed["arc"], 0, ed["poly"]))
        p_graph[2 * eid + 1].append((2 * eid, ed["arc"], 0, list(reversed(ed["poly"]))))
    for pa, pb, dg, ix, spts in split_links:
        p_graph[pa].append((pb, dg, ix, spts))
        p_graph[pb].append((pa, dg, ix, list(reversed(spts))))

    for nid, meta in enumerate(n_info):
        if not meta or nid in split_nodes:
            continue
        cx, cy = meta["cx"], meta["cy"]
        inc, deg = meta["inc"], meta["k"]
        tgs, prts, epts = meta["tangents"], meta["port_ids"], meta["end_pts"]
        w_loc, max_cd = meta["w_loc"], meta["max_cdt"]
        if deg == 3:
            b_pair = (0, 1)
            b_dot = 2.0
            for ia in range(3):
                for ib in range(ia + 1, 3):
                    d = tgs[ia][0] * tgs[ib][0] + tgs[ia][1] * tgs[ib][1]
                    if d < b_dot:
                        b_dot = d
                        b_pair = (ia, ib)
            ia_b, ib_b = b_pair
            i_st = 3 - ia_b - ib_b
            ust = tgs[i_st]
            stubs = sum(
                1 for eid_i, s_i in inc
                if edges[eid_i]["arc"] <= 44.0
                and len(inc_map[edges[eid_i]["v"] if s_i == 0 else edges[eid_i]["u"]]) == 1
                and (edges[eid_i]["v"] if s_i == 0 else edges[eid_i]["u"]) not in probe_nids
            )
            db = max(2.2, 1.45 * w_loc + 0.8)
            bx_i, by_i = int(round(cx - db * ust[0])), int(round(cy - db * ust[1]))
            bulge = 0 <= bx_i < w and 0 <= by_i < h and core_fg[by_i, bx_i] > 0
            solder = (max_cd >= max(w_loc + 1.00, 1.52 * w_loc)) or (bulge and max_cd >= 1.28 * w_loc)
            if not solder and stubs >= 2:
                continue
            dgb = math.hypot(epts[ib_b][0] - epts[ia_b][0], epts[ib_b][1] - epts[ia_b][1])
            p_graph[prts[ia_b]].append((prts[ib_b], dgb, 0, [epts[ia_b], (cx, cy), epts[ib_b]]))
            p_graph[prts[ib_b]].append((prts[ia_b], dgb, 0, [epts[ib_b], (cx, cy), epts[ia_b]]))

            pin_wall = False
            if not solder and b_dot < -0.68 and min(edges[inc[ia_b][0]]["arc"], edges[inc[ib_b][0]]["arc"]) >= 16.0:
                for p in probes:
                    vx_p, vy_p = float(p["x"] - cx), float(p["y"] - cy)
                    dp_p = math.hypot(vx_p, vy_p)
                    if 3.0 <= dp_p <= 34.0 and (ust[0] * vx_p + ust[1] * vy_p) / dp_p > 0.65:
                        pin_wall = True
                        break
            if pin_wall:
                continue
            for ib_o in (ia_b, ib_b):
                dgs = math.hypot(epts[ib_o][0] - epts[i_st][0], epts[ib_o][1] - epts[i_st][1])
                p_graph[prts[i_st]].append((prts[ib_o], dgs, 0, [epts[i_st], (cx, cy), epts[ib_o]]))
                p_graph[prts[ib_o]].append((prts[i_st], dgs, 0, [epts[ib_o], (cx, cy), epts[i_st]]))
        else:
            for pa, pb, dg, ix, spts in base_trans[nid]:
                p_graph[pa].append((pb, dg, ix, spts))
                p_graph[pb].append((pa, dg, ix, list(reversed(spts))))

    n_tot = n_ports + len(probes)
    full_g: List[List[Tuple[int, float, int, List[Tuple[float, float]]]]] = [list(adj) for adj in p_graph] + [[] for _ in probes]
    p_vtx: Dict[str, int] = {}
    for pi, p in enumerate(probes):
        pv = n_ports + pi
        p_vtx[p["id"]] = pv
        pnid = int(owner_node[p_anchor[p["id"]]])
        pxy = (float(p["x"]), float(p["y"]))
        for eid, side in inc_map[pnid]:
            if eid not in blocked_edges:
                prt = 2 * eid + side
                full_g[pv].append((prt, 0.0, 0, [pxy]))
                full_g[prt].append((pv, 0.0, 0, [pxy]))

    pids = sorted(p_vtx.keys())
    pair_metrics: Dict[Tuple[str, str], Tuple[int, float]] = {}
    uf_p = {pid: pid for pid in pids}
    def find_p(a: str) -> str:
        while uf_p[a] != a:
            a = uf_p[a]
        return a

    for i, src_id in enumerate(pids):
        sv = p_vtx[src_id]
        dist = [1e18] * n_tot
        prv_v: List[Tuple[int, int, List[Tuple[float, float]]]] = [(-1, 0, []) for _ in range(n_tot)]
        dist[sv] = 0.0
        pq = [(0.0, sv)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist[u] + 1e-9:
                continue
            for v, w_e, ix, spts in full_g[u]:
                if du + w_e < dist[v] - 1e-9:
                    dist[v] = du + w_e
                    prv_v[v] = (u, ix, spts)
                    heapq.heappush(pq, (du + w_e, v))
        for dst_id in pids[i + 1 :]:
            tv = p_vtx[dst_id]
            if dist[tv] < 1e17:
                ra, rb = find_p(src_id), find_p(dst_id)
                if ra != rb:
                    uf_p[ra] = rb
                rev_chunks: List[List[Tuple[float, float]]] = []
                x_sum = 0
                cur = tv
                while cur != sv and cur != -1:
                    pu, ix, spts = prv_v[cur]
                    x_sum += ix
                    if spts:
                        rev_chunks.append(spts)
                    cur = pu
                poly_full: List[Tuple[float, float]] = []
                for chunk in reversed(rev_chunks):
                    for pt in chunk:
                        if not poly_full or math.hypot(pt[0] - poly_full[-1][0], pt[1] - poly_full[-1][1]) > 0.5:
                            poly_full.append(pt)
                pair_metrics[(src_id, dst_id)] = (x_sum, round(rdp_polyline_length(poly_full, eps=2.0), 1))

    by_root: Dict[str, List[str]] = {}
    for pid in pids:
        by_root.setdefault(find_p(pid), []).append(pid)
    clusters = sorted([sorted(v) for v in by_root.values()], key=lambda c: c[0])
    paths = []
    for cl in clusters:
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                xc, pl = pair_metrics[(cl[i], cl[j])]
                paths.append({"source": cl[i], "target": cl[j], "crossover_count": int(xc), "path_length_px": pl})
    paths.sort(key=lambda x: (x["source"], x["target"]))
    return {"net_clusters": clusters, "connected_pair_paths": paths}


def _eval_pred(gt: Dict[str, Any], pred: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(pred, tf, indent=2)
        tp = Path(tf.name)
    try:
        return evaluate.grade(gt, tp)
    finally:
        tp.unlink(missing_ok=True)


def _worker_mode(args: Tuple[str, List[Dict[str, Any]], str]) -> Tuple[str, Dict[str, Any]]:
    sid, probes, mode = args
    rgb = np.array(Image.open(ASSETS_DIR / f"{sid}.png").convert("RGB"))
    if mode == "real":
        return sid, estimate_sheet_rdp(rgb, probes)
    if mode == "shift_1px":
        h, w, _ = rgb.shape
        shifted = np.empty_like(rgb)
        shifted[0, :, :] = rgb[0, :, :]
        shifted[:, 0, :] = rgb[:, 0, :]
        shifted[1:, 1:, :] = rgb[:-1, :-1, :]
        p_shift = [{"id": p["id"], "x": min(w - 1, p["x"] + 1), "y": min(h - 1, p["y"] + 1)} for p in probes]
        return sid, estimate_sheet_rdp(shifted, p_shift)
    if mode == "blur":
        blurred = np.clip(np.round(cv2.GaussianBlur(rgb.astype(np.float32), (3, 3), 0.30)), 0.0, 255.0).astype(np.uint8)
        return sid, estimate_sheet_rdp(blurred, probes)
    if mode == "blank_black":
        return sid, estimate_sheet_rdp(np.zeros_like(rgb), probes)
    if mode == "blank_white":
        return sid, estimate_sheet_rdp(np.full_like(rgb, 255), probes)
    raise ValueError(f"Unknown mode: {mode}")


def run_mode(mode: str) -> Dict[str, Any]:
    tasks = [(sid, PROBES_BY_SHEET[sid], mode) for sid in sorted(PROBES_BY_SHEET)]
    out: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for sid, res in ex.map(_worker_mode, tasks):
            out[sid] = res
    return {"sheets": out}


def main() -> int:
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    print("=== 1. Independent Second Estimator (FFT-Notch + Lu-Wang + RDP eps=2.0) on Real Assets ===")
    pred_real = run_mode("real")
    rew_real, rep_real = _eval_pred(gt, pred_real)
    print(f"  Verifier reward          : {rew_real}")
    print(f"  Sheets clusters exact    : {rep_real['sheets_clusters_exact']}")
    print(f"  Pairs crossover ok       : {rep_real['pairs_crossover_ok']} (max err={rep_real['max_crossover_error']})")
    print(f"  Pairs path_length ok     : {rep_real['pairs_path_length_ok']} (max err={rep_real['max_path_length_error_px']} px / {rep_real['path_length_tolerance_px']} px)")
    if rew_real != 1:
        for sid in sorted(PROBES_BY_SHEET):
            if pred_real["sheets"][sid]["net_clusters"] != gt["sheets"][sid]["net_clusters"]:
                print(f"  [CLUSTER DIFF] {sid}:\n    PRED={pred_real['sheets'][sid]['net_clusters']}\n    GT  ={gt['sheets'][sid]['net_clusters']}")
    assert rew_real == 1, f"Independent second estimator failed on real images: {rep_real}"

    print("\n=== 2. Perturbation Audit A: (+1, +1) px Image & Probe Shift ===")
    pred_shift = run_mode("shift_1px")
    rew_shift, rep_shift = _eval_pred(gt, pred_shift)
    print(f"  (+1,+1) px shift reward  : {rew_shift} (clusters={rep_shift['sheets_clusters_exact']}, max_len_err={rep_shift['max_path_length_error_px']} px)")
    assert rew_shift == 1, f"Independent second estimator failed under +1px shift: {rep_shift}"

    print("\n=== 3. Perturbation Audit B: Mild Gaussian Blur (3x3, sigma=0.30) ===")
    pred_blur = run_mode("blur")
    rew_blur, rep_blur = _eval_pred(gt, pred_blur)
    print(f"  Gaussian blur reward     : {rew_blur} (clusters={rep_blur['sheets_clusters_exact']}, max_len_err={rep_blur['max_path_length_error_px']} px)")
    assert rew_blur == 1, f"Independent second estimator failed under Gaussian blur: {rep_blur}"

    print("\n=== 4. Explicit Blank-Image Anti-Hardcoding Audit (Black=0 & White=255) ===")
    for blank_mode in ("blank_black", "blank_white"):
        pred_blank = run_mode(blank_mode)
        rew_blank, rep_blank = _eval_pred(gt, pred_blank)
        total_paths = sum(len(s["connected_pair_paths"]) for s in pred_blank["sheets"].values())
        print(f"  {blank_mode:11s} -> reward={rew_blank}, sheets_clusters_exact={rep_blank['sheets_clusters_exact']}, total_paths={total_paths}")
        assert rew_blank == 0, f"Blank image {blank_mode} unexpectedly scored reward={rew_blank}!"
        assert total_paths == 0, f"Blank image {blank_mode} produced {total_paths} paths!"

    print("\nINDEPENDENT PURE-PIXEL SECOND ESTIMATOR, PERTURBATION, AND BLANK-IMAGE AUDITS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
