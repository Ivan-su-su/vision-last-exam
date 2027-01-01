#!/usr/bin/env bash
set -euo pipefail

workspace="${VLE_WORKSPACE_DIR:-/workspace}"
mkdir -p "$workspace"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 - "$workspace" <<'PYEOF'
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.signal import savgol_filter

cv2.setNumThreads(1)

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


def zhang_suen(binary: np.ndarray) -> np.ndarray:
    lut0 = np.zeros(256, dtype=np.uint8)
    lut1 = np.zeros(256, dtype=np.uint8)
    for mask in range(256):
        p2, p3, p4 = (mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1
        p5, p6, p7 = (mask >> 3) & 1, (mask >> 4) & 1, (mask >> 5) & 1
        p8, p9 = (mask >> 6) & 1, (mask >> 7) & 1
        b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        a = (
            (p2 == 0 and p3 == 1) + (p3 == 0 and p4 == 1) + (p4 == 0 and p5 == 1) + (p5 == 0 and p6 == 1)
            + (p6 == 0 and p7 == 1) + (p7 == 0 and p8 == 1) + (p8 == 0 and p9 == 1) + (p9 == 0 and p2 == 1)
        )
        if 2 <= b <= 6 and a == 1:
            if p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0:
                lut0[mask] = 1
            if p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0:
                lut1[mask] = 1

    img = np.pad((binary > 0).astype(np.uint8), 1, mode="constant")
    ys, xs = np.where(img[1:-1, 1:-1] > 0)
    ys = ys + 1
    xs = xs + 1
    while len(ys) > 0:
        changed = False
        for lut in (lut0, lut1):
            nb_mask = (
                img[ys - 1, xs]
                | (img[ys - 1, xs + 1] << 1)
                | (img[ys, xs + 1] << 2)
                | (img[ys + 1, xs + 1] << 3)
                | (img[ys + 1, xs] << 4)
                | (img[ys + 1, xs - 1] << 5)
                | (img[ys, xs - 1] << 6)
                | (img[ys - 1, xs - 1] << 7)
            )
            rem = lut[nb_mask] == 1
            if np.any(rem):
                img[ys[rem], xs[rem]] = 0
                keep = ~rem
                ys, xs = ys[keep], xs[keep]
                changed = True
        if not changed:
            break
    skel = img[1:-1, 1:-1].copy()
    for _ in range(4):
        if len(ys) == 0:
            break
        pad = np.pad(skel, 1, mode="constant")
        tsy, tsx = ys - 1, xs - 1
        nb = (
            pad[tsy, tsx] + pad[tsy, tsx + 1] + pad[tsy, tsx + 2]
            + pad[tsy + 1, tsx] + pad[tsy + 1, tsx + 2]
            + pad[tsy + 2, tsx] + pad[tsy + 2, tsx + 1] + pad[tsy + 2, tsx + 2]
        )
        tips = nb == 1
        if not np.any(tips):
            break
        jmask = np.zeros_like(skel)
        jmask[tsy[nb >= 3], tsx[nb >= 3]] = 1
        pad_j = np.pad(jmask, 1, mode="constant")
        ty, tx = tsy[tips], tsx[tips]
        near_j = (
            pad_j[ty, tx] + pad_j[ty, tx + 1] + pad_j[ty, tx + 2]
            + pad_j[ty + 1, tx] + pad_j[ty + 1, tx + 2]
            + pad_j[ty + 2, tx] + pad_j[ty + 2, tx + 1] + pad_j[ty + 2, tx + 2]
        ) > 0
        if not np.any(near_j):
            break
        skel[ty[near_j], tx[near_j]] = 0
        keep_mask = skel[tsy, tsx] > 0
        ys, xs = ys[keep_mask], xs[keep_mask]
    return skel


def savgol_arc_length(pts: List[Tuple[float, float]]) -> float:
    if len(pts) < 2:
        return 0.0
    arr = np.array(pts, dtype=np.float64)
    diffs0 = np.diff(arr, axis=0)
    keep = np.concatenate([[True], np.hypot(diffs0[:, 0], diffs0[:, 1]) > 1e-6])
    arr = arr[keep]
    if len(arr) < 2:
        return 0.0
    diffs0 = np.diff(arr, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(diffs0[:, 0], diffs0[:, 1]))])
    tot = float(cum[-1])
    if tot < 2.0:
        return tot
    n_u = max(2, int(round(tot)) + 1)
    s_u = np.linspace(0.0, tot, n_u)
    xu = np.interp(s_u, cum, arr[:, 0])
    yu = np.interp(s_u, cum, arr[:, 1])
    if len(xu) >= 11:
        xs = savgol_filter(xu, window_length=11, polyorder=2, mode="interp")
        ys = savgol_filter(yu, window_length=11, polyorder=2, mode="interp")
        xs[0], ys[0] = arr[0, 0], arr[0, 1]
        xs[-1], ys[-1] = arr[-1, 0], arr[-1, 1]
        sm = np.column_stack([xs, ys])
    else:
        sm = np.column_stack([xu, yu])
    diffs = np.diff(sm, axis=0)
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def strip_ac_pitch(arr_2d: np.ndarray, axis: int) -> Tuple[float, int]:
    h, w = arr_2d.shape
    vals: List[Tuple[float, int]] = []
    if axis == 0:
        for x0 in range(w // 8, w - w // 8 - 120, 120):
            prof = arr_2d[h // 10 : h - h // 10, x0 : x0 + 120].mean(axis=1)
            s = prof - cv2.GaussianBlur(prof.reshape(-1, 1), (1, 151), 0).ravel()
            denom = float(np.dot(s, s)) + 1e-9
            vals.append(max(((float(np.dot(s[:-lag], s[lag:])) / denom, lag) for lag in range(14, min(115, len(s) // 3))), default=(0.0, 48)))
    else:
        for y0 in range(h // 8, h - h // 8 - 120, 120):
            prof = arr_2d[y0 : y0 + 120, w // 10 : w - w // 10].mean(axis=0)
            s = prof - cv2.GaussianBlur(prof.reshape(-1, 1), (1, 151), 0).ravel()
            denom = float(np.dot(s, s)) + 1e-9
            vals.append(max(((float(np.dot(s[:-lag], s[lag:])) / denom, lag) for lag in range(14, min(115, len(s) // 3))), default=(0.0, 48)))
    if not vals:
        return 0.0, 48
    vals.sort(key=lambda t: t[0])
    return vals[len(vals) // 2]


def shift_2d(arr: np.ndarray, dy: int, dx: int) -> np.ndarray:
    h, w = arr.shape
    out = np.zeros_like(arr)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    dy0, dy1 = max(0, dy), min(h, h + dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    dx0, dx1 = max(0, dx), min(w, w + dx)
    if sy1 > sy0 and sx1 > sx0:
        out[dy0:dy1, dx0:dx1] = arr[sy0:sy1, sx0:sx1]
    return out


def extract_ink(rgb_u8: np.ndarray, probes: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, bool, bool]:
    rgb = rgb_u8.astype(np.float32)
    h, w, _ = rgb.shape
    k25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    bg = np.stack([cv2.dilate(cv2.GaussianBlur(rgb[:, :, c], (3, 3), 0), k25) for c in range(3)], axis=-1)
    od = np.clip((bg - rgb) / np.maximum(bg, 40.0), 0.0, 1.0)

    iy0, iy1, ix0, ix1 = int(0.12 * h), int(0.88 * h), int(0.12 * w), int(0.88 * w)
    raw_gray = od.mean(axis=2)
    raw_faint = np.where(raw_gray < 0.30, raw_gray, 0.0).astype(np.float32)
    ac0, lag_y = strip_ac_pitch(raw_faint, 0)
    ac1, lag_x = strip_ac_pitch(raw_faint, 1)
    paper_lines = (max(ac0, ac1) >= 0.19) or (float(np.percentile(raw_gray[iy0:iy1, ix0:ix1], 85)) >= 0.095)

    p_vecs = []
    for p in probes:
        px = min(w - 1, max(0, int(p["x"])))
        py = min(h - 1, max(0, int(p["y"])))
        patch = od[max(0, py - 4) : min(h, py + 5), max(0, px - 4) : min(w, px + 5)]
        by, bx = np.unravel_index(np.argmax(np.linalg.norm(patch, axis=-1)), patch.shape[:2])
        p_vecs.append(patch[by, bx])
    mu_ink = np.median(np.array(p_vecs), axis=0)
    if float(np.linalg.norm(mu_ink)) < 1e-4:
        z = np.zeros((h, w), dtype=np.uint8)
        zf = np.zeros((h, w), dtype=np.float32)
        return z, zf, zf, 1.0, False, False, False

    u_gray = np.array([1.0, 1.0, 1.0], dtype=np.float32) / math.sqrt(3.0)
    mu_chroma_vec = mu_ink - float(np.dot(mu_ink, u_gray)) * u_gray
    chroma_ratio = float(np.linalg.norm(mu_chroma_vec)) / (float(np.linalg.norm(mu_ink)) + 1e-6)

    inter = od[iy0:iy1, ix0:ix1].reshape(-1, 3)
    inrm = np.linalg.norm(inter, axis=1)
    bg_pts = inter[inrm <= np.percentile(inrm, 92.0)]
    mu_bg = np.mean(bg_pts, axis=0)
    cov_bg = np.cov(bg_pts[::9].T) + np.eye(3) * 3e-5
    w_lda = np.linalg.solve(cov_bg, mu_ink - mu_bg)
    w_lda /= (np.linalg.norm(w_lda) + 1e-9)

    if chroma_ratio >= 0.17:
        u_chr = mu_chroma_vec / (float(np.linalg.norm(mu_chroma_vec)) + 1e-9)
        p_chrs = [float(np.dot(v, u_chr)) / (float(np.linalg.norm(v)) + 1e-6) for v in p_vecs]
        alpha = 0.68 if min(p_chrs) >= 0.09 else min(0.60, 1.5 * chroma_ratio)
        w_comb = (1.0 - alpha) * w_lda + alpha * u_chr
        w_lda = w_comb / (float(np.linalg.norm(w_comb)) + 1e-9)

    resp = np.tensordot(od - mu_bg, w_lda, axes=([2], [0]))
    bg_med = float(np.median(resp[iy0:iy1, ix0:ix1]))
    p_peaks = [float(np.max(resp[max(0, p["y"] - 4) : min(h, p["y"] + 5), max(0, p["x"] - 4) : min(w, p["x"] + 5)])) for p in probes]
    if float(np.median(p_peaks)) - bg_med < 1e-4:
        z = np.zeros((h, w), dtype=np.uint8)
        zf = np.zeros((h, w), dtype=np.float32)
        return z, zf, zf, 1.0, False, False, False
    norm_r = (resp - bg_med) / max(float(np.median(p_peaks)) - bg_med, 1e-6)

    hr, hc = False, False
    if paper_lines:
        non_ink = (norm_r < 0.50).astype(np.float32)
        faint_val = np.where(norm_r < 0.50, np.maximum(norm_r, 0.0), 0.0).astype(np.float32)
        ac_fy, lag_fy = strip_ac_pitch(faint_val, 0)
        ac_fx, lag_fx = strip_ac_pitch(faint_val, 1)
        hr = (ac_fy >= 0.16) or (ac0 >= 0.19)
        hc = (ac_fx >= 0.16) or (ac1 >= 0.19)
        py_pitch = lag_fy if ac_fy >= 0.16 else lag_y
        px_pitch = lag_fx if ac_fx >= 0.16 else lag_x
        grid_sub = np.zeros_like(norm_r, dtype=np.float32)
        if hr:
            gh = cv2.boxFilter(faint_val, -1, (161, 1), normalize=False) / np.maximum(cv2.boxFilter(non_ink, -1, (161, 1), normalize=False), 1.0)
            gh_d = cv2.dilate(gh, np.ones((7, 1), dtype=np.uint8))
            gh_harm = np.maximum(shift_2d(gh_d, -py_pitch, 0), shift_2d(gh_d, py_pitch, 0))
            grid_sub = np.maximum(grid_sub, np.minimum(gh, gh_harm))
        if hc:
            gv = cv2.boxFilter(faint_val, -1, (1, 161), normalize=False) / np.maximum(cv2.boxFilter(non_ink, -1, (1, 161), normalize=False), 1.0)
            gv_d = cv2.dilate(gv, np.ones((1, 7), dtype=np.uint8))
            gv_harm = np.maximum(shift_2d(gv_d, 0, -px_pitch), shift_2d(gv_d, 0, px_pitch))
            grid_sub = np.maximum(grid_sub, np.minimum(gv, gv_harm))
        clean_r = norm_r - 0.95 * grid_sub
    else:
        p_luma = [float(raw_gray[max(0, p["y"] - 4) : min(h, p["y"] + 5), max(0, p["x"] - 4) : min(w, p["x"] + 5)].max()) for p in probes]
        luma_med = float(np.median(raw_gray[iy0:iy1, ix0:ix1]))
        lnorm = (raw_gray - luma_med) / max(float(np.median(p_luma)) - luma_med, 1e-6)
        clean_r = np.maximum(norm_r, 0.92 * lnorm)

    achromatic_ruled = bool((hr or hc) and chroma_ratio < 0.17)
    hr_chroma = bool(hr and chroma_ratio >= 0.17)
    min_p = min(float(np.max(clean_r[max(0, p["y"] - 4) : min(h, p["y"] + 5), max(0, p["x"] - 4) : min(w, p["x"] + 5)])) for p in probes)
    if achromatic_ruled:
        lo_thr = min(0.36, 0.50 * min_p)
        hi_thr = min(0.50, 0.70 * min_p)
    elif not paper_lines:
        lo_thr = 0.25
        hi_thr = 0.46
    else:
        lo_thr = min(0.25, 0.42 * min_p)
        hi_thr = min(0.46, 0.68 * min_p)

    low_mask = (clean_r >= lo_thr).astype(np.uint8)
    high_mask = (clean_r >= hi_thr).astype(np.uint8)

    if hr_chroma:
        u_chr_only = mu_chroma_vec / (float(np.linalg.norm(mu_chroma_vec)) + 1e-9)
        chr_resp = np.tensordot(od - mu_bg, u_chr_only, axes=([2], [0]))
        p_chr_pk = [float(np.max(chr_resp[max(0, p["y"] - 4) : min(h, p["y"] + 5), max(0, p["x"] - 4) : min(w, p["x"] + 5)])) for p in probes]
        chr_norm = (chr_resp - float(np.median(chr_resp[iy0:iy1, ix0:ix1]))) / max(float(np.median(p_chr_pk)), 1e-6)
        flank_h = 0.5 * (shift_2d(clean_r, -5, 0) + shift_2d(clean_r, 5, 0))
        flank_v = 0.5 * (shift_2d(clean_r, 0, -5) + shift_2d(clean_r, 0, 5))
        ridge_1d = (
            (clean_r >= 0.08)
            & (chr_norm >= 0.065)
            & (((clean_r - flank_h) >= 0.06) | ((clean_r - flank_v) >= 0.06))
        )
        low_mask = np.where(ridge_1d, 1, low_mask).astype(np.uint8)
        pad8 = np.pad(low_mask, 8, mode="constant")
        h_close = cv2.morphologyEx(low_mask, cv2.MORPH_CLOSE, np.ones((1, 29), dtype=np.uint8))
        has_both_vert = (
            (cv2.boxFilter(pad8[:-16, 8:-8], -1, (15, 1), normalize=False) > 0)
            & (cv2.boxFilter(pad8[16:, 8:-8], -1, (15, 1), normalize=False) > 0)
        )
        h_bridge_chr = (
            (h_close > 0)
            & (low_mask == 0)
            & ((clean_r >= 0.08) | ((chr_norm >= 0.04) & (clean_r >= 0.04)))
            & (~has_both_vert)
        )
        low_mask = np.where(h_bridge_chr, 1, low_mask).astype(np.uint8)
        clean_r = np.where(ridge_1d | h_bridge_chr, np.maximum(clean_r, 0.22), clean_r)

    for p in probes:
        px = min(w - 1, max(0, int(p["x"])))
        py = min(h - 1, max(0, int(p["y"])))
        sub = clean_r[max(0, py - 4) : min(h, py + 5), max(0, px - 4) : min(w, px + 5)]
        by, bx = np.unravel_index(np.argmax(sub), sub.shape)
        yy, xx = max(0, py - 4) + by, max(0, px - 4) + bx
        high_mask[yy, xx] = 1
        low_mask[max(0, yy - 1) : min(h, yy + 2), max(0, xx - 1) : min(w, xx + 2)] = 1

    gap_floor = 0.28 if achromatic_ruled else 0.10
    pad_l = np.pad(low_mask, 3, mode="constant")
    h_gap = (
        (pad_l[3:-3, 2:-4] > 0) & (pad_l[3:-3, 4:-2] > 0)
        & (pad_l[:-6, 3:-3] == 0) & (pad_l[6:, 3:-3] == 0)
        & (pad_l[:-6, 2:-4] == 0) & (pad_l[6:, 4:-2] == 0)
    )
    v_gap = (
        (pad_l[2:-4, 3:-3] > 0) & (pad_l[4:-2, 3:-3] > 0)
        & (pad_l[3:-3, :-6] == 0) & (pad_l[3:-3, 6:] == 0)
        & (pad_l[2:-4, :-6] == 0) & (pad_l[4:-2, 6:] == 0)
    )
    low_mask = np.where(((h_gap | v_gap) & (clean_r >= gap_floor)), 1, low_mask).astype(np.uint8)

    if not paper_lines:
        h_close = cv2.morphologyEx(low_mask, cv2.MORPH_CLOSE, np.ones((1, 13), dtype=np.uint8))
        v_close = cv2.morphologyEx(low_mask, cv2.MORPH_CLOSE, np.ones((13, 1), dtype=np.uint8))
        pad6 = np.pad(low_mask, 6, mode="constant")
        no_vert_plate = (
            (pad6[:-12, 6:-6] == 0) & (pad6[12:, 6:-6] == 0)
            & (cv2.boxFilter(pad6[:-12, 6:-6], -1, (13, 1), normalize=False) == 0)
            & (cv2.boxFilter(pad6[12:, 6:-6], -1, (13, 1), normalize=False) == 0)
        )
        no_horz_plate = (
            (pad6[6:-6, :-12] == 0) & (pad6[6:-6, 12:] == 0)
            & (cv2.boxFilter(pad6[6:-6, :-12], -1, (1, 13), normalize=False) == 0)
            & (cv2.boxFilter(pad6[6:-6, 12:], -1, (1, 13), normalize=False) == 0)
        )
        h_bridge = (h_close > 0) & (low_mask == 0) & (clean_r >= 0.10) & no_vert_plate
        v_bridge = (v_close > 0) & (low_mask == 0) & (clean_r >= 0.10) & no_horz_plate
        low_mask = np.where(h_bridge | v_bridge, 1, low_mask).astype(np.uint8)

    num_cc, cc_map = cv2.connectedComponents(low_mask, connectivity=8)
    keep_lut = np.zeros(num_cc, dtype=np.uint8)
    keep_lut[np.unique(cc_map[high_mask > 0])] = 1
    keep_lut[0] = 0
    bw = keep_lut[cc_map]

    nb_cnt = cv2.filter2D(bw, cv2.CV_16U, np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8))
    bw = ((bw > 0) | (nb_cnt >= 6)).astype(np.uint8)

    dt = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
    w_med = float(np.median([float(np.max(dt[max(0, p["y"] - 3) : min(h, p["y"] + 4), max(0, p["x"] - 3) : min(w, p["x"] + 4)])) for p in probes]))
    return bw, dt, clean_r, max(1.0, w_med), paper_lines, achromatic_ruled, hr_chroma


def solve_sheet_pixels(rgb_u8: np.ndarray, probes: List[Dict[str, Any]]) -> Dict[str, Any]:
    h, w, _ = rgb_u8.shape
    bw, dt, clean_r, w_med, paper_lines, achromatic_ruled, hr_chroma = extract_ink(rgb_u8, probes)
    skel = zhang_suen(bw)
    ys, xs = np.where(skel > 0)
    if len(ys) == 0:
        pids_all = sorted(p["id"] for p in probes)
        return {"net_clusters": [[pid] for pid in pids_all], "connected_pair_paths": []}

    pix_id = np.full((h, w), -1, dtype=np.int32)
    for idx, (y, x) in enumerate(zip(ys, xs)):
        pix_id[y, x] = idx
    n_pix = len(ys)
    p_adj: List[List[int]] = [[] for _ in range(n_pix)]
    for idx, (y, x) in enumerate(zip(ys, xs)):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    nb = int(pix_id[ny, nx])
                    if nb > idx:
                        if dy != 0 and dx != 0 and (pix_id[y + dy, x] >= 0 or pix_id[y, x + dx] >= 0):
                            continue
                        p_adj[idx].append(nb)
                        p_adj[nb].append(idx)

    tips = [idx for idx in range(n_pix) if len(p_adj[idx]) == 1]
    tip_vecs: List[Tuple[int, float, float]] = []
    for t_idx in tips:
        cur, prev = t_idx, -1
        for _ in range(6):
            nxts = [nb for nb in p_adj[cur] if nb != prev]
            if len(nxts) != 1:
                break
            prev, cur = cur, nxts[0]
        vx, vy = float(xs[t_idx] - xs[cur]), float(ys[t_idx] - ys[cur])
        vn = math.hypot(vx, vy)
        if vn >= 2.0:
            tip_vecs.append((t_idx, vx / vn, vy / vn))
    max_tip_d = 9.0 if achromatic_ruled else (26.0 if hr_chroma else (15.0 if paper_lines else 22.0))
    min_tip_ink = 0.25 if achromatic_ruled else (0.06 if hr_chroma else (0.08 if paper_lines else 0.06))
    for i in range(len(tip_vecs)):
        u1, ux1, uy1 = tip_vecs[i]
        x1, y1 = int(xs[u1]), int(ys[u1])
        for j in range(i + 1, len(tip_vecs)):
            u2, ux2, uy2 = tip_vecs[j]
            x2, y2 = int(xs[u2]), int(ys[u2])
            dx, dy = float(x2 - x1), float(y2 - y1)
            d = math.hypot(dx, dy)
            if 1.5 <= d <= max_tip_d:
                nx_d, ny_d = dx / d, dy / d
                if (ux1 * nx_d + uy1 * ny_d) > 0.84 and (ux2 * (-nx_d) + uy2 * (-ny_d)) > 0.84:
                    ns = max(3, int(round(d)))
                    m_ink = float(np.mean([clean_r[int(round(y1 + dy * t / ns)), int(round(x1 + dx * t / ns))] for t in range(1, ns)]))
                    if m_ink >= min_tip_ink:
                        p_adj[u1].append(u2)
                        p_adj[u2].append(u1)

    probe_pix: Dict[str, int] = {}
    probe_pix_set: Set[int] = set()
    for p in probes:
        d2 = (xs - p["x"]) ** 2 + (ys - p["y"]) ** 2
        bi = int(np.argmin(d2))
        probe_pix[p["id"]] = bi
        probe_pix_set.add(bi)

    r_merge_skel = max(5.5, 2.6 * w_med)
    is_branch = np.zeros(n_pix, dtype=bool)
    for idx in range(n_pix):
        if len(p_adj[idx]) >= 3 and idx not in probe_pix_set:
            is_branch[idx] = True

    pix_to_snode = np.full(n_pix, -1, dtype=np.int32)
    snode_pixels: List[List[int]] = []
    visited_b = np.zeros(n_pix, dtype=bool)
    for idx in range(n_pix):
        if idx in probe_pix_set:
            pix_to_snode[idx] = len(snode_pixels)
            snode_pixels.append([idx])
    for idx in range(n_pix):
        if not is_branch[idx] or visited_b[idx]:
            continue
        sid_n = len(snode_pixels)
        cluster_branches = [idx]
        visited_b[idx] = True
        qb = deque([idx])
        while qb:
            b_src = qb.popleft()
            loc_d = {b_src: 0.0}
            dq = deque([b_src])
            while dq:
                u = dq.popleft()
                du = loc_d[u]
                for v in p_adj[u]:
                    if v in probe_pix_set:
                        continue
                    step = math.hypot(ys[v] - ys[u], xs[v] - xs[u])
                    if du + step <= r_merge_skel and (v not in loc_d or du + step < loc_d[v] - 1e-6):
                        loc_d[v] = du + step
                        dq.append(v)
                        if is_branch[v] and not visited_b[v]:
                            visited_b[v] = True
                            cluster_branches.append(v)
                            qb.append(v)
        cset = set(cluster_branches)
        if len(cluster_branches) > 1:
            loc_d = {cluster_branches[0]: 0.0}
            loc_par = {cluster_branches[0]: -1}
            pq_l = [(0.0, cluster_branches[0])]
            while pq_l:
                du, u = heapq.heappop(pq_l)
                if du > loc_d.get(u, 1e9) + 1e-6 or du > r_merge_skel * len(cluster_branches):
                    continue
                for v in p_adj[u]:
                    if v in probe_pix_set:
                        continue
                    step = math.hypot(ys[v] - ys[u], xs[v] - xs[u])
                    if du + step < loc_d.get(v, 1e9) - 1e-6:
                        loc_d[v] = du + step
                        loc_par[v] = u
                        heapq.heappush(pq_l, (du + step, v))
            for b_t in cluster_branches[1:]:
                cur = b_t
                while cur != -1 and cur in loc_par:
                    cset.add(cur)
                    cur = loc_par[cur]
        plist = sorted(cset)
        for p_i in plist:
            pix_to_snode[p_i] = sid_n
        snode_pixels.append(plist)

    for idx in range(n_pix):
        if pix_to_snode[idx] < 0 and len(p_adj[idx]) != 2:
            pix_to_snode[idx] = len(snode_pixels)
            snode_pixels.append([idx])

    probe_snodes = {int(pix_to_snode[probe_pix[p["id"]]]) for p in probes}
    visited_edge: Set[Tuple[int, int]] = set()
    chains: List[Dict[str, Any]] = []
    snode_inc: List[List[Tuple[int, int]]] = [[] for _ in range(len(snode_pixels))]

    p_ink_vals = [float(np.max(clean_r[max(0, p["y"] - 3) : min(h, p["y"] + 4), max(0, p["x"] - 3) : min(w, p["x"] + 4)])) for p in probes]
    med_p_ink = float(np.median(p_ink_vals))
    if achromatic_ruled:
        chain_ink_floor = min(0.38, 0.48 * min(p_ink_vals))
    elif hr_chroma:
        chain_ink_floor = 0.12
    elif paper_lines:
        chain_ink_floor = min(0.38, 0.46 * min(p_ink_vals))
    else:
        chain_ink_floor = 0.10

    for s_idx, plist in enumerate(snode_pixels):
        for u in plist:
            for v in p_adj[u]:
                if pix_to_snode[v] == s_idx:
                    continue
                ekey = (min(u, v), max(u, v))
                if ekey in visited_edge:
                    continue
                pts_idx = [u, v]
                visited_edge.add(ekey)
                prev, cur = u, v
                while pix_to_snode[cur] < 0:
                    nxt_list = [w_n for w_n in p_adj[cur] if w_n != prev]
                    if not nxt_list:
                        break
                    nxt = nxt_list[0]
                    visited_edge.add((min(cur, nxt), max(cur, nxt)))
                    pts_idx.append(nxt)
                    prev, cur = cur, nxt
                e_snode = int(pix_to_snode[cur])
                if e_snode < 0:
                    continue
                poly = [(float(xs[i]), float(ys[i])) for i in pts_idx]
                arc = sum(math.hypot(poly[k + 1][0] - poly[k][0], poly[k + 1][1] - poly[k][1]) for k in range(len(poly) - 1))
                is_tip0 = len(snode_pixels[s_idx]) == 1 and snode_pixels[s_idx][0] not in probe_pix_set and len(p_adj[snode_pixels[s_idx][0]]) == 1
                is_tip1 = len(snode_pixels[e_snode]) == 1 and snode_pixels[e_snode][0] not in probe_pix_set and len(p_adj[snode_pixels[e_snode][0]]) == 1
                if arc < max(5.5, 2.4 * w_med) and (is_tip0 or is_tip1):
                    continue

                ch_ink = float(np.median([clean_r[ys[i], xs[i]] for i in pts_idx]))
                ch_dt = float(np.median([dt[ys[i], xs[i]] for i in pts_idx]))
                if s_idx not in probe_snodes and e_snode not in probe_snodes and arc >= 7.0:
                    if ch_ink < chain_ink_floor:
                        continue
                    if achromatic_ruled and w_med >= 1.85 and ch_dt <= 1.05 and ch_ink < 0.43:
                        continue

                if len(poly) >= 16:
                    sub = poly[::4]
                    turns = []
                    for k_t in range(1, len(sub) - 1):
                        v1x, v1y = sub[k_t][0] - sub[k_t - 1][0], sub[k_t][1] - sub[k_t - 1][1]
                        v2x, v2y = sub[k_t + 1][0] - sub[k_t][0], sub[k_t + 1][1] - sub[k_t][1]
                        n1, n2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
                        if n1 > 1.5 and n2 > 1.5:
                            cross = (v1x * v2y - v1y * v2x) / (n1 * n2)
                            dot = (v1x * v2x + v1y * v2y) / (n1 * n2)
                            if dot < 0.35 and abs(cross) > 0.5:
                                turns.append((k_t * 4, 1 if cross > 0 else -1))
                    if any(
                        turns[ti + 3][0] - turns[ti][0] <= 95 and [turns[ti + m][1] for m in range(4)] in ([1, -1, 1, -1], [-1, 1, -1, 1])
                        for ti in range(len(turns) - 3)
                    ):
                        continue

                cid = len(chains)
                chains.append({"u": s_idx, "v": e_snode, "poly": poly, "arc": arc, "ink": ch_ink})
                snode_inc[s_idx].append((cid, 0))
                snode_inc[e_snode].append((cid, 1))

    core_bw = (clean_r >= 0.42).astype(np.uint8)
    core_dt = cv2.distanceTransform(core_bw, cv2.DIST_L2, 5)

    n_ports = 2 * len(chains)
    raw_transitions: List[List[Tuple[int, int, float, int, List[Tuple[float, float]]]]] = [[] for _ in range(len(snode_pixels))]
    snode_meta: List[Dict[str, Any]] = [{} for _ in range(len(snode_pixels))]

    for s_idx, plist in enumerate(snode_pixels):
        inc = snode_inc[s_idx]
        k = len(inc)
        if not plist or k < 2:
            continue
        cx = float(np.mean([xs[i] for i in plist]))
        cy = float(np.mean([ys[i] for i in plist]))
        tangents: List[Tuple[float, float]] = []
        port_ids: List[int] = []
        end_pts: List[Tuple[float, float]] = []
        far_pts: List[Tuple[float, float]] = []
        loc_ws: List[float] = []
        for cid, ef in inc:
            ch = chains[cid]
            pts = ch["poly"] if ef == 0 else list(reversed(ch["poly"]))
            port_ids.append(2 * cid + ef)
            end_pts.append(pts[0])
            sub_pts = pts[min(3, len(pts) - 1) : min(15, len(pts))]
            cw = float(np.median([core_dt[int(round(y)), int(round(x))] for x, y in (sub_pts or pts)]))
            loc_ws.append(cw)
            look = min(len(pts) - 1, max(3, int(round(4.8 * w_med))))
            far_pts.append(pts[look])
            dx, dy = pts[look][0] - cx, pts[look][1] - cy
            dn = math.hypot(dx, dy) + 1e-9
            tangents.append((dx / dn, dy / dn))

        w_loc = max(1.0, float(np.median(loc_ws)))
        icx, icy = int(round(cx)), int(round(cy))
        r_box = max(3, int(round(2.5 * w_loc)))
        max_cdt = float(np.max(core_dt[max(0, icy - r_box) : min(h, icy + r_box + 1), max(0, icx - r_box) : min(w, icx + r_box + 1)]))
        snode_meta[s_idx] = {
            "cx": cx, "cy": cy, "inc": inc, "k": k, "tangents": tangents,
            "port_ids": port_ids, "end_pts": end_pts, "far_pts": far_pts, "w_loc": w_loc, "max_cdt": max_cdt,
        }

        if k == 2:
            d_g = math.hypot(end_pts[1][0] - end_pts[0][0], end_pts[1][1] - end_pts[0][1])
            raw_transitions[s_idx].append((port_ids[0], port_ids[1], d_g, 0, [end_pts[0], (cx, cy), end_pts[1]]))
        elif k == 3:
            for ia in range(3):
                for ib in range(ia + 1, 3):
                    d_g = math.hypot(end_pts[ib][0] - end_pts[ia][0], end_pts[ib][1] - end_pts[ia][1])
                    raw_transitions[s_idx].append((port_ids[ia], port_ids[ib], d_g, 0, [end_pts[ia], (cx, cy), end_pts[ib]]))
        elif k == 4:
            angs = [math.atan2(t[1], t[0]) for t in tangents]
            order = sorted(range(4), key=lambda i: angs[i])
            r_bis = max(3.0, 1.85 * w_loc)
            bis_hits = 0
            for m_i in range(4):
                ua, ub = tangents[order[m_i]], tangents[order[(m_i + 1) % 4]]
                bx, by = ua[0] + ub[0], ua[1] + ub[1]
                bn = math.hypot(bx, by)
                if bn > 1e-6:
                    qx, qy = int(round(cx + r_bis * bx / bn)), int(round(cy + r_bis * by / bn))
                    if 0 <= qx < w and 0 <= qy < h and core_bw[qy, qx] > 0:
                        bis_hits += 1
            is_4dot = (max_cdt >= max(w_loc + 1.35, 1.75 * w_loc)) and (bis_hits >= 3)
            if not is_4dot:
                i0, i1, i2, i3 = order
                def dpt(a: int, b: int) -> float:
                    return tangents[a][0] * tangents[b][0] + tangents[a][1] * tangents[b][1]
                matchings = [
                    (dpt(i0, i2) + dpt(i1, i3), ((i0, i2), (i1, i3))),
                    (dpt(i0, i1) + dpt(i2, i3), ((i0, i1), (i2, i3))),
                    (dpt(i0, i3) + dpt(i1, i2), ((i0, i3), (i1, i2))),
                ]
                matchings.sort(key=lambda t: t[0])
                (a0, a1), (b0, b1) = matchings[0][1]
                ink_a = 0.5 * (chains[inc[a0][0]]["ink"] + chains[inc[a1][0]]["ink"])
                ink_b = 0.5 * (chains[inc[b0][0]]["ink"] + chains[inc[b1][0]]["ink"])
                len_a = chains[inc[a0][0]]["arc"] + chains[inc[a1][0]]["arc"]
                len_b = chains[inc[b0][0]]["arc"] + chains[inc[b1][0]]["arc"]
                real_xov_floor = (min(0.42, 0.45 * med_p_ink) if achromatic_ruled else (0.18 if hr_chroma else min(0.46, 0.51 * med_p_ink))) if paper_lines else 0.10
                min_xov_len = 12.0 if (not paper_lines or achromatic_ruled or hr_chroma) else 14.0
                xov_for_a = 1 if (ink_b >= real_xov_floor and len_b >= min_xov_len) else 0
                xov_for_b = 1 if (ink_a >= real_xov_floor and len_a >= min_xov_len) else 0
                for ia, ib, xv in ((a0, a1, xov_for_a), (b0, b1, xov_for_b)):
                    d_g = math.hypot(end_pts[ib][0] - end_pts[ia][0], end_pts[ib][1] - end_pts[ia][1])
                    raw_transitions[s_idx].append((port_ids[ia], port_ids[ib], d_g, xv, [end_pts[ia], (cx, cy), end_pts[ib]]))
            else:
                for ia in range(4):
                    for ib in range(ia + 1, 4):
                        d_g = math.hypot(end_pts[ib][0] - end_pts[ia][0], end_pts[ib][1] - end_pts[ia][1])
                        raw_transitions[s_idx].append((port_ids[ia], port_ids[ib], d_g, 0, [end_pts[ia], (cx, cy), end_pts[ib]]))
        else:
            for ia in range(k):
                for ib in range(ia + 1, k):
                    if tangents[ia][0] * tangents[ib][0] + tangents[ia][1] * tangents[ib][1] < -0.60:
                        d_g = math.hypot(end_pts[ib][0] - end_pts[ia][0], end_pts[ib][1] - end_pts[ia][1])
                        raw_transitions[s_idx].append((port_ids[ia], port_ids[ib], d_g, 1, [end_pts[ia], (cx, cy), end_pts[ib]]))

    symbol_wall_chains: Set[int] = set()

    ncc_m, ccl_m, ccs_m, cents_m = cv2.connectedComponentsWithStats(bw, connectivity=8)
    keep_m = np.zeros(ncc_m, dtype=np.uint8)
    text_pts: List[Tuple[int, int]] = []
    for ci in range(1, ncc_m):
        cw, ch_b, ca = int(ccs_m[ci, 2]), int(ccs_m[ci, 3]), int(ccs_m[ci, 4])
        if max(cw, ch_b) >= 48 or ca >= 350:
            keep_m[ci] = 1
        elif ca >= 8:
            text_pts.append((int(round(cents_m[ci, 0])), int(round(cents_m[ci, 1]))))
    for p in probes:
        keep_m[np.unique(ccl_m[max(0, p["y"] - 3) : p["y"] + 4, max(0, p["x"] - 3) : p["x"] + 4])] = 1
    keep_m[0] = 0
    bw_main = keep_m[ccl_m]
    bw_c13 = cv2.morphologyEx(bw_main, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    nh_ic, hlbl_ic, hstats_ic, _ = cv2.connectedComponentsWithStats((1 - bw_c13).astype(np.uint8), connectivity=4)
    for hi in range(1, nh_ic):
        x0, y0, hw, hh, area = [int(v) for v in hstats_ic[hi]]
        if 4200 < area <= int(0.25 * h * w) and x0 > 2 and y0 > 2 and x0 + hw < w - 2 and y0 + hh < h - 2:
            sub_h = (hlbl_ic[y0 : y0 + hh, x0 : x0 + hw] == hi).astype(np.uint8)
            cnts, _ = cv2.findContours(sub_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            filled = np.zeros_like(sub_h)
            cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
            fa = float(np.sum(filled))
            sol = fa / max(1.0, float(cv2.contourArea(cv2.convexHull(cnts[0]))))
            ext = fa / max(1.0, float(hw * hh))
            if sol < 0.86 or ext < 0.68:
                continue
            if any(x0 <= p["x"] < x0 + hw and y0 <= p["y"] < y0 + hh and filled[p["y"] - y0, p["x"] - x0] > 0 for p in probes):
                continue
            nt = sum(1 for tx, ty in text_pts if x0 <= tx < x0 + hw and y0 <= ty < y0 + hh and filled[ty - y0, tx - x0] > 0)
            er9 = cv2.erode(filled, np.ones((9, 9), dtype=np.uint8))
            inner_ink = int(np.sum(bw[y0 : y0 + hh, x0 : x0 + hw][er9 > 0]))
            is_ic_pkg = (sol >= 0.90 and ext >= 0.76 and nt >= 14) or (nt >= 9 and inner_ink >= 0.11 * fa)
            if is_ic_pkg:
                wb = (int(round(2.0 * w_med)) + 4) if fa < 8000 else (int(round(2.5 * w_med)) + 8)
                pad = wb + 4
                yy0, yy1 = max(0, y0 - pad), min(h, y0 + hh + pad)
                xx0, xx1 = max(0, x0 - pad), min(w, x0 + hw + pad)
                loc_f = np.zeros((yy1 - yy0, xx1 - xx0), dtype=np.uint8)
                loc_f[y0 - yy0 : y0 - yy0 + hh, x0 - xx0 : x0 - xx0 + hw] = filled
                band = cv2.dilate(loc_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wb + 1, 2 * wb + 1)))
                for cid, ch in enumerate(chains):
                    if ch["u"] in probe_snodes or ch["v"] in probe_snodes:
                        continue
                    p0x, p0y = ch["poly"][0]
                    if not (xx0 - 15 <= p0x < xx1 + 15 and yy0 - 15 <= p0y < yy1 + 15):
                        continue
                    sample_pts = ch["poly"][:: max(1, len(ch["poly"]) // 15)]
                    hits_b = sum(
                        1 for px_f, py_f in sample_pts
                        if 0 <= int(round(px_f)) - xx0 < (xx1 - xx0) and 0 <= int(round(py_f)) - yy0 < (yy1 - yy0)
                        and band[int(round(py_f)) - yy0, int(round(px_f)) - xx0] > 0
                    )
                    if hits_b >= 0.58 * len(sample_pts):
                        symbol_wall_chains.add(cid)

    bw_c3 = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    bw_c5 = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    for bwc in (bw_c3, bw_c5):
        nh, hlbl, hstats, _ = cv2.connectedComponentsWithStats((1 - bwc).astype(np.uint8), connectivity=4)
        hole_masks_to_test: List[Tuple[int, int, int, int, int, np.ndarray, bool]] = []
        small_holes_mask = np.zeros((h, w), dtype=np.uint8)
        for hi in range(1, nh):
            x0, y0, hw, hh, area = [int(v) for v in hstats[hi]]
            if x0 <= 2 or y0 <= 2 or x0 + hw >= w - 2 or y0 + hh >= h - 2:
                continue
            if area < 10 or area > int(0.22 * h * w):
                continue
            sub_h = (hlbl[y0 : y0 + hh, x0 : x0 + hw] == hi).astype(np.uint8)
            hole_masks_to_test.append((area, x0, y0, hw, hh, sub_h, False))
            if area <= 1500 and max(hw, hh) <= 65:
                small_holes_mask[y0 : y0 + hh, x0 : x0 + hw][sub_h > 0] = 1

        sh_merged = cv2.morphologyEx(small_holes_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n_sm, sm_lbl, sm_stats, _ = cv2.connectedComponentsWithStats(sh_merged, connectivity=8)
        for si in range(1, n_sm):
            sx0, sy0, shw, shh, sarea = [int(v) for v in sm_stats[si]]
            if 150 <= sarea <= 5500 and max(shw, shh) <= 95 and sx0 > 2 and sy0 > 2 and sx0 + shw < w - 2 and sy0 + shh < h - 2:
                hole_masks_to_test.append((sarea, sx0, sy0, shw, shh, (sm_lbl[sy0 : sy0 + shh, sx0 : sx0 + shw] == si).astype(np.uint8), True))

        hole_masks_to_test.sort(key=lambda t: t[0])

        for _, x0, y0, hw, hh, sub_h, is_merged in hole_masks_to_test:
            cnts, _ = cv2.findContours(sub_h, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            filled = np.zeros_like(sub_h)
            cv2.drawContours(filled, cnts, -1, 1, thickness=-1)
            fa = float(np.sum(filled))
            sol = fa / max(1.0, float(cv2.contourArea(cv2.convexHull(cnts[0]))))
            ext = fa / max(1.0, float(hw * hh))
            if fa <= 6500:
                if sol < 0.76 or max(hw, hh) > 155:
                    continue
            else:
                if sol < 0.88 or ext < 0.72:
                    continue

            if any(x0 <= p["x"] < x0 + hw and y0 <= p["y"] < y0 + hh and filled[p["y"] - y0, p["x"] - x0] > 0 for p in probes):
                continue

            pad = int(round(2.5 * w_med)) + 5
            yy0, yy1 = max(0, y0 - pad), min(h, y0 + hh + pad)
            xx0, xx1 = max(0, x0 - pad), min(w, x0 + hw + pad)
            loc_f = np.zeros((yy1 - yy0, xx1 - xx0), dtype=np.uint8)
            loc_f[y0 - yy0 : y0 - yy0 + hh, x0 - xx0 : x0 - xx0 + hw] = filled
            wb = int(round(2.2 * w_med)) + 4
            band = cv2.dilate(loc_f, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * wb + 1, 2 * wb + 1)))
            er_in = cv2.erode(loc_f, np.ones((5, 5), dtype=np.uint8))

            cand_cids: Set[int] = set()
            small_inner_cids: Set[int] = set()
            has_long_interior_wire = False
            for cid, ch in enumerate(chains):
                if cid in symbol_wall_chains:
                    continue
                if ch["u"] in probe_snodes or ch["v"] in probe_snodes:
                    continue
                p0x, p0y = ch["poly"][0]
                if not (xx0 - 15 <= p0x < xx1 + 15 and yy0 - 15 <= p0y < yy1 + 15):
                    continue
                sample_pts = ch["poly"][:: max(1, len(ch["poly"]) // 15)]
                hits_b, hits_in = 0, 0
                for px_f, py_f in sample_pts:
                    ix_p, iy_p = int(round(px_f)) - xx0, int(round(py_f)) - yy0
                    if 0 <= ix_p < (xx1 - xx0) and 0 <= iy_p < (yy1 - yy0):
                        if band[iy_p, ix_p] > 0:
                            hits_b += 1
                        if er_in[iy_p, ix_p] > 0:
                            hits_in += 1
                if hits_in >= 0.50 * len(sample_pts):
                    if fa > 6500 and ch["arc"] >= 85.0:
                        has_long_interior_wire = True
                        break
                    if fa <= 6500:
                        mu_e, mv_e = snode_meta[ch["u"]], snode_meta[ch["v"]]
                        if not (mu_e and mv_e and mu_e["k"] == 4 and mv_e["k"] == 4):
                            small_inner_cids.add(cid)
                if hits_b >= 0.65 * len(sample_pts) and hits_in <= 0.35 * len(sample_pts):
                    cand_cids.add(cid)

            if has_long_interior_wire or not cand_cids:
                continue

            test_cids = cand_cids | small_inner_cids
            uf_c = {2 * c: 2 * c for c in test_cids}
            for c in test_cids:
                uf_c[2 * c + 1] = 2 * c + 1
            def find_c(a: int) -> int:
                while uf_c[a] != a:
                    uf_c[a] = uf_c[uf_c[a]]
                    a = uf_c[a]
                return a
            for s_idx, tlist in enumerate(raw_transitions):
                for pa, pb, _, _, _ in tlist:
                    if pa in uf_c and pb in uf_c:
                        ra, rb = find_c(pa), find_c(pb)
                        if ra != rb:
                            uf_c[ra] = rb

            c_adj: Dict[int, List[Tuple[int, int]]] = {}
            cyc_keep = {c: True for c in test_cids}
            for c in test_cids:
                va, vb = find_c(2 * c), find_c(2 * c + 1)
                c_adj.setdefault(va, []).append((vb, c))
                c_adj.setdefault(vb, []).append((va, c))
            c_deg = {v: len(el) for v, el in c_adj.items()}
            pq_c = deque([v for v, d in c_deg.items() if d <= 1])
            while pq_c:
                v = pq_c.popleft()
                for nb, c in c_adj.get(v, []):
                    if not cyc_keep[c]:
                        continue
                    cyc_keep[c] = False
                    c_deg[v] -= 1
                    c_deg[nb] -= 1
                    if c_deg[nb] == 1:
                        pq_c.append(nb)

            true_cycle_cids = {c for c, k_ok in cyc_keep.items() if k_ok}
            if true_cycle_cids:
                cyc_xs = [pt[0] for c in true_cycle_cids for pt in chains[c]["poly"]]
                cyc_ys = [pt[1] for c in true_cycle_cids for pt in chains[c]["poly"]]
                if (max(cyc_xs) - min(cyc_xs)) >= 0.65 * hw and (max(cyc_ys) - min(cyc_ys)) >= 0.65 * hh:
                    if is_merged:
                        true_cycle_cids = {
                            c for c in true_cycle_cids
                            if not (snode_meta[chains[c]["u"]].get("k") == 4 and snode_meta[chains[c]["v"]].get("k") == 4)
                        }
                    symbol_wall_chains.update(true_cycle_cids)
                    symbol_wall_chains.update(small_inner_cids)

    by_pair: Dict[Tuple[int, int], List[int]] = {}
    for cid, ch in enumerate(chains):
        u, v = ch["u"], ch["v"]
        if u != v and u not in probe_snodes and v not in probe_snodes:
            by_pair.setdefault((min(u, v), max(u, v)), []).append(cid)
    for (u_p, _), clist in by_pair.items():
        if len(clist) == 2:
            c1, c2 = clist
            if 35.0 <= chains[c1]["arc"] + chains[c2]["arc"] <= 260.0:
                p1 = chains[c1]["poly"] if chains[c1]["u"] == u_p else list(reversed(chains[c1]["poly"]))
                p2 = list(reversed(chains[c2]["poly"])) if chains[c2]["u"] == u_p else chains[c2]["poly"]
                loop_poly = np.array(p1 + p2, dtype=np.float32)
                if float(cv2.contourArea(loop_poly)) >= 80.0:
                    symbol_wall_chains.add(c1)
                    symbol_wall_chains.add(c2)

    cusp_list: List[Tuple[int, float, float, float, float]] = []
    for s_idx, meta in enumerate(snode_meta):
        if not meta or meta["k"] != 3 or s_idx in probe_snodes:
            continue
        inc = meta["inc"]
        tgs = meta["tangents"]
        tip_arms = []
        non_tip_arms = []
        for ii, (cid_i, ef_i) in enumerate(inc):
            oth = chains[cid_i]["v"] if ef_i == 0 else chains[cid_i]["u"]
            if 5.0 <= chains[cid_i]["arc"] <= 24.0 and len(snode_inc[oth]) == 1 and oth not in probe_snodes:
                tip_arms.append((ii, cid_i))
            else:
                non_tip_arms.append((ii, cid_i, oth))
        if len(tip_arms) == 1 and len(non_tip_arms) == 2:
            i_tip, _ = tip_arms[0]
            i_a, cid_a, _ = non_tip_arms[0]
            i_b, cid_b, _ = non_tip_arms[1]
            da_tip = tgs[i_a][0] * tgs[i_tip][0] + tgs[i_a][1] * tgs[i_tip][1]
            db_tip = tgs[i_b][0] * tgs[i_tip][0] + tgs[i_b][1] * tgs[i_tip][1]
            if da_tip < -0.08 and db_tip < -0.08 and min(chains[cid_a]["arc"], chains[cid_b]["arc"]) <= 35.0:
                cusp_list.append((s_idx, meta["cx"], meta["cy"], tgs[i_tip][0], tgs[i_tip][1]))

    used_ci = [False] * len(cusp_list)
    for i_c in range(len(cusp_list)):
        if used_ci[i_c]:
            continue
        grp_c = [i_c]
        used_ci[i_c] = True
        qc = deque([i_c])
        while qc:
            u_i = qc.popleft()
            _, ux, uy, utx, uty = cusp_list[u_i]
            for v_i in range(len(cusp_list)):
                if not used_ci[v_i]:
                    _, vx, vy, vtx, vty = cusp_list[v_i]
                    if math.hypot(vx - ux, vy - uy) <= 36.0 and (utx * vtx + uty * vty) > 0.85:
                        used_ci[v_i] = True
                        grp_c.append(v_i)
                        qc.append(v_i)
        if len(grp_c) >= 4:
            utx_m = float(np.mean([cusp_list[k][3] for k in grp_c]))
            uty_m = float(np.mean([cusp_list[k][4] for k in grp_c]))
            un = math.hypot(utx_m, uty_m) + 1e-9
            utx_m, uty_m = utx_m / un, uty_m / un
            cxs = [cusp_list[k][1] for k in grp_c]
            cys = [cusp_list[k][2] for k in grp_c]
            bx0 = min(cxs) - (22.0 if utx_m > 0.5 else 38.0)
            bx1 = max(cxs) + (40.0 if utx_m > 0.5 else 22.0)
            by0 = min(cys) - (22.0 if abs(uty_m) < 0.5 else 38.0)
            by1 = max(cys) + (78.0 if abs(uty_m) < 0.5 else 38.0)
            for cid, ch in enumerate(chains):
                if ch["u"] in probe_snodes or ch["v"] in probe_snodes:
                    continue
                if ch["arc"] <= 90.0:
                    in_cnt = sum(1 for px_f, py_f in ch["poly"][::2] if bx0 <= px_f <= bx1 and by0 <= py_f <= by1)
                    if in_cnt >= 0.65 * len(ch["poly"][::2]):
                        symbol_wall_chains.add(cid)

    def build_eff_arms(meta: Dict[str, Any], other_cx: float, other_cy: float, neck_cid: int) -> List[Dict[str, Any]]:
        raw = [(ii, c_i, e_i) for ii, (c_i, e_i) in enumerate(meta["inc"]) if c_i != neck_cid]
        sym_a = [(ii, c_i, e_i) for ii, c_i, e_i in raw if c_i in symbol_wall_chains]
        live_a = [(ii, c_i, e_i) for ii, c_i, e_i in raw if c_i not in symbol_wall_chains]
        out: List[Dict[str, Any]] = []
        for ii, c_i, _ in live_a:
            out.append({
                "sym": False,
                "port": meta["port_ids"][ii],
                "end": meta["end_pts"][ii],
                "far": meta["far_pts"][ii],
                "tg": meta["tangents"][ii],
            })
        if len(sym_a) == 2 and len(live_a) == 1:
            i1, i2 = sym_a[0][0], sym_a[1][0]
            fx = 0.5 * (meta["far_pts"][i1][0] + meta["far_pts"][i2][0])
            fy = 0.5 * (meta["far_pts"][i1][1] + meta["far_pts"][i2][1])
            dx, dy = fx - other_cx, fy - other_cy
            dn = math.hypot(dx, dy) + 1e-9
            out.append({
                "sym": True,
                "port": -1,
                "end": meta["end_pts"][i1],
                "far": (fx, fy),
                "tg": (dx / dn, dy / dn),
            })
        else:
            for ii, c_i, _ in sym_a:
                out.append({
                    "sym": True,
                    "port": meta["port_ids"][ii],
                    "end": meta["end_pts"][ii],
                    "far": meta["far_pts"][ii],
                    "tg": meta["tangents"][ii],
                })
        return out

    split_x_handled_snodes: Set[int] = set()
    split_x_bridges: List[Tuple[int, int, float, int, List[Tuple[float, float]]]] = []
    for cid_n, ch_n in enumerate(chains):
        if cid_n in symbol_wall_chains or ch_n["arc"] > 8.5:
            continue
        su, sv = ch_n["u"], ch_n["v"]
        if su in probe_snodes or sv in probe_snodes or su in split_x_handled_snodes or sv in split_x_handled_snodes:
            continue
        mu, mv = snode_meta[su], snode_meta[sv]
        if not mu or not mv:
            continue
        if not ((mu["k"] == 3 and mv["k"] in (3, 4)) or (mv["k"] == 3 and mu["k"] in (3, 4))):
            continue
        if mu["max_cdt"] >= max(mu["w_loc"] + 1.25, 1.70 * mu["w_loc"]) and mv["max_cdt"] >= max(mv["w_loc"] + 1.25, 1.70 * mv["w_loc"]):
            continue
        arms_u = build_eff_arms(mu, mv["cx"], mv["cy"], cid_n)
        arms_v = build_eff_arms(mv, mu["cx"], mu["cy"], cid_n)
        if len(arms_u) != 2 or len(arms_v) != 2:
            continue
        cross_pairs = []
        for iu, au in enumerate(arms_u):
            ti, pfi = au["tg"], au["far"]
            for iv, av in enumerate(arms_v):
                tj, pfj = av["tg"], av["far"]
                dot_ij = ti[0] * tj[0] + ti[1] * tj[1]
                if dot_ij < -0.80:
                    vx, vy = pfj[0] - pfi[0], pfj[1] - pfi[1]
                    vn = math.hypot(vx, vy) + 1e-9
                    ax, ay = -ti[0] + tj[0], -ti[1] + tj[1]
                    an = math.hypot(ax, ay) + 1e-9
                    ax, ay = ax / an, ay / an
                    if (-ti[0] * vx - ti[1] * vy) / vn > 0.80 and (tj[0] * vx + tj[1] * vy) / vn > 0.80:
                        perp = abs(vx * ay - vy * ax)
                        if perp <= 4.5:
                            cross_pairs.append((perp + 2.0 * (1.0 + dot_ij), iu, iv))
        cross_pairs.sort(key=lambda t: t[0])
        used_iu: Set[int] = set()
        used_jv: Set[int] = set()
        chosen_xp: List[Tuple[int, int]] = []
        for _, iu, iv in cross_pairs:
            if iu not in used_iu and iv not in used_jv:
                used_iu.add(iu)
                used_jv.add(iv)
                chosen_xp.append((iu, iv))
        if len(chosen_xp) == 2:
            split_x_handled_snodes.add(su)
            split_x_handled_snodes.add(sv)
            symbol_wall_chains.add(cid_n)
            mid_xy = (0.5 * (mu["cx"] + mv["cx"]), 0.5 * (mu["cy"] + mv["cy"]))
            for iu, iv in chosen_xp:
                au, av = arms_u[iu], arms_v[iv]
                if au["sym"] or av["sym"]:
                    continue
                pa, pb = au["port"], av["port"]
                pi, pj = au["end"], av["end"]
                dg = math.hypot(pj[0] - pi[0], pj[1] - pi[1])
                split_x_bridges.append((pa, pb, dg, 1, [pi, mid_xy, pj]))

    port_adj: List[List[Tuple[int, float, int, List[Tuple[float, float]]]]] = [[] for _ in range(n_ports)]
    for cid, ch in enumerate(chains):
        if cid in symbol_wall_chains:
            continue
        p0, p1 = 2 * cid, 2 * cid + 1
        port_adj[p0].append((p1, ch["arc"], 0, ch["poly"]))
        port_adj[p1].append((p0, ch["arc"], 0, list(reversed(ch["poly"]))))

    for pa, pb, dg, ix, spts in split_x_bridges:
        port_adj[pa].append((pb, dg, ix, spts))
        port_adj[pb].append((pa, dg, ix, list(reversed(spts))))

    for s_idx, meta in enumerate(snode_meta):
        if not meta or s_idx in split_x_handled_snodes:
            continue
        cx, cy = meta["cx"], meta["cy"]
        inc, k = meta["inc"], meta["k"]
        tangents, port_ids, end_pts = meta["tangents"], meta["port_ids"], meta["end_pts"]
        w_loc, max_cdt = meta["w_loc"], meta["max_cdt"]

        if k == 3:
            best_pair = None
            best_dot = 1.0
            for ia in range(3):
                for ib in range(ia + 1, 3):
                    d_ab = tangents[ia][0] * tangents[ib][0] + tangents[ia][1] * tangents[ib][1]
                    if d_ab < best_dot:
                        best_dot = d_ab
                        best_pair = (ia, ib)
            assert best_pair is not None
            ia_bar, ib_bar = best_pair
            i_stem = 3 - ia_bar - ib_bar
            u_stem = tangents[i_stem]

            dead_tips = 0
            for cid_i, ef_i in inc:
                oth = chains[cid_i]["v"] if ef_i == 0 else chains[cid_i]["u"]
                if chains[cid_i]["arc"] <= 44.0 and len(snode_inc[oth]) == 1 and oth not in probe_snodes:
                    dead_tips += 1

            d_back = max(2.2, 1.45 * w_loc + 0.8)
            bx_pt = int(round(cx - d_back * u_stem[0]))
            by_pt = int(round(cy - d_back * u_stem[1]))
            has_back_bulge = (0 <= bx_pt < w and 0 <= by_pt < h and core_bw[by_pt, bx_pt] > 0)
            is_solder_t = (max_cdt >= max(w_loc + 1.00, 1.52 * w_loc)) or (has_back_bulge and max_cdt >= 1.28 * w_loc)

            if not is_solder_t and dead_tips >= 2:
                continue

            pa_b, pb_b = port_ids[ia_bar], port_ids[ib_bar]
            dg_b = math.hypot(end_pts[ib_bar][0] - end_pts[ia_bar][0], end_pts[ib_bar][1] - end_pts[ia_bar][1])
            port_adj[pa_b].append((pb_b, dg_b, 0, [end_pts[ia_bar], (cx, cy), end_pts[ib_bar]]))
            port_adj[pb_b].append((pa_b, dg_b, 0, [end_pts[ib_bar], (cx, cy), end_pts[ia_bar]]))

            near_probe_pin = False
            bar_a_len = chains[inc[ia_bar][0]]["arc"]
            bar_b_len = chains[inc[ib_bar][0]]["arc"]
            if not is_solder_t and best_dot < -0.68 and min(bar_a_len, bar_b_len) >= 16.0:
                for p in probes:
                    vx_p, vy_p = float(p["x"] - cx), float(p["y"] - cy)
                    dp = math.hypot(vx_p, vy_p)
                    if 3.0 <= dp <= 34.0 and (u_stem[0] * vx_p + u_stem[1] * vy_p) / dp > 0.65:
                        near_probe_pin = True
                        break
            if near_probe_pin:
                continue

            for ib_o in (ia_bar, ib_bar):
                ps, po = port_ids[i_stem], port_ids[ib_o]
                dg_s = math.hypot(end_pts[ib_o][0] - end_pts[i_stem][0], end_pts[ib_o][1] - end_pts[i_stem][1])
                port_adj[ps].append((po, dg_s, 0, [end_pts[i_stem], (cx, cy), end_pts[ib_o]]))
                port_adj[po].append((ps, dg_s, 0, [end_pts[ib_o], (cx, cy), end_pts[i_stem]]))
        else:
            for pa, pb, dg, is_x, spts in raw_transitions[s_idx]:
                port_adj[pa].append((pb, dg, is_x, spts))
                port_adj[pb].append((pa, dg, is_x, list(reversed(spts))))

    total_v = n_ports + len(probes)
    adj_all: List[List[Tuple[int, float, int, List[Tuple[float, float]]]]] = [list(lst) for lst in port_adj] + [[] for _ in probes]
    pid_to_v: Dict[str, int] = {}
    for p_i, p in enumerate(probes):
        pv = n_ports + p_i
        pid_to_v[p["id"]] = pv
        psnode = int(pix_to_snode[probe_pix[p["id"]]])
        pxy = (float(p["x"]), float(p["y"]))
        for cid, ef in snode_inc[psnode]:
            if cid in symbol_wall_chains:
                continue
            prt = 2 * cid + ef
            adj_all[pv].append((prt, 0.0, 0, [pxy]))
            adj_all[prt].append((pv, 0.0, 0, [pxy]))

    pids = sorted(pid_to_v.keys())
    reach: Dict[Tuple[str, str], Tuple[int, float]] = {}
    parent_uf = {pid: pid for pid in pids}
    def find_u(a: str) -> str:
        while parent_uf[a] != a:
            a = parent_uf[a]
        return a

    for i, pa_id in enumerate(pids):
        sv = pid_to_v[pa_id]
        dist = [1e18] * total_v
        par: List[Tuple[int, int, List[Tuple[float, float]]]] = [(-1, 0, []) for _ in range(total_v)]
        dist[sv] = 0.0
        pq = [(0.0, sv)]
        while pq:
            du, u = heapq.heappop(pq)
            if du > dist[u] + 1e-9:
                continue
            for v, w_e, ix, seg_pts in adj_all[u]:
                if du + w_e < dist[v] - 1e-9:
                    dist[v] = du + w_e
                    par[v] = (u, ix, seg_pts)
                    heapq.heappush(pq, (du + w_e, v))
        for pb_id in pids[i + 1 :]:
            tv = pid_to_v[pb_id]
            if dist[tv] < 1e17:
                ra, rb = find_u(pa_id), find_u(pb_id)
                if ra != rb:
                    parent_uf[ra] = rb
                segs_rev: List[List[Tuple[float, float]]] = []
                xc_tot = 0
                cur = tv
                while cur != sv and cur != -1:
                    pu, ix, spts = par[cur]
                    xc_tot += ix
                    if spts:
                        segs_rev.append(spts)
                    cur = pu
                full_pts: List[Tuple[float, float]] = []
                for spts in reversed(segs_rev):
                    for pt in spts:
                        if not full_pts or math.hypot(pt[0] - full_pts[-1][0], pt[1] - full_pts[-1][1]) > 0.5:
                            full_pts.append(pt)
                reach[(pa_id, pb_id)] = (xc_tot, round(savgol_arc_length(full_pts), 1))

    grp: Dict[str, List[str]] = {}
    for pid in pids:
        grp.setdefault(find_u(pid), []).append(pid)
    clusters = sorted([sorted(v) for v in grp.values()], key=lambda c: c[0])
    paths = []
    for cl in clusters:
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                pa_id, pb_id = cl[i], cl[j]
                xc, pl = reach[(pa_id, pb_id)]
                paths.append({"source": pa_id, "target": pb_id, "crossover_count": int(xc), "path_length_px": pl})
    paths.sort(key=lambda x: (x["source"], x["target"]))
    return {"net_clusters": clusters, "connected_pair_paths": paths}


def _solve_one(args: Tuple[str, str, List[Dict[str, Any]]]) -> Tuple[str, Dict[str, Any]]:
    ws_str, sid, probes = args
    img_path = Path(ws_str) / f"{sid}.png"
    rgb_u8 = np.array(Image.open(img_path).convert("RGB"))
    return sid, solve_sheet_pixels(rgb_u8, probes)


def main() -> int:
    ws = Path(sys.argv[1])
    tasks = [(str(ws), sid, PROBES_BY_SHEET[sid]) for sid in sorted(PROBES_BY_SHEET)]
    sheets_out: Dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for sid, res in ex.map(_solve_one, tasks):
            sheets_out[sid] = res
    out_path = ws / "answer.json"
    out_path.write_text(json.dumps({"sheets": sheets_out}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
PYEOF
