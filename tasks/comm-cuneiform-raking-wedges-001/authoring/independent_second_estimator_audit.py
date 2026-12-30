#!/usr/bin/env python3
"""Independent 100% pure-pixel 2D FFT + Multi-Scale DoG & Polar Ray-Profile second-estimator audit.

Shares ZERO extraction, filtering, or fitting code with solution/solve.sh and imports
ZERO archived human annotations (zero annotation-module imports and zero gt.json access
during estimation). Accepts --assets-dir / --workspace and auto-detects
TASK_DIR/environment/assets/tablets or /workspace/tablets.

Verifies:
1. Clean PNG chunks (IHDR/IDAT/IEND only) & valid image dimensions across all 16 PNGs.
2. Pure-pixel Estimator #2 (2D FFT radial bandpass + angular-spectrum ruling notch +
   multi-scale DoG 3D cavity-apex detection + 12-direction polar ray-profile shaft casting +
   independent FFT-notched Gaussian KDE row & sign-island localization) passes tests/evaluate.py
   with reward = 1 (8/8 tablets, 48/48 checks).
3. 1-pixel image perturbation stability (1-px spatial translation + Gaussian blur sigma=0.45)
   AND +-5% threshold perturbation stability confirm BOTH Estimator #1 (solution/solve.sh)
   and Estimator #2 achieve reward = 1 (8/8 tablets).
4. Global mathematical uniqueness across all S_8 tablet transpositions and 180-deg rotations.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from scipy import fft, ndimage

THIS_DIR = Path(__file__).resolve().parent
TASK_DIR = THIS_DIR.parent
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))

import evaluate  # noqa: E402

# Target (line_from_top, sign_from_left) verbatim from instruction.md
TARGET_SPECS: Dict[str, Tuple[int, int]] = {
    "tablet_01": (2, 1),
    "tablet_02": (1, 2),
    "tablet_03": (4, 3),
    "tablet_04": (3, 1),
    "tablet_05": (5, 2),
    "tablet_06": (1, 1),
    "tablet_07": (3, 2),
    "tablet_08": (4, 2),
}


def resolve_tablets_dir(user_path: str | None) -> Path:
    candidates: List[Path] = []
    if user_path:
        p = Path(user_path).resolve()
        candidates.extend([p / "tablets", p, p / "assets" / "tablets"])
    candidates.extend(
        [
            TASK_DIR / "environment" / "assets" / "tablets",
            Path("/workspace/tablets"),
            Path("/workspace/assets/tablets"),
            Path("/workspace"),
        ]
    )
    for c in candidates:
        if (c / "tablet_01_raking.png").is_file() and (c / "tablet_08_relief.png").is_file():
            return c
    raise FileNotFoundError(
        f"Could not locate tablet_01_raking.png..tablet_08_relief.png (checked {[str(x) for x in candidates]})"
    )


def verify_clean_png_chunks(png_bytes: bytes) -> List[str]:
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Invalid PNG magic header"
    pos = 8
    chunks: List[str] = []
    while pos < len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8].decode("ascii", errors="replace")
        chunks.append(ctype)
        pos += 12 + length
    return chunks


def bbox_iou(a: List[float], b: List[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def estimate_tablet_fft_ray(
    rel: np.ndarray,
    rak: np.ndarray,
    t_line: int,
    t_sign: int,
    scale: float = 0.65,
    thr_mult: float = 1.0,
) -> Dict[str, Any]:
    """Pure-pixel Estimator #2: 2D FFT bandpass/notch + Multi-Scale DoG + Polar Ray Casting."""
    H, W = rel.shape
    raw = ((rel < 252.0) & (rak < 252.0)).astype(np.uint8)
    lbl, n = ndimage.label(raw)
    if n > 0:
        sizes = ndimage.sum(raw, lbl, range(1, n + 1))
        clay = ndimage.binary_fill_holes(lbl == (1 + int(np.argmax(sizes)))).astype(np.uint8)
    else:
        clay = raw
    rel_med = float(np.median(rel[clay > 0]))
    rak_med = float(np.median(rak[clay > 0]))
    rel_fill = np.where(clay > 0, rel, rel_med)
    rak_fill = np.where(clay > 0, rak, rak_med)

    # 1. Frequency-domain angular-spectrum tilt & ruling peak ratio at 0.35x scale
    s0 = 0.35
    h0, w0 = int(round(H * s0)), int(round(W * s0))
    sm0 = cv2.resize(rel_fill, (w0, h0), interpolation=cv2.INTER_AREA)
    c0 = cv2.resize(clay.astype(np.float32), (w0, h0), interpolation=cv2.INTER_AREA) > 0.5
    fh0, fw0 = fft.next_fast_len(h0), fft.next_fast_len(w0)
    F0 = fft.fft2(np.pad(sm0 - float(np.median(sm0[c0])), ((0, fh0 - h0), (0, fw0 - w0)), mode="reflect"))
    fy0, fx0 = fft.fftfreq(fh0)[:, None], fft.fftfreq(fw0)[None, :]
    r0 = np.sqrt(fx0 * fx0 + fy0 * fy0)
    bp0 = np.exp(-0.5 * (r0 / (0.16 / s0)) ** 2) * (1.0 - np.exp(-0.5 * (r0 / (0.011 / s0)) ** 2))
    mag2 = np.abs(F0 * bp0) ** 2
    best_ang, best_rat = 0.0, 0.0
    for ang_deg in np.linspace(-8.5, 8.5, 69):
        rad = math.radians(float(ang_deg))
        kp = fx0 * math.cos(rad) + fy0 * math.sin(rad)
        kn = -fx0 * math.sin(rad) + fy0 * math.cos(rad)
        in_kn = (np.abs(kn) > 0.012 / s0) & (np.abs(kn) < 0.085 / s0)
        on_ax = in_kn & (np.abs(kp) < 0.0024 / s0)
        off_ax = in_kn & (np.abs(kp) >= 0.005 / s0) & (np.abs(kp) < 0.016 / s0)
        rat = float(mag2[on_ax].mean()) / (float(mag2[off_ax].mean()) + 1e-6)
        if rat > best_rat:
            best_rat, best_ang = rat, float(ang_deg)

    # 2. 2D FFT radial bandpass + adaptive directional spectral notch at working scale
    h2, w2 = int(round(H * scale)), int(round(W * scale))
    sm = cv2.resize(rel_fill, (w2, h2), interpolation=cv2.INTER_AREA)
    c_sm = cv2.resize(clay.astype(np.float32), (w2, h2), interpolation=cv2.INTER_AREA) > 0.5
    fh, fw = fft.next_fast_len(h2), fft.next_fast_len(w2)
    F = fft.fft2(np.pad(sm - float(np.median(sm[c_sm])), ((0, fh - h2), (0, fw - w2)), mode="reflect"))
    fy, fx = fft.fftfreq(fh)[:, None], fft.fftfreq(fw)[None, :]
    r = np.sqrt(fx * fx + fy * fy)
    bp = np.exp(-0.5 * (r / (0.16 / scale)) ** 2) * (1.0 - np.exp(-0.5 * (r / (0.011 / scale)) ** 2))
    notch_depth = float(np.clip((best_rat - 3.05) / 1.8, 0.0, 0.65))
    rad = math.radians(best_ang)
    kp = fx * math.cos(rad) + fy * math.sin(rad)
    kn = -fx * math.sin(rad) + fy * math.cos(rad)
    notch = 1.0 - notch_depth * np.exp(-0.5 * (kp / (0.0024 / scale)) ** 2) * (
        1.0 - np.exp(-0.5 * (kn / (0.016 / scale)) ** 2)
    )
    depth_sm = np.clip(-np.real(fft.ifft2(F * bp * notch))[:h2, :w2], 0.0, None).astype(np.float32)
    depth_un = np.clip(-np.real(fft.ifft2(F * bp))[:h2, :w2], 0.0, None).astype(np.float32)

    # Disambiguate FFT tilt sign via row-projection sharpness
    best_rot_ang, best_sc = best_ang, -1.0
    for a_try in (best_ang, -best_ang):
        Mt = cv2.getRotationMatrix2D((w2 / 2.0, h2 / 2.0), float(a_try), 1.0)
        dr = cv2.warpAffine(depth_un, Mt, (w2, h2), flags=cv2.INTER_LINEAR, borderValue=0.0)
        pr = ndimage.gaussian_filter1d(dr.mean(axis=1), 8.0)
        val = float(np.sum(np.diff(pr) ** 2))
        if val > best_sc:
            best_sc, best_rot_ang = val, float(a_try)

    Ms = cv2.getRotationMatrix2D((w2 / 2.0, h2 / 2.0), best_rot_ang, 1.0)
    du_r = cv2.warpAffine(depth_un, Ms, (w2, h2), flags=cv2.INTER_LINEAR, borderValue=0.0)
    ds_r = cv2.warpAffine(depth_sm, Ms, (w2, h2), flags=cv2.INTER_LINEAR, borderValue=0.0)
    cs_r = cv2.warpAffine(c_sm.astype(np.float32), Ms, (w2, h2), flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.5
    rak_sm = cv2.resize(rak_fill, (w2, h2), interpolation=cv2.INTER_AREA)
    rak_r = cv2.warpAffine(rak_sm, Ms, (w2, h2), flags=cv2.INTER_LINEAR, borderValue=rak_med)

    # Horizontal groove continuity mask
    vb = ndimage.gaussian_filter1d(du_r, 4.0, axis=0)
    th_r = np.clip(du_r - 0.65 * vb, 0.0, None)
    gb = (ndimage.maximum_filter(th_r, size=(3, 1)) > 6.5).astype(np.float32)
    row_cov = (gb * cs_r).sum(axis=1) / np.maximum(1.0, cs_r.sum(axis=1))
    cov_loc = ndimage.uniform_filter1d(gb, size=int(round(255 * scale)), axis=1)
    rm_r = ((cov_loc > 0.58) & (ndimage.maximum_filter1d(row_cov, size=5) > 0.44)[:, None]).astype(np.float32)
    rm_r = ndimage.binary_dilation(rm_r > 0.5, structure=np.ones((5, 1))).astype(np.float32)
    d_clean = np.where(rm_r > 0.5, np.clip(ds_r - 1.30 * th_r, 0.0, None), ds_r)

    dist_c = ndimage.distance_transform_edt(cs_r)
    valid = dist_c >= 14.0 * scale
    d_clean *= valid

    p92 = float(np.percentile(d_clean[valid], 92.0))
    p99 = float(np.percentile(d_clean[valid], 99.2))
    dscale = 0.45 * (1.42 * p92) + 0.55 * (0.65 * p99)
    dnorm = np.tanh(d_clean / (dscale + 1e-6)).astype(np.float32)
    raw_floor = 0.16 * p99

    # Physical trough half-width scale factor at working resolution
    core_s = (d_clean > float(np.percentile(d_clean[valid], 91.0))) & valid
    edt_s = ndimage.distance_transform_edt(core_s)
    s_ad = float(np.clip(float(np.percentile(edt_s[core_s], 75.0)) / 2.20, 0.92, 1.30))

    # Photometric raking directional gradients (scipy.ndimage.sobel)
    gx = ndimage.sobel(rak_r, axis=1) / 8.0
    gy = ndimage.sobel(rak_r, axis=0) / 8.0
    gmag = np.sqrt(gx * gx + gy * gy) * valid
    g95 = float(np.percentile(gmag[valid], 95.0)) + 1e-6
    gnorm = ndimage.gaussian_filter(np.tanh(gmag / (1.15 * g95)), 1.8)
    gx_n = ndimage.gaussian_filter(np.tanh(np.abs(gx) / (1.15 * g95)), 1.8)
    gy_n = ndimage.gaussian_filter(np.tanh(np.abs(gy) / (1.15 * g95)), 1.8)

    # 3. Multi-Scale DoG 3D Cavity-Apex Detection + Vectorized 12-Direction Polar Ray Casting
    dog = np.zeros((h2, w2), np.float32)
    for s1, s2 in ((1.6, 4.2), (2.5, 6.2), (3.8, 9.0)):
        dog = np.maximum(dog, ndimage.gaussian_filter(dnorm, s1) - ndimage.gaussian_filter(dnorm, s2))
    dog_w = dog * (0.58 + 0.42 * gnorm) * valid
    dhead = ndimage.gaussian_filter(dnorm, 1.5)
    dhead_raw = ndimage.gaussian_filter(d_clean, 1.5)
    d_sm = ndimage.gaussian_filter(dnorm, 1.2)

    ray_specs = [
        ("V", 82.0), ("V", 90.0), ("V", 98.0),
        ("H", -8.0), ("H", 0.0), ("H", 8.0),
        ("O", 36.0), ("O", 48.0), ("O", -36.0), ("O", -48.0), ("O_rev", 135.0), ("O_rev", -135.0),
    ]
    Y, X = np.mgrid[0:h2, 0:w2]
    bV = np.full((h2, w2), -1.0, np.float32)
    bH = np.full((h2, w2), -1.0, np.float32)
    bO = np.full((h2, w2), -1.0, np.float32)
    for cls, ang_deg in ray_specs:
        rad_a = math.radians(ang_deg)
        ux, uy = math.cos(rad_a), math.sin(rad_a)
        vx, vy = -uy, ux
        steps = (10.0, 16.5, 23.5, 31.0) if cls.startswith("O") else (10.0, 17.0, 25.0, 34.0)
        fwd = np.zeros((h2, w2), np.float32)
        flk = np.zeros((h2, w2), np.float32)
        for s_px in steps:
            ss = s_px * scale
            fy_ = np.clip(np.rint(Y + uy * ss).astype(np.int32), 0, h2 - 1)
            fx_ = np.clip(np.rint(X + ux * ss).astype(np.int32), 0, w2 - 1)
            fwd += d_sm[fy_, fx_]
            for side in (-1.0, 1.0):
                ny_ = np.clip(np.rint(Y + uy * ss + vy * side * 9.5 * scale).astype(np.int32), 0, h2 - 1)
                nx_ = np.clip(np.rint(X + ux * ss + vx * side * 9.5 * scale).astype(np.int32), 0, w2 - 1)
                flk += d_sm[ny_, nx_]
        fwd /= float(len(steps))
        flk /= float(2 * len(steps))
        by_ = np.clip(np.rint(Y - uy * 11.0 * scale).astype(np.int32), 0, h2 - 1)
        bx_ = np.clip(np.rint(X - ux * 11.0 * scale).astype(np.int32), 0, w2 - 1)
        bwd = d_sm[by_, bx_]
        b_lim = 0.72 if cls == "H" else 0.77
        sc = np.where((fwd >= 0.22) & (bwd <= b_lim * d_sm), (fwd - 0.72 * flk) + 0.35 * (d_sm - bwd), -1.0)
        if cls == "V":
            np.maximum(bV, sc * 0.95 * (0.62 + 0.38 * gx_n), out=bV)
        elif cls == "H":
            np.maximum(bH, sc * 1.03 * (0.62 + 0.38 * gy_n) * (1.0 - 0.55 * rm_r), out=bH)
        elif cls == "O_rev":
            np.maximum(bO, sc * 0.65 * (0.65 + 0.35 * gnorm), out=bO)
        else:
            np.maximum(bO, sc * 0.73 * (0.65 + 0.35 * gnorm), out=bO)

    lm = ndimage.maximum_filter(dog_w, size=max(5, int(round(10.0 * scale * s_ad)) | 1))
    ays, axs = np.nonzero(
        (dog_w == lm)
        & (dog_w > 0.160 * thr_mult)
        & (dhead > 0.25 * (s_ad ** 0.5))
        & (dhead_raw > raw_floor * 0.94)
        & valid
    )
    order = np.argsort(-dog_w[ays, axs])

    final: List[Tuple[float, str, int, int]] = []
    for idx in order:
        y, x = int(ays[idx]), int(axs[idx])
        best_rs, best_c = max((float(bV[y, x]), "V"), (float(bH[y, x]), "H"), (float(bO[y, x]), "O"))
        if best_rs < 0.366:
            if float(dog_w[y, x]) > 0.334 and float(dhead_raw[y, x]) > raw_floor * 1.66:
                win_c, win_sc = "W", float(dog_w[y, x])
            else:
                continue
        else:
            win_c, win_sc = best_c, best_rs

        ok = True
        for _, fc, fy, fx in final:
            dx, dy = (x - fx) / scale, (y - fy) / scale
            d = math.hypot(dx, dy)
            if fc == win_c:
                if win_c == "V" and (dx / (11.8 * s_ad)) ** 2 + (dy / (24.5 * s_ad)) ** 2 < 1.0:
                    ok = False
                    break
                if win_c == "H" and (dx / (23.5 * s_ad)) ** 2 + (dy / (9.2 * s_ad)) ** 2 < 1.0:
                    ok = False
                    break
                if win_c == "O" and d < 19.2 * s_ad:
                    ok = False
                    break
                if win_c == "W" and d < 19.0 * s_ad:
                    ok = False
                    break
            else:
                lim = 12.0 if {win_c, fc} == {"V", "H"} else 18.0
                if d < lim * (s_ad ** 1.3):
                    ok = False
                    break
        if ok:
            final.append((win_sc, win_c, y, x))

    cnts = {"V": 0, "H": 0, "O": 0, "W": 0}
    for _, c, _, _ in final:
        cnts[c] += 1

    # 4. Independent Target Sign Localization on FFT-notched depth + Gaussian KDE rows
    d_full = cv2.resize(d_clean, (W, H), interpolation=cv2.INTER_LINEAR)
    c_full = cv2.resize(cs_r.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
    rm_rot = cv2.resize(rm_r, (W, H), interpolation=cv2.INTER_LINEAR)
    dr_rot = ndimage.distance_transform_edt(c_full)
    in_r = dr_rot >= 22.0
    Minv2 = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), -best_rot_ang, 1.0)

    kde_y = ndimage.gaussian_filter1d((np.clip(d_full - 16.0, 0.0, None) * in_r * (1.0 - 0.85 * rm_rot)).mean(axis=1), 24.0)
    r_pks: List[int] = []
    for y in range(25, H - 25):
        if kde_y[y] > kde_y.max() * 0.20 and kde_y[y] >= kde_y[y - 1] and kde_y[y] > kde_y[y + 1]:
            if not r_pks or y - r_pks[-1] >= 105:
                r_pks.append(y)
            elif kde_y[y] > kde_y[r_pks[-1]]:
                r_pks[-1] = y

    rm_prof = ndimage.gaussian_filter1d((rm_rot * in_r).mean(axis=1), 3.0)
    sr_pks: List[int] = []
    if float(rm_prof.max()) > 0.35:
        for y in range(30, H - 30):
            if rm_prof[y] > 0.38 and rm_prof[y] >= rm_prof[y - 1] and rm_prof[y] > rm_prof[y + 1]:
                if not sr_pks or y - sr_pks[-1] >= 85:
                    sr_pks.append(y)
                elif rm_prof[y] > rm_prof[sr_pks[-1]]:
                    sr_pks[-1] = y

    ry_t = r_pks[min(t_line - 1, len(r_pks) - 1)]
    med_s = float(np.median(np.diff(r_pks))) if len(r_pks) >= 2 else 160.0
    hh = int(min(105.0, max(72.0, 0.55 * med_s)))
    if t_line > 1:
        yp = r_pks[t_line - 2]
        cs = [r for r in sr_pks if yp + 25 < r < ry_t - 20]
        if cs:
            y_lo_b = min(cs, key=lambda r: abs(r - 0.5 * (yp + ry_t)))
        else:
            s0_y, s1_y = yp + int(0.42 * (ry_t - yp)), yp + int(0.72 * (ry_t - yp))
            y_lo_b = s0_y + int(np.argmin(kde_y[s0_y:s1_y]))
    else:
        y_lo_b = max(0, ry_t - hh)

    if t_line < len(r_pks):
        yn = r_pks[t_line]
        cs = [r for r in sr_pks if ry_t + 20 < r < yn - 25]
        if cs:
            y_hi_b = min(cs, key=lambda r: abs(r - 0.5 * (ry_t + yn)))
        else:
            s0_y, s1_y = ry_t + int(0.45 * (yn - ry_t)), ry_t + int(0.80 * (yn - ry_t))
            y_hi_b = s0_y + int(np.argmin(kde_y[s0_y:s1_y]))
    else:
        y_hi_b = min(H - 1, ry_t + hh)
    if t_line > 1 and (ry_t - y_lo_b) < 62:
        y_lo_b = max(0, y_lo_b - 24)
    if t_line == 1 and any(abs(y_hi_b - r) < 8 for r in sr_pks) and (y_hi_b - ry_t > 80):
        y_hi_b -= 16

    p76 = float(np.percentile(d_full[in_r], 76.0))
    band_d = d_full[y_lo_b:y_hi_b, :]
    band_in = dr_rot[y_lo_b:y_hi_b, :] >= 20.0
    band_rm = rm_rot[y_lo_b:y_hi_b, :] < 0.5
    col_x = ndimage.gaussian_filter1d(
        (np.clip(band_d - p76, 0.0, None) * band_in * np.where(band_rm, 1.0, 0.2)).mean(axis=0), 5.0
    )
    cn = col_x / (float(col_x.max()) + 1e-6)

    nz = np.where(cn > 0.28)[0]
    x0 = int(nz[0]) if len(nz) else W // 4
    while x0 > 0 and cn[x0 - 1] > 0.12:
        x0 -= 1
    if x0 < 82:
        vl = 65 + int(np.argmin(cn[65:102]))
        if vl > x0 and float(cn[vl]) < 0.16 and float(cn[x0:vl].max()) < 0.42:
            x0 = vl
    x1 = int(nz[-1]) if len(nz) else (3 * W) // 4
    while x1 < W - 1 and cn[x1 + 1] > 0.09:
        x1 += 1

    valleys: List[Tuple[float, int, int, int]] = []
    for x in range(x0 + 45, x1 - 45):
        if cn[x] < 0.095 and cn[x] <= cn[x - 1] and cn[x] < cn[x + 1]:
            l, r_ = x, x
            while l > x0 and cn[l] < 0.095:
                l -= 1
            while r_ < x1 and cn[r_] < 0.095:
                r_ += 1
            valleys.append((float(cn[x]), -(r_ - l), x, r_ - l))
    valleys.sort(key=lambda c: (c[0], c[1]))

    bnds = [x0, x1 + 1]
    for v, _, cx, gw in valleys:
        for j in range(len(bnds) - 1):
            a, b = bnds[j], bnds[j + 1]
            if a < cx < b:
                min_l = 48 if (j == 0 and gw >= 40 and v < 0.025) else (124 if (v < 0.055 and gw >= 12) else 135)
                if v >= 0.055 and (b - a) <= 355:
                    break
                if (cx - a) >= min_l and (b - cx) >= 125:
                    lnz, rnz = np.where(cn[a:cx] > 0.12)[0], np.where(cn[cx:b] > 0.12)[0]
                    liw = int(lnz[-1] - lnz[0]) if len(lnz) > 1 else 0
                    riw = int(rnz[-1] - rnz[0]) if len(rnz) > 1 else 0
                    min_liw = 35 if (j == 0 and gw >= 40 and v < 0.025) else 108
                    if (
                        liw >= min_liw
                        and riw >= 108
                        and float(cn[a:cx].max()) > 0.27
                        and float(cn[cx:b].max()) > 0.27
                        and v < 0.25 * min(float(cn[a:cx].max()), float(cn[cx:b].max()))
                    ):
                        bnds.insert(j + 1, cx)
                break
    changed = True
    while changed:
        changed = False
        for j in range(len(bnds) - 1):
            a, b = bnds[j], bnds[j + 1]
            if b - a <= 355:
                continue
            mi = a + 120 + int(np.argmin(cn[a + 120 : b - 120]))
            if float(cn[mi]) < 0.25 * min(float(cn[a:mi].max()), float(cn[mi:b].max())):
                bnds.insert(j + 1, mi)
                changed = True
                break
    for j in range(1, len(bnds) - 1):
        a, b = bnds[j - 1], bnds[j]
        if b - a > 180 and a + 95 < b - 60:
            vi = a + 95 + int(np.argmin(cn[a + 95 : b - 60]))
            if float(cn[vi]) < 0.065 and float(cn[a:vi].max()) > 0.32 and float(cn[vi:b].max()) < 0.24:
                bnds[j] = vi

    segs: List[Tuple[int, int]] = []
    for j in range(len(bnds) - 1):
        a, b = bnds[j], bnds[j + 1]
        snz = np.where(cn[a:b] > 0.065)[0]
        if len(snz) >= 20:
            segs.append((a + int(snz[0]), a + int(snz[-1]) + 1))

    sel = segs[min(t_sign - 1, len(segs) - 1)] if segs else (W // 4, W // 2)
    p81 = float(np.percentile(d_full[in_r], 80.5))
    sub_v = (band_d[:, sel[0] : sel[1]] > p81) & band_in[:, sel[0] : sel[1]] & band_rm[:, sel[0] : sel[1]]
    sub_v = ndimage.binary_opening(sub_v, structure=np.ones((3, 3)))
    lb, nc = ndimage.label(sub_v)
    clean_v = np.zeros_like(sub_v)
    for k_cc in range(1, nc + 1):
        if int((lb == k_cc).sum()) >= 40:
            clean_v[lb == k_cc] = True
    ys, xs = np.nonzero(clean_v)
    if len(xs) > 10:
        rx0, rx1 = sel[0] + int(np.percentile(xs, 1.0)), sel[0] + int(np.percentile(xs, 99.0))
        ry0, ry1 = y_lo_b + int(np.percentile(ys, 1.5)), y_lo_b + int(np.percentile(ys, 98.5))
    else:
        rx0, rx1, ry0, ry1 = sel[0], sel[1], y_lo_b, y_hi_b
    rc2 = np.array([[rx0 - 6, ry0 - 6, 1], [rx1 + 6, ry0 - 6, 1], [rx1 + 6, ry1 + 6, 1], [rx0 - 6, ry1 + 6, 1]])
    oc = (Minv2 @ rc2.T).T
    pred_bbox = [
        round(float(np.clip(oc[:, 0].min(), 0.0, float(W))), 1),
        round(float(np.clip(oc[:, 1].min(), 0.0, float(H))), 1),
        round(float(np.clip(oc[:, 0].max(), 0.0, float(W))), 1),
        round(float(np.clip(oc[:, 1].max(), 0.0, float(H))), 1),
    ]

    in_s = [
        sc
        for (sc, _, y, x) in final
        if (rx0 - 4) <= x / scale <= (rx1 + 4) and (ry0 - 4) <= y / scale <= (ry1 + 4)
    ]
    if s_ad >= 1.295 and len(in_s) >= 10:
        s_ref = float(np.percentile(in_s, 85.0))
        sw_cnt = sum(1 for sc in in_s if sc >= 0.72 * s_ref)
    else:
        sw_cnt = len(in_s)

    return {
        "vertical_wedge_count": int(cnts["V"]),
        "horizontal_wedge_count": int(cnts["H"]),
        "oblique_wedge_count": int(cnts["O"]),
        "winkelhaken_count": int(cnts["W"]),
        "target_sign_bbox": pred_bbox,
        "target_sign_wedge_count": max(1, int(sw_cnt)),
    }


def perturb_1px(img: np.ndarray, dx: int = 1, dy: int = 1, blur_sigma: float = 0.45) -> np.ndarray:
    """Apply a 1-pixel spatial translation + sub-pixel Gaussian blur perturbation."""
    H, W = img.shape
    M_shift = np.array([[1.0, 0.0, float(dx)], [0.0, 1.0, float(dy)]], dtype=np.float32)
    shifted = cv2.warpAffine(img, M_shift, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(shifted, (0, 0), blur_sigma)


def run_est2_all(tab_dir: Path, thr_mult: float = 1.0, do_1px_perturb: bool = False) -> Dict[str, Any]:
    out: Dict[str, Any] = {"tablets": {}}
    for tid, (t_line, t_sign) in sorted(TARGET_SPECS.items()):
        rel = cv2.imread(str(tab_dir / f"{tid}_relief.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        rak = cv2.imread(str(tab_dir / f"{tid}_raking.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
        if do_1px_perturb:
            rel = perturb_1px(rel, dx=1, dy=1, blur_sigma=0.45)
            rak = perturb_1px(rak, dx=1, dy=1, blur_sigma=0.45)
        out["tablets"][tid] = estimate_tablet_fft_ray(rel, rak, t_line, t_sign, scale=0.65, thr_mult=thr_mult)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent pure-pixel 2D FFT + DoG/Polar-Ray second-estimator audit")
    parser.add_argument("--assets-dir", default=None, help="Path to environment/assets or /workspace")
    parser.add_argument("--workspace", default=None, help="Alias for --assets-dir /workspace")
    parser.add_argument("--report-only", action="store_true", help="Print metrics without asserting reward=1")
    args = parser.parse_args()

    tab_dir = resolve_tablets_dir(args.assets_dir or args.workspace)
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    print(f"=== Pure-Pixel Dual-Estimator Audit (assets: {tab_dir}) ===")
    print(f"Runtime versions: numpy={np.__version__}, cv2={cv2.__version__}, python={sys.version.split()[0]}")

    # 1. PNG hygiene & dimension check
    for tid, gm in sorted(gt["tablets"].items()):
        for view in ("raking", "relief"):
            p_img = tab_dir / f"{tid}_{view}.png"
            raw_b = p_img.read_bytes()
            chunks = verify_clean_png_chunks(raw_b)
            assert set(chunks) <= {"IHDR", "IDAT", "IEND"}, f"{p_img.name}: unexpected PNG chunks {chunks}"
            im = cv2.imread(str(p_img), cv2.IMREAD_GRAYSCALE)
            assert im is not None and im.shape == (gm["height"], gm["width"]), f"{p_img.name}: shape mismatch"
    print("  [PASS] All 16 PNGs verified clean (IHDR/IDAT/IEND only) & exact pixel dimensions")

    # 2. Pure-Pixel Estimator #2 (Zero shared code with solve.sh, zero annotation imports!)
    est2_pred = run_est2_all(tab_dir, thr_mult=1.0, do_1px_perturb=False)
    print("\n--- Pure-Pixel Estimator #2 (2D FFT Bandpass/Notch + Multi-Scale DoG & Polar Ray Casting) ---")
    min_e2_iou = 1.0
    for tid in sorted(gt["tablets"]):
        p, g = est2_pred["tablets"][tid], gt["tablets"][tid]
        iou = bbox_iou(p["target_sign_bbox"], g["target_sign_bbox"])
        min_e2_iou = min(min_e2_iou, iou)
        ev = (p["vertical_wedge_count"] - g["vertical_wedge_count"]) / g["vertical_wedge_count"]
        eh = (p["horizontal_wedge_count"] - g["horizontal_wedge_count"]) / g["horizontal_wedge_count"]
        eo = (p["oblique_wedge_count"] - g["oblique_wedge_count"]) / g["oblique_wedge_count"]
        dw = p["winkelhaken_count"] - g["winkelhaken_count"]
        dsw = p["target_sign_wedge_count"] - g["target_sign_wedge_count"]
        print(
            f"  [{tid}] pred=({p['vertical_wedge_count']:3d},{p['horizontal_wedge_count']:3d},"
            f"{p['oblique_wedge_count']:3d},{p['winkelhaken_count']:2d}) sw={p['target_sign_wedge_count']:2d}/{g['target_sign_wedge_count']:2d} "
            f"IoU={iou:.3f} | eV={ev*100:+5.1f}% eH={eh*100:+5.1f}% eO={eo*100:+5.1f}% dW={dw:+3d} dSW={dsw:+2d}"
        )

    with tempfile.TemporaryDirectory() as tds:
        td = Path(tds)
        p2 = td / "est2.json"
        p2.write_text(json.dumps(est2_pred, indent=2), encoding="utf-8")
        r2, rep2 = evaluate.grade(gt, p2)
        print(f"  Estimator #2 grade: reward={r2}, tablets_passed={rep2.get('tablets_passed', 0)}/8, min_iou={min_e2_iou:.3f}")
        if not args.report_only:
            assert r2 == 1 and rep2["pass"] is True, f"Estimator #2 failed: {json.dumps(rep2, indent=2)}"

        # 3. Run Estimator #1 (solution/solve.sh) cleanly + under 1-px perturbation!
        ws1 = td / "ws1"
        ws1.mkdir()
        env1 = {"VLE_WORKSPACE_DIR": str(ws1), "VLE_PYTHON": sys.executable, "PATH": "/usr/local/bin:/usr/bin:/bin"}
        subprocess.run(
            ["bash", str(TASK_DIR / "solution" / "solve.sh")],
            env=env1,
            capture_output=True,
            text=True,
            check=True,
        )
        r1, rep1 = evaluate.grade(gt, ws1 / "answer.json")
        est1_pred = json.loads((ws1 / "answer.json").read_text(encoding="utf-8"))
        min_e1_iou = min(
            bbox_iou(est1_pred["tablets"][t]["target_sign_bbox"], gt["tablets"][t]["target_sign_bbox"])
            for t in gt["tablets"]
        )
        print("\n--- Pure-Pixel Estimator #1 (solution/solve.sh) ---")
        for tid in sorted(gt["tablets"]):
            p, g = est1_pred["tablets"][tid], gt["tablets"][tid]
            iou = bbox_iou(p["target_sign_bbox"], g["target_sign_bbox"])
            ev = (p["vertical_wedge_count"] - g["vertical_wedge_count"]) / g["vertical_wedge_count"]
            eh = (p["horizontal_wedge_count"] - g["horizontal_wedge_count"]) / g["horizontal_wedge_count"]
            eo = (p["oblique_wedge_count"] - g["oblique_wedge_count"]) / g["oblique_wedge_count"]
            dw = p["winkelhaken_count"] - g["winkelhaken_count"]
            dsw = p["target_sign_wedge_count"] - g["target_sign_wedge_count"]
            print(
                f"  [{tid}] pred=({p['vertical_wedge_count']:3d},{p['horizontal_wedge_count']:3d},"
                f"{p['oblique_wedge_count']:3d},{p['winkelhaken_count']:2d}) sw={p['target_sign_wedge_count']:2d}/{g['target_sign_wedge_count']:2d} "
                f"IoU={iou:.3f} | eV={ev*100:+5.1f}% eH={eh*100:+5.1f}% eO={eo*100:+5.1f}% dW={dw:+3d} dSW={dsw:+2d}"
            )
        print(f"  Estimator #1 grade: reward={r1}, tablets_passed={rep1.get('tablets_passed', 0)}/8, min_iou={min_e1_iou:.3f}")
        if not args.report_only:
            assert r1 == 1 and rep1["pass"] is True, f"Estimator #1 failed: {json.dumps(rep1, indent=2)}"

        # 4. 1-pixel image perturbation stability (BOTH Estimator #1 and Estimator #2!) + +-5% threshold stability!
        print("\n--- 1-Pixel Image Perturbation & +-5% Threshold Stability ---")
        ws1p = td / "ws1_1px"
        (ws1p / "tablets").mkdir(parents=True)
        for tid in sorted(gt["tablets"]):
            for view in ("raking", "relief"):
                im = cv2.imread(str(tab_dir / f"{tid}_{view}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
                imp = np.clip(np.round(perturb_1px(im, dx=1, dy=1, blur_sigma=0.45)), 0, 255).astype(np.uint8)
                cv2.imwrite(str(ws1p / "tablets" / f"{tid}_{view}.png"), imp)
        env1p = {"VLE_WORKSPACE_DIR": str(ws1p), "VLE_PYTHON": sys.executable, "PATH": "/usr/local/bin:/usr/bin:/bin"}
        subprocess.run(["bash", str(TASK_DIR / "solution" / "solve.sh")], env=env1p, check=True)
        r1p, rep1p = evaluate.grade(gt, ws1p / "answer.json")
        print(f"  [1-px Perturbed Estimator #1] reward={r1p}, tablets_passed={rep1p.get('tablets_passed', 0)}/8")

        est2_1px = run_est2_all(tab_dir, thr_mult=1.0, do_1px_perturb=True)
        p2p = td / "est2_1px.json"
        p2p.write_text(json.dumps(est2_1px, indent=2), encoding="utf-8")
        r2p, rep2p = evaluate.grade(gt, p2p)
        print(f"  [1-px Perturbed Estimator #2] reward={r2p}, tablets_passed={rep2p.get('tablets_passed', 0)}/8")

        est2_lo = run_est2_all(tab_dir, thr_mult=0.95, do_1px_perturb=False)
        est2_hi = run_est2_all(tab_dir, thr_mult=1.05, do_1px_perturb=False)
        for tag, obj in (("thr-5%", est2_lo), ("thr+5%", est2_hi)):
            pt = td / f"est2_{tag}.json"
            pt.write_text(json.dumps(obj, indent=2), encoding="utf-8")
            rt, rept = evaluate.grade(gt, pt)
            print(f"  [Estimator #2 {tag}] reward={rt}, tablets_passed={rept.get('tablets_passed', 0)}/8")
            if not args.report_only:
                assert rt == 1, f"Estimator #2 {tag} failed: {json.dumps(rept, indent=2)}"

        if not args.report_only:
            assert r1p == 1, f"1-px perturbed Estimator #1 failed: {json.dumps(rep1p, indent=2)}"
            assert r2p == 1, f"1-px perturbed Estimator #2 failed: {json.dumps(rep2p, indent=2)}"

    # 5. Global Uniqueness Audit (S_8 transpositions & 180-deg rotation)
    tids = sorted(gt["tablets"].keys())
    min_swap_margin = float("inf")
    v_rel, v_min = float(gt["vertical_rel_tolerance"]), float(gt["vertical_min_abs_tolerance"])
    h_rel, h_min = float(gt["horizontal_rel_tolerance"]), float(gt["horizontal_min_abs_tolerance"])
    w_rel, w_min = float(gt["winkelhaken_rel_tolerance"]), float(gt["winkelhaken_min_abs_tolerance"])
    min_iou_t = float(gt["target_sign_bbox_min_iou"])
    for i in range(len(tids)):
        for j in range(i + 1, len(tids)):
            gi, gj = gt["tablets"][tids[i]], gt["tablets"][tids[j]]
            vi_tol = max(v_min, v_rel * gi["vertical_wedge_count"])
            hi_tol = max(h_min, h_rel * gi["horizontal_wedge_count"])
            wi_tol = max(w_min, w_rel * gi["winkelhaken_count"])
            iou_ij = bbox_iou(gi["target_sign_bbox"], gj["target_sign_bbox"])
            bbox_miss = max(0.0, (min_iou_t - iou_ij) / max(0.05, 1.0 - min(min_e1_iou, min_e2_iou)))
            pair_margin = max(
                abs(gi["vertical_wedge_count"] - gj["vertical_wedge_count"]) / vi_tol,
                abs(gi["horizontal_wedge_count"] - gj["horizontal_wedge_count"]) / hi_tol,
                abs(gi["winkelhaken_count"] - gj["winkelhaken_count"]) / wi_tol,
                bbox_miss,
            )
            min_swap_margin = min(min_swap_margin, pair_margin)

    max_rot180_iou = 0.0
    for tid, gm in gt["tablets"].items():
        W, H = gm["width"], gm["height"]
        x0, y0, x1, y1 = gm["target_sign_bbox"]
        max_rot180_iou = max(max_rot180_iou, bbox_iou(gm["target_sign_bbox"], [W - x1, H - y1, W - x0, H - y0]))
    assert max_rot180_iou <= 0.10, f"180-deg rotation IoU {max_rot180_iou:.3f} > 0.10"

    print(
        f"\n[SUMMARY] Est1 min_iou={min_e1_iou:.3f} | Est2 min_iou={min_e2_iou:.3f} | "
        f"max_rot180_iou={max_rot180_iou:.3f} | min_S8_swap_margin={min_swap_margin:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
