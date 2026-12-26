#!/usr/bin/env bash
set -euo pipefail

python3 - << 'PYEOF'
"""Reference photometric-dipole & 2x3 Braille lattice solver for comm-braille-embossed-shadow-001.

Applies a directional grazing-light highlight-minus-shadow dipole matched filter
tuned to convex front-side domes (suppressing concave reverse-page interpoint
dimples via ReLU rectification), rectifies sub-degree page skew via projection
sharpness maximization, recovers the periodic 2x3 Braille lattice pitch and phase,
clusters raised vs. flat dot slots by 1D 2-means thresholding, and decodes every
active cell using the Grade-1 Braille lookup table in manifest.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

WS = Path("/workspace")
MANIFEST = json.loads((WS / "manifest.json").read_text(encoding="utf-8"))
SYMBOL_TABLE: dict[str, str] = MANIFEST["symbol_table"]


def make_dipole_kernel(sigma: float = 2.0, radius: int = 5) -> np.ndarray:
    """Bright-left, dark-right convex bump dipole kernel for left-grazing light."""
    ax = np.arange(-radius, radius + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax)
    k = (-xx / (sigma ** 2)) * np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    k -= k.mean()
    k /= float(np.linalg.norm(k)) + 1e-8
    return k


def decode_plate(gray: np.ndarray) -> dict[str, object]:
    h, w = gray.shape
    hp = gray.astype(np.float32) - cv2.GaussianBlur(gray.astype(np.float32), (15, 15), 4.0)
    kern = make_dipole_kernel(sigma=2.0, radius=5)
    # Keep strictly positive convex front-side highlight-shadow dipoles; reject concave rear dimples
    resp = np.maximum(0.0, cv2.filter2D(hp, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT))

    # 1. Coarse-to-fine skew rectification maximizing horizontal row-projection sharpness
    cx_img, cy_img = w / 2.0, h / 2.0
    best_ang = 0.0
    best_sharp = -1.0
    for ang in np.linspace(-3.8, 3.8, 39):
        M = cv2.getRotationMatrix2D((cx_img, cy_img), float(ang), 1.0)
        rot = cv2.warpAffine(resp, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        proj = rot[10 : h - 10, 8 : w - 8].mean(axis=1)
        sharp = float(np.sum(proj ** 2))
        if sharp > best_sharp:
            best_sharp = sharp
            best_ang = float(ang)
    for ang in np.linspace(best_ang - 0.35, best_ang + 0.35, 15):
        M = cv2.getRotationMatrix2D((cx_img, cy_img), float(ang), 1.0)
        rot = cv2.warpAffine(resp, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        proj = rot[10 : h - 10, 8 : w - 8].mean(axis=1)
        sharp = float(np.sum(proj ** 2))
        if sharp > best_sharp:
            best_sharp = sharp
            best_ang = float(ang)

    M = cv2.getRotationMatrix2D((cx_img, cy_img), best_ang, 1.0)
    rot = cv2.warpAffine(resp, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

    # 2. Locate the 3 equidistant horizontal dot rows (y0, y0 + dy, y0 + 2*dy)
    y_prof = np.percentile(rot[:, 8 : w - 8], 92, axis=1)
    y_prof = cv2.GaussianBlur(y_prof.reshape(-1, 1), (1, 3), 0.7).ravel()
    y_idx = np.arange(h, dtype=np.float32)
    best_y_sc = -1e18
    best_y0, best_dy = h / 2.0 - 10.5, 10.5
    for dy in np.linspace(8.5, 12.8, 44):
        for y0 in np.linspace(h * 0.20, h * 0.58 - dy, 65):
            ys = [y0, y0 + dy, y0 + 2.0 * dy]
            if ys[2] >= h - 8 or ys[0] < 8:
                continue
            vals = [float(np.interp(y, y_idx, y_prof)) for y in ys]
            gaps = [
                float(np.interp(y0 + 0.5 * dy, y_idx, y_prof)),
                float(np.interp(y0 + 1.5 * dy, y_idx, y_prof)),
                float(np.interp(y0 - 0.5 * dy, y_idx, y_prof)),
                float(np.interp(y0 + 2.5 * dy, y_idx, y_prof)),
            ]
            center_pen = 0.025 * abs((y0 + dy) - h * 0.5)
            sc = sum(vals) - 0.65 * sum(gaps) - center_pen
            if sc > best_y_sc:
                best_y_sc = sc
                best_y0, best_dy = float(y0), float(dy)

    ys_rows = [best_y0, best_y0 + best_dy, best_y0 + 2.0 * best_dy]
    row_sigs = np.stack(
        [
            rot[max(0, int(round(yr)) - 2) : min(h, int(round(yr)) + 3), :].max(axis=0)
            for yr in ys_rows
        ],
        axis=0,
    )
    comb_x = row_sigs.max(axis=0)
    xs_arr = np.arange(w, dtype=np.float32)

    # 3. Coarse-to-fine periodic Braille cell lattice recovery (dx_cell, dx_dot, phase)
    best_x_sc = -1e18
    best_params = (25.2, 10.5, 16.0)
    for dx_cell in np.linspace(23.2, 27.6, 23):
        for ratio in (0.38, 0.41, 0.44):
            dx_dot = dx_cell * ratio
            for phase in np.linspace(0.0, dx_cell, 26, endpoint=False):
                ks = np.arange(0, int((w - 8 - phase) / dx_cell) + 1)
                c0 = phase + ks * dx_cell
                c1 = c0 + dx_dot
                valid = (c0 >= 6) & (c1 <= w - 6)
                c0, c1 = c0[valid], c1[valid]
                if len(c0) < 4:
                    continue
                g0 = c0 + 0.5 * dx_dot
                g1 = c1 + 0.5 * (dx_cell - dx_dot)
                g1 = g1[g1 <= w - 6]
                on_e = float(np.interp(c0, xs_arr, comb_x).sum() + np.interp(c1, xs_arr, comb_x).sum())
                off_e = float(np.interp(g0, xs_arr, comb_x).sum() + np.interp(g1, xs_arr, comb_x).sum())
                sc = (on_e - 1.15 * off_e) / max(1, len(c0))
                if sc > best_x_sc:
                    best_x_sc = sc
                    best_params = (float(dx_cell), float(dx_dot), float(phase))

    dc0, dd0, ph0 = best_params
    for dx_cell in np.linspace(dc0 - 0.5, dc0 + 0.5, 11):
        for dx_dot in np.linspace(dd0 - 1.0, dd0 + 1.0, 9):
            for phase in np.linspace(ph0 - 1.5, ph0 + 1.5, 13):
                ks = np.arange(0, int((w - 8 - phase) / dx_cell) + 1)
                c0 = phase + ks * dx_cell
                c1 = c0 + dx_dot
                valid = (c0 >= 6) & (c1 <= w - 6)
                c0, c1 = c0[valid], c1[valid]
                if len(c0) < 4:
                    continue
                g0 = c0 + 0.5 * dx_dot
                g1 = c1 + 0.5 * (dx_cell - dx_dot)
                g1 = g1[g1 <= w - 6]
                on_e = float(np.interp(c0, xs_arr, comb_x).sum() + np.interp(c1, xs_arr, comb_x).sum())
                off_e = float(np.interp(g0, xs_arr, comb_x).sum() + np.interp(g1, xs_arr, comb_x).sum())
                sc = (on_e - 1.15 * off_e) / max(1, len(c0))
                if sc > best_x_sc:
                    best_x_sc = sc
                    best_params = (float(dx_cell), float(dx_dot), float(phase))

    dx_cell, dx_dot, phase = best_params

    # 4. Sample all 6 dot slots per cell and separate raised vs. flat via 1D 2-means clustering
    ks = np.arange(0, int((w - 6 - phase) / dx_cell) + 1)
    cell_scores: list[list[float]] = []
    for k in ks:
        x_l = phase + k * dx_cell
        x_r = x_l + dx_dot
        if x_l < 5 or x_r > w - 5:
            continue
        dv = []
        for col_x in (x_l, x_r):
            xi = int(round(col_x))
            for r in range(3):
                dv.append(float(row_sigs[r, max(0, xi - 2) : min(w, xi + 3)].max()))
        cell_scores.append(dv)

    all_vals = np.array([v for dv in cell_scores for v in dv], dtype=np.float32)
    hi_ref = float(np.percentile(all_vals, 92))
    lo_ref = float(np.percentile(all_vals, 25))
    c_lo, c_hi = lo_ref, hi_ref
    for _ in range(15):
        mid = 0.5 * (c_lo + c_hi)
        lo_pts = all_vals[all_vals <= mid]
        hi_pts = all_vals[all_vals > mid]
        if len(lo_pts) > 0:
            c_lo = float(lo_pts.mean())
        if len(hi_pts) > 0:
            c_hi = float(hi_pts.mean())
    thr = max(0.5 * (c_lo + c_hi), 0.36 * hi_ref)

    decoded = ["".join(str(d + 1) for d in range(6) if dv[d] > thr) for dv in cell_scores]
    while decoded and decoded[0] == "":
        decoded.pop(0)
    while decoded and decoded[-1] == "":
        decoded.pop()

    out_chars: list[str] = []
    active_cells = 0
    raised_dots = 0
    prev_sp = False
    for code in decoded:
        if code == "":
            if not prev_sp:
                out_chars.append(" ")
                prev_sp = True
        else:
            prev_sp = False
            active_cells += 1
            raised_dots += len(code)
            out_chars.append(SYMBOL_TABLE.get(code, "?"))

    return {
        "decoded_text": "".join(out_chars),
        "cell_count": int(active_cells),
        "raised_dot_count": int(raised_dots),
    }


def main() -> None:
    out = {"plates": {}}
    for item in MANIFEST["plates"]:
        pid = item["plate_id"]
        gray = np.asarray(Image.open(WS / item["image_path"]).convert("L"), dtype=np.uint8)
        out["plates"][pid] = decode_plate(gray)

    (WS / "answer.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PYEOF
