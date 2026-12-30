#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
py_bin="${VLE_PYTHON:-python3}"

"$py_bin" - "$workspace" <<'PY'
"""Pure-video 3D anisotropic axial-PSF Richardson-Lucy deconvolution solver for bio-embryo-3dzstack-cavitation-001.

Operates strictly on /workspace/embryo_01.mp4..embryo_10.mp4 (zero annotation/mask access):
  1. Decodes each 51-frame 160x160 silent Z-stack video into a 3D intensity volume.
  2. Suppresses isolated single-pixel EMCCD shot spikes and removes broad intra-embryonic
     out-of-focus background domes via 2D rolling white top-hat filtering.
  3. Runs FFT-accelerated 3D anisotropic axial-PSF Richardson-Lucy deconvolution
     (sigma_z = 2.1 slices, sigma_xy = 0.95 px) to collapse axial Z-blur cones.
  4. Detects 3D chromatin cores with per-slice 3D-median cytoplasmic baseline gating
     and saddle-ratio unification of intra-nuclear prophase/perinucleolar doublets.
  5. Reconstructs disjoint 3D blastomere nuclear masks (V_i >= 120.0 um^3, |M_i| >= 108)
     via intensity-modulated physical-um 3D marker competition and local Anscombe-Otsu
     + PSF-skirt boundary thresholding.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy import fft as sfft
from scipy import ndimage

DX_UM, DY_UM, DZ_UM = 0.80, 0.80, 1.75
VOX_UM3 = DX_UM * DY_UM * DZ_UM
MIN_VOXELS = 108
R_XY_MAX_UM = 7.55
DZ_MIN_UM = 5.25
EXPECTED_EMBRYOS = tuple(f"embryo_{i:02d}" for i in range(1, 11))


def read_zstack_mp4(mp4_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    frames: list[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr[:, :, 0])
    cap.release()
    vol = np.stack(frames, axis=0)
    if vol.shape != (51, 160, 160):
        raise RuntimeError(f"Unexpected Z-stack shape {vol.shape} in {mp4_path}")
    return vol


def anscombe_otsu_pos(vals: np.ndarray) -> float:
    if vals.size < 20:
        return float(np.mean(vals)) if vals.size else 0.0
    sq = np.sqrt(np.maximum(vals, 0.0) + 0.375)
    vmin, vmax = float(sq.min()), float(sq.max())
    if vmax - vmin < 1e-4:
        return max(0.0, vmin * vmin - 0.375)
    hist, edges = np.histogram(sq, bins=64, range=(vmin, vmax))
    p = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
    centers = 0.5 * (edges[:-1] + edges[1:])
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    valid = denom > 1e-9
    sb2 = np.zeros_like(denom)
    sb2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]
    t_sq = float(centers[int(np.argmax(sb2))])
    return max(0.0, t_sq * t_sq - 0.375)


def make_axial_otf(fft_shape: tuple[int, int, int] = (80, 160, 160), sig: tuple[float, float, float] = (2.1, 0.95, 0.95)) -> np.ndarray:
    zp, h, w = fft_shape
    kz = sfft.fftfreq(zp)[:, None, None] * (2.0 * math.pi)
    ky = sfft.fftfreq(h)[None, :, None] * (2.0 * math.pi)
    kx = sfft.rfftfreq(w)[None, None, :] * (2.0 * math.pi)
    return np.exp(-0.5 * ((kz * sig[0]) ** 2 + (ky * sig[1]) ** 2 + (kx * sig[2]) ** 2)).astype(np.float32)


OTF_RL = make_axial_otf((80, 160, 160), (2.1, 0.95, 0.95))


def solve_embryo_3d(vol_u8: np.ndarray) -> dict[str, int | float]:
    med2d = ndimage.median_filter(vol_u8, size=(1, 3, 3))
    v_sp = np.where(vol_u8.astype(np.float32) > med2d.astype(np.float32) * 1.6 + 18.0, med2d, vol_u8).astype(np.float32)
    act = vol_u8.max(axis=0) > 0

    er_bg = ndimage.minimum_filter(v_sp, size=(1, 21, 21), mode="nearest")
    dil_bg = ndimage.maximum_filter(er_bg, size=(1, 21, 21), mode="nearest")
    bg_dome = ndimage.gaussian_filter(dil_bg, sigma=(2.0, 7.0, 7.0), mode="nearest")
    v_top = np.maximum(v_sp - bg_dome, 0.0)

    res_in = v_top[:, act]
    low = res_in[res_in <= np.percentile(res_in, 65)]
    nsig = max(float(np.median(np.abs(low - np.median(low)))) * 1.4826 if low.size > 50 else 1.0, 0.75)

    v_med3 = ndimage.median_filter(vol_u8, size=(3, 3, 3)).astype(np.float32)
    bg_z = np.array([np.percentile(v_med3[z][act], 20) for z in range(51)], dtype=np.float32)[:, None, None]
    v_vol = np.maximum(v_sp - bg_z, 0.0)
    v_solid = np.maximum(v_med3 - bg_z, 0.0)

    mip = v_med3.max(axis=0)
    emb_2d = ndimage.binary_fill_holes(mip > max(4.0, float(np.percentile(mip[act], 22)))) & act
    cyto_z = np.array([np.percentile(v_solid[z][emb_2d], 50) if emb_2d.any() else 0.0 for z in range(51)], dtype=np.float32)[:, None, None]
    v_solid_net = np.maximum(v_solid - cyto_z, 0.0)

    # Edge-padded 3D anisotropic axial-PSF Richardson-Lucy deconvolution
    pad = np.pad(v_top.astype(np.float32), ((14, 15), (0, 0), (0, 0)), mode="edge")
    est = np.maximum(pad.copy(), 1e-2)
    damp = np.float32(0.5 * nsig + 0.3)
    for _ in range(9):
        conv = np.maximum(sfft.irfftn(sfft.rfftn(est) * OTF_RL, s=(80, 160, 160)), 1e-4) + damp
        est *= np.maximum(sfft.irfftn(sfft.rfftn(pad / conv) * OTF_RL, s=(80, 160, 160)), 0.0)
    dec_top = est[14:65]

    closed = ndimage.grey_closing(dec_top, size=(1, 3, 3))
    core = ndimage.gaussian_filter(closed, sigma=(1.80, 2.35, 2.35), mode="nearest")
    sm_top = ndimage.gaussian_filter(v_top, sigma=(0.65, 1.15, 1.15), mode="nearest")
    sm_sol = ndimage.gaussian_filter(v_solid_net, sigma=(0.8, 1.4, 1.4), mode="nearest")
    sm_vol = ndimage.gaussian_filter(v_vol, sigma=(0.65, 1.15, 1.15), mode="nearest")

    act_inner = ndimage.binary_erosion(act, iterations=3)
    lmax = (core == ndimage.maximum_filter(core, size=(5, 7, 7))) & act_inner[None, :, :]
    cvals = core[lmax]
    top_k = np.sort(cvals)[::-1][:35]
    ref = float(np.median(top_k[:min(16, len(top_k))]))
    sol_k = np.sort(sm_sol[lmax])[::-1][:35]
    ref_sol = float(np.median(sol_k[:min(16, len(sol_k))]))

    seed_mask = (
        lmax
        & (core >= max(5.5 * nsig, 0.18 * ref))
        & (sm_top >= max(5.0 * nsig, 0.16 * ref))
        & (sm_sol >= max(5.5, 0.24 * ref_sol))
    )
    pts = np.argwhere(seed_mask)
    pvals = core[seed_mask]
    order = np.argsort(-pvals)
    pts, pvals = pts[order], pvals[order]

    seeds: list[np.ndarray] = []
    svals: list[float] = []
    for p, vp in zip(pts, pvals):
        merge = False
        for q, vq in zip(seeds, svals):
            dz_u = abs(float(p[0] - q[0])) * DZ_UM
            dxy_u = math.hypot(float(p[1] - q[1]) * DY_UM, float(p[2] - q[2]) * DX_UM)
            d3 = math.hypot(dz_u, dxy_u)
            if d3 < 4.3:
                merge = True
                break
            if dz_u <= 4.5 and dxy_u <= 8.4:
                ts = np.linspace(0.0, 1.0, 9)[1:-1]
                zs = np.clip(np.round(p[0] + ts * (q[0] - p[0])).astype(int), 0, 50)
                ys = np.clip(np.round(p[1] + ts * (q[1] - p[1])).astype(int), 0, 159)
                xs = np.clip(np.round(p[2] + ts * (q[2] - p[2])).astype(int), 0, 159)
                if float(np.min(core[zs, ys, xs])) > 0.68 * min(vp, vq):
                    merge = True
                    break
            if dxy_u <= 4.2 and dz_u <= 13.0:
                ts = np.linspace(0.0, 1.0, 11)[1:-1]
                zs = np.clip(np.round(p[0] + ts * (q[0] - p[0])).astype(int), 0, 50)
                ys = np.clip(np.round(p[1] + ts * (q[1] - p[1])).astype(int), 0, 159)
                xs = np.clip(np.round(p[2] + ts * (q[2] - p[2])).astype(int), 0, 159)
                if float(np.min(core[zs, ys, xs])) > 0.78 * min(vp, vq):
                    merge = True
                    break
        if not merge:
            seeds.append(p)
            svals.append(float(vp))

    z_n, h_n, w_n = sm_vol.shape
    best_cost = np.full((z_n, h_n, w_n), 1e9, dtype=np.float32)
    assign = np.zeros((z_n, h_n, w_n), dtype=np.int32)
    pks = np.zeros(len(seeds) + 1, dtype=np.float32)

    for idx, p in enumerate(seeds, 1):
        pz, py, px = int(p[0]), int(p[1]), int(p[2])
        pk_box = sm_vol[max(0, pz - 2):min(z_n, pz + 3), max(0, py - 3):min(h_n, py + 4), max(0, px - 3):min(w_n, px + 4)]
        pk = max(float(np.percentile(pk_box, 95)), 1e-3)
        pks[idx] = pk

        z0, z1 = max(0, pz - 13), min(z_n, pz + 14)
        y0, y1 = max(0, py - 19), min(h_n, py + 20)
        x0, x1 = max(0, px - 19), min(w_n, px + 20)
        dz_n = ((np.arange(z0, z1)[:, None, None] - pz) * (DZ_UM * 0.72)) ** 2
        dy_n = ((np.arange(y0, y1)[None, :, None] - py) * DY_UM) ** 2
        dx_n = ((np.arange(x0, x1)[None, None, :] - px) * DX_UM) ** 2
        dist = np.sqrt(dz_n + dy_n + dx_n).astype(np.float32)
        rel_i = np.clip(sm_vol[z0:z1, y0:y1, x0:x1] / pk, 0.0, 1.15)
        cost = dist - 1.65 * rel_i
        cur = best_cost[z0:z1, y0:y1, x0:x1]
        upd = (dist <= 15.0) & (cost < cur)
        best_cost[z0:z1, y0:y1, x0:x1] = np.where(upd, cost, cur)
        assign[z0:z1, y0:y1, x0:x1] = np.where(upd, idx, assign[z0:z1, y0:y1, x0:x1])

    lbl = np.zeros((z_n, h_n, w_n), dtype=np.int32)
    for idx, p in enumerate(seeds, 1):
        pz, py, px = int(p[0]), int(p[1]), int(p[2])
        z0, z1 = max(0, pz - 12), min(z_n, pz + 13)
        y0, y1 = max(0, py - 17), min(h_n, py + 18)
        x0, x1 = max(0, px - 17), min(w_n, px + 18)
        dz_n = ((np.arange(z0, z1)[:, None, None] - pz) * (DZ_UM * 0.72)) ** 2
        dy_n = ((np.arange(y0, y1)[None, :, None] - py) * DY_UM) ** 2
        dx_n = ((np.arange(x0, x1)[None, None, :] - px) * DX_UM) ** 2
        peri = (dz_n + dy_n + dx_n) <= (10.5 ** 2)

        pk = float(pks[idx])
        terr = assign[z0:z1, y0:y1, x0:x1] == idx
        sub_s = sm_vol[z0:z1, y0:y1, x0:x1]
        t_ans = anscombe_otsu_pos(sub_s[terr & peri & (sub_s > 0.8 * nsig)])
        t_phys = 8.5 + 0.138 * pk
        thr = 0.72 * t_phys + 0.28 * t_ans
        sub_m = ndimage.binary_fill_holes(terr & (sub_s >= thr))
        cc, _ = ndimage.label(sub_m)
        sid = cc[pz - z0, py - y0, px - x0]
        if sid > 0:
            lbl[z0:z1, y0:y1, x0:x1][cc == sid] = idx

    slices = ndimage.find_objects(lbl)
    vols_um3: list[float] = []
    cents_um: list[list[float]] = []
    for lid, sl in enumerate(slices, 1):
        if sl is None:
            continue
        sz, sy, sx = sl
        sub = lbl[sz, sy, sx] == lid
        nv = int(sub.sum())
        if nv < MIN_VOXELS:
            continue
        vols_um3.append(nv * VOX_UM3)
        zs, ys, xs = np.nonzero(sub)
        cents_um.append([
            float(np.mean(xs + sx.start + 0.5)) * DX_UM,
            float(np.mean(ys + sy.start + 0.5)) * DY_UM,
            float(np.mean(zs + sz.start + 0.5)) * DZ_UM,
        ])

    n_nuc = len(vols_um3)
    c_arr = np.asarray(cents_um, dtype=np.float64)
    c_env = 0.5 * (np.min(c_arr, axis=0) + np.max(c_arr, axis=0))
    c_cm = np.mean(c_arr, axis=0)
    dip = float(np.linalg.norm(c_cm - c_env))
    rads = np.linalg.norm(c_arr - c_env[None, :], axis=1)
    rcv = float(np.std(rads, ddof=0) / np.mean(rads))
    z_occ = 0
    for i in range(n_nuc):
        for j in range(i + 1, n_nuc):
            if math.hypot(c_arr[i, 0] - c_arr[j, 0], c_arr[i, 1] - c_arr[j, 1]) <= R_XY_MAX_UM and abs(c_arr[i, 2] - c_arr[j, 2]) >= DZ_MIN_UM:
                z_occ += 1

    return {
        "blastomere_3d_count": n_nuc,
        "z_stacked_occlusion_pair_count": z_occ,
        "median_nuclear_volume_um3": round(float(np.median(vols_um3)), 2),
        "blastocoel_cavity_dipole_um": round(dip, 4),
        "trophectoderm_shell_radial_cv": round(rcv, 4),
    }


def main() -> None:
    ws = Path(sys.argv[1])
    embryos_out = {eid: solve_embryo_3d(read_zstack_mp4(ws / f"{eid}.mp4")) for eid in EXPECTED_EMBRYOS}
    out_path = ws / "answer.json"
    out_path.write_text(json.dumps({"embryos": embryos_out}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PY
chmod +x "${BASH_SOURCE[0]}" 2>/dev/null || true
