#!/usr/bin/env python3
"""Independent zero-cv2, zero-human-mask pure-video 3D Fourier Wiener + Polyhedral Mesh second estimator audit.

Reconciles strictly from the 10 raw silent MP4 Z-stack videos against Broad Institute BBBC050
3D ground truth (`tests/gt.json`) AND against `solution/solve.sh` with ZERO human-mask initialization
and ZERO OpenCV (`cv2`) imports:
  1. Decodes all 10 silent `.mp4` Z-stack sweep videos via `ffmpeg` rawvideo gray stream (`0` cv2).
  2. Applies 3D frequency-domain edge-padded Tikhonov-Wiener axial PSF deconvolution
     (distinct from `solve.sh`'s iterative multiplicative Richardson-Lucy solver).
  3. Localizes 3D chromatin cores and reconstructs closed outward-oriented 3D triangular
     polyhedral surface meshes on the [0..51]x[0..160]x[0..160] voxel-corner lattice.
  4. Applies volume-preserving 3D Taubin passband relaxation and evaluates closed-form 3D
     tetrahedral Divergence-Theorem polyhedral volumes and surface-integral centroids in um.
  5. Verifies +-10% PSF scale perturbation invariance (scale in {0.90, 1.00, 1.10}: all score reward = 1).
  6. Runs pure-video 3D nuclear vs background fluorescence Welch t-test.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
from scipy import fft as sfft
from scipy import ndimage

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "tests"))
import evaluate  # noqa: E402

EXPECTED_EMBRYOS = tuple(f"embryo_{i:02d}" for i in range(1, 11))
DX_UM, DY_UM, DZ_UM = 0.80, 0.80, 1.75
VOX_UM3 = DX_UM * DY_UM * DZ_UM
MIN_VOL_UM3 = 120.0
R_XY_MAX_UM = 7.55
DZ_MIN_UM = 5.25


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "embryo_01.mp4").is_file():
            return cli_dir
        raise FileNotFoundError(f"embryo_01.mp4 not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "embryo_01.mp4").is_file():
            return cand
    raise FileNotFoundError("Could not locate embryo_01.mp4 in environment/assets or /workspace.")


def decode_mp4_zero_cv2(mp4_path: Path) -> np.ndarray:
    """Decode silent 51-frame 160x160 Z-stack video via ffmpeg rawvideo file (zero cv2)."""
    with tempfile.TemporaryDirectory() as td:
        raw_p = str(Path(td) / "vol.raw")
        cmd = shlex.join([
            "ffmpeg", "-nostdin", "-threads", "1", "-y", "-v", "error",
            "-i", str(mp4_path), "-f", "rawvideo", "-pix_fmt", "gray", raw_p,
        ])
        rc = os.system(cmd)
        if rc != 0:
            raise RuntimeError(f"ffmpeg decode failed with rc={rc} on {mp4_path}")
        arr = np.fromfile(raw_p, dtype=np.uint8)
    assert arr.size == 51 * 160 * 160, f"Unexpected decoded frame byte count {arr.size} on {mp4_path}"
    return arr.reshape((51, 160, 160))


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


def polyhedral_mesh_integrate(lbl: np.ndarray) -> tuple[list[float], list[np.ndarray]]:
    """Closed 3D triangular surface mesh + Taubin relaxation + Divergence-Theorem volume & centroid."""
    slices = ndimage.find_objects(lbl)
    vols_um3: list[float] = []
    cents_um: list[np.ndarray] = []
    face_table = (
        ((0, 0, -1), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        ((0, 0, 1), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        ((-1, 0, 0), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
        ((1, 0, 0), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    )
    for lid, sl in enumerate(slices, 1):
        if sl is None:
            continue
        sz, sy, sx = sl
        sub_raw = lbl[sz, sy, sx] == lid
        if int(sub_raw.sum()) < 80:
            continue
        sub = np.pad(sub_raw, 1, mode="constant", constant_values=False)
        core = sub[1:-1, 1:-1, 1:-1]
        z0, y0, x0 = sz.start, sy.start, sx.start
        quads: list[np.ndarray] = []
        for (dz, dy, dx), corners in face_table:
            nb = sub[1 + dz : sub.shape[0] - 1 + dz, 1 + dy : sub.shape[1] - 1 + dy, 1 + dx : sub.shape[2] - 1 + dx]
            fz, fy, fx = np.nonzero(core & (~nb))
            if len(fx):
                gx, gy, gz = fx + x0, fy + y0, fz + z0
                quads.append(np.stack([np.stack([gx + cx, gy + cy, gz + cz], axis=1) for cx, cy, cz in corners], axis=1))
        all_q = np.concatenate(quads, axis=0)
        rv = all_q.reshape((-1, 3)).astype(np.int64)
        vkeys = (rv[:, 0] << 20) | (rv[:, 1] << 10) | rv[:, 2]
        _, fi, inv = np.unique(vkeys, return_index=True, return_inverse=True)
        v = rv[fi].astype(np.float64)
        qi = inv.reshape((-1, 4))
        tris = np.concatenate([qi[:, [0, 1, 2]], qi[:, [0, 2, 3]]], axis=0)
        er = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]], tris[:, [1, 0]], tris[:, [2, 1]], tris[:, [0, 2]]], axis=0).astype(np.int64)
        ek = np.unique((er[:, 0] << 20) | er[:, 1])
        eu, ew = (ek >> 20).astype(np.int32), (ek & 0xFFFFF).astype(np.int32)
        deg = np.maximum(np.bincount(eu, minlength=len(v)).astype(np.float64), 1.0)
        for sw in (0.18, -0.1935):
            nb_s = np.column_stack([np.bincount(eu, weights=v[ew, d], minlength=len(v)) for d in range(3)])
            v = v + sw * (nb_s / deg[:, None] - v)
        org = v.mean(axis=0)
        a, b, c = v[tris[:, 0]] - org, v[tris[:, 1]] - org, v[tris[:, 2]] - org
        tv6 = np.sum(a * np.cross(b, c), axis=1)
        vvox = float(np.sum(tv6)) / 6.0
        v_um3 = vvox * VOX_UM3
        if v_um3 < MIN_VOL_UM3:
            continue
        cvox = org + np.sum(tv6[:, None] * (a + b + c), axis=0) / max(24.0 * vvox, 1e-9)
        vols_um3.append(v_um3)
        cents_um.append(np.asarray([cvox[0] * DX_UM, cvox[1] * DY_UM, cvox[2] * DZ_UM], dtype=np.float64))
    return vols_um3, cents_um


def run_wiener_polyhedral_estimator(decoded_vols: dict[str, np.ndarray], scale: float = 1.0) -> tuple[dict[str, Any], list[np.ndarray], dict[str, float]]:
    zp, h_n, w_n = 80, 160, 160
    kz = sfft.fftfreq(zp)[:, None, None] * (2.0 * math.pi)
    ky = sfft.fftfreq(h_n)[None, :, None] * (2.0 * math.pi)
    kx = sfft.rfftfreq(w_n)[None, None, :] * (2.0 * math.pi)
    psf = (2.1 * scale, 0.95 * scale, 0.95 * scale)
    otf = np.exp(-0.5 * ((kz * psf[0]) ** 2 + (ky * psf[1]) ** 2 + (kx * psf[2]) ** 2)).astype(np.float32)
    apod = np.exp(-0.5 * ((kz * 0.75) ** 2 + (ky * 0.85) ** 2 + (kx * 0.85) ** 2)).astype(np.float32)
    wiener_filt = otf * apod / (otf * otf + 0.045 * scale)

    embryos_out: dict[str, dict[str, Any]] = {}
    all_cents: list[np.ndarray] = []
    nuc_pix_all: list[np.ndarray] = []
    bg_pix_all: list[np.ndarray] = []

    for eid in EXPECTED_EMBRYOS:
        vol_u8 = decoded_vols[eid]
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

        pad = np.pad(v_top.astype(np.float32), ((14, 15), (0, 0), (0, 0)), mode="edge")
        dec_top = np.maximum(sfft.irfftn(sfft.rfftn(pad) * wiener_filt, s=(zp, h_n, w_n))[14:65], 0.0)
        pi, po = float(np.percentile(v_top, 99.5)), float(np.percentile(dec_top, 99.5))
        if po > 1e-3:
            dec_top *= pi / po
        dec_top = dec_top.astype(np.float32)

        closed = ndimage.grey_closing(dec_top, size=(1, 3, 3))
        core = ndimage.gaussian_filter(closed, sigma=(1.80, 2.35, 2.35), mode="nearest")
        sm_top = ndimage.gaussian_filter(v_top, sigma=(0.65, 1.15, 1.15), mode="nearest")
        sm_sol = ndimage.gaussian_filter(v_solid_net, sigma=(0.80, 1.40, 1.40), mode="nearest")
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

        z_n = sm_vol.shape[0]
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

        if scale == 1.0:
            fg_u = lbl > 0
            nuc_pix_all.append(vol_u8[fg_u].astype(np.float64))
            roi = np.zeros_like(fg_u)
            roi[:, 20:140, 20:140] = True
            bg_pix_all.append(vol_u8[roi & (~fg_u)].astype(np.float64))

        vols_um3, cents_um = polyhedral_mesh_integrate(lbl)
        n_nuc = len(vols_um3)
        c_arr = np.vstack(cents_um)
        all_cents.append(c_arr)
        c_env = 0.5 * (np.min(c_arr, axis=0) + np.max(c_arr, axis=0))
        c_cm = np.mean(c_arr, axis=0)
        dip = float(np.linalg.norm(c_cm - c_env))
        rads = np.linalg.norm(c_arr - c_env[None, :], axis=1)
        rcv = float(np.std(rads, ddof=0) / np.mean(rads))

        z_occ = 0
        for i in range(n_nuc):
            for j in range(i + 1, n_nuc):
                if math.hypot(float(c_arr[i, 0] - c_arr[j, 0]), float(c_arr[i, 1] - c_arr[j, 1])) <= R_XY_MAX_UM and abs(float(c_arr[i, 2] - c_arr[j, 2])) >= DZ_MIN_UM:
                    z_occ += 1

        embryos_out[eid] = {
            "blastomere_3d_count": n_nuc,
            "z_stacked_occlusion_pair_count": z_occ,
            "median_nuclear_volume_um3": round(float(np.median(vols_um3)), 2),
            "blastocoel_cavity_dipole_um": round(dip, 4),
            "trophectoderm_shell_radial_cv": round(rcv, 4),
        }

    stats: dict[str, float] = {}
    if scale == 1.0:
        nc = np.concatenate(nuc_pix_all)
        bc = np.concatenate(bg_pix_all)
        m1, m2 = float(np.mean(nc)), float(np.mean(bc))
        v1, v2 = float(np.var(nc, ddof=1)), float(np.var(bc, ddof=1))
        t_w = (m1 - m2) / math.sqrt(v1 / len(nc) + v2 / len(bc))
        stats["welch_t_3d_nuc_vs_bg"] = round(t_w, 2)
        stats["mean_nuc_intensity_u8"] = round(m1, 2)
        stats["mean_bg_intensity_u8"] = round(m2, 2)
    return {"embryos": embryos_out}, all_cents, stats


def max_tol_ratio(pred: dict[str, Any], ref: dict[str, Any], tols: dict[str, Any]) -> float:
    max_r = 0.0
    for eid in EXPECTED_EMBRYOS:
        pe, re = pred["embryos"][eid], ref["embryos"][eid]
        for k in ("blastomere_3d_count", "z_stacked_occlusion_pair_count", "median_nuclear_volume_um3", "blastocoel_cavity_dipole_um", "trophectoderm_shell_radial_cv"):
            r = abs(float(pe[k]) - float(re[k])) / float(tols[k])
            if r > max_r:
                max_r = r
    return max_r


def check_reward(gt: dict[str, Any], pred: dict[str, Any]) -> int:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(pred, tf)
        p = Path(tf.name)
    try:
        rew, _ = evaluate.evaluate_prediction(gt, p)
        return rew
    finally:
        p.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    args = ap.parse_args()

    assets_dir = resolve_assets_dir(args.assets_dir or args.workspace)
    assert "cv2" not in sys.modules, "cv2 must never be imported!"
    assert "_bbbc050_human_3d_masks" not in sys.modules, "human masks must never be imported!"

    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    tols = gt["tolerances"]
    decoded_vols = {eid: decode_mp4_zero_cv2(assets_dir / f"{eid}.mp4") for eid in EXPECTED_EMBRYOS}

    pred_100, _, stats_100 = run_wiener_polyhedral_estimator(decoded_vols, scale=1.00)
    pred_090, _, _ = run_wiener_polyhedral_estimator(decoded_vols, scale=0.90)
    pred_110, _, _ = run_wiener_polyhedral_estimator(decoded_vols, scale=1.10)

    rew_100 = check_reward(gt, pred_100)
    rew_090 = check_reward(gt, pred_090)
    rew_110 = check_reward(gt, pred_110)

    m2_vs_gt = max_tol_ratio(pred_100, gt, tols)
    sh_090 = max_tol_ratio(pred_090, pred_100, tols)
    sh_110 = max_tol_ratio(pred_110, pred_100, tols)

    # Also cross-check against pure-video solution/solve.sh output
    with tempfile.TemporaryDirectory() as ws_tmp:
        ws_p = Path(ws_tmp)
        for eid in EXPECTED_EMBRYOS:
            os.symlink(assets_dir / f"{eid}.mp4", ws_p / f"{eid}.mp4")
        env = dict(os.environ)
        env["VLE_WORKSPACE_DIR"] = str(ws_p)
        env["VLE_PYTHON"] = sys.executable
        subprocess.run(["bash", str(TASK_DIR / "solution" / "solve.sh")], env=env, check=True)
        solve_pred = json.loads((ws_p / "answer.json").read_text(encoding="utf-8"))
    rew_solve = check_reward(gt, solve_pred)
    m2_vs_solve = max_tol_ratio(pred_100, solve_pred, tols)

    assert "cv2" not in sys.modules
    assert "_bbbc050_human_3d_masks" not in sys.modules
    assert rew_100 == 1 and rew_090 == 1 and rew_110 == 1, f"M2 rewards {[rew_090, rew_100, rew_110]}"
    assert rew_solve == 1, "solve.sh did not score reward=1"

    print(json.dumps({
        "assets_dir": str(assets_dir),
        "zero_cv2_verified": ("cv2" not in sys.modules),
        "zero_human_masks_verified": ("_bbbc050_human_3d_masks" not in sys.modules),
        "rewards_scale_090_100_110": [rew_090, rew_100, rew_110],
        "solve_sh_reward": rew_solve,
        "max_M2_vs_BBBC050_GT_tol": round(m2_vs_gt, 4),
        "max_M2_vs_solve_sh_tol": round(m2_vs_solve, 4),
        "max_pm10pct_shift_tol": round(max(sh_090, sh_110), 4),
        **stats_100,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
