#!/usr/bin/env python3
"""Reproducible visual, self-calibration, metric-tip & verifier ablation baselines for sport-dartboard-homography-checkout-001."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
EVAL_SCRIPT = TASK_DIR / "tests" / "evaluate.py"
GT_PATH = TASK_DIR / "tests" / "gt.json"
STATE_PATH = ASSETS_DIR / "match_state.json"
FRONTIER_EVAL_PATH = TASK_DIR / "authoring" / "frontier_self_eval.json"

SECTORS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
DIGIT_WEIGHT = np.array([2 if s >= 10 else 1 for s in SECTORS], dtype=np.float64)
DIGIT_WEIGHT -= DIGIT_WEIGHT.mean()

SZ = 600
C = 300.0
R_PX = 240.0
R_DO = 170.0

yy_c, xx_c = np.mgrid[0:SZ, 0:SZ]
xn_c = (xx_c - C) / R_PX
yn_c = (C - yy_c) / R_PX
r_mm_c = np.hypot(xn_c, yn_c) * R_DO
ang_c = (np.degrees(np.arctan2(xn_c, yn_c)) + 360.0) % 360.0
sec_idx_c = (((ang_c + 9.0) % 360.0) // 18.0).astype(int)
is_even = (sec_idx_c % 2 == 0)

in_db = r_mm_c <= 7.0
in_sb = (r_mm_c > 7.0) & (r_mm_c <= 17.0)
in_tr = (r_mm_c >= 97.0) & (r_mm_c <= 107.0)
in_db_ring = (r_mm_c >= 160.0) & (r_mm_c <= 170.0)
in_single = ((r_mm_c > 17.0) & (r_mm_c < 97.0)) | ((r_mm_c > 107.0) & (r_mm_c < 160.0))

tmpl_red = (in_db | ((in_tr | in_db_ring) & is_even)).astype(np.float32)
tmpl_grn = (in_sb | ((in_tr | in_db_ring) & (~is_even))).astype(np.float32)
tmpl_wht = (in_single & (~is_even)).astype(np.float32)
tmpl_gray = cv2.GaussianBlur(0.50 * tmpl_wht + 0.25 * tmpl_red + 0.25 * tmpl_grn, (5, 5), 1.0)
mask_ecc = ((r_mm_c >= 5.0) & (r_mm_c <= 169.0)).astype(np.uint8) * 255
valid_mask = (np.hypot(xx_c - C, yy_c - C) <= 1.25 * R_PX).astype(np.float32)


def run_eval(payload: str | None) -> tuple[int, dict]:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pred_path = tdp / "answer.json"
        log_dir = tdp / "logs"
        if payload is not None:
            pred_path.write_text(payload, encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "VLE_GT_PATH": str(GT_PATH),
            "VLE_PRED_PATH": str(pred_path),
            "VLE_LOG_DIR": str(log_dir),
        }
        res = subprocess.run([sys.executable, str(EVAL_SCRIPT)], env=env, capture_output=True, text=True)
        assert res.returncode == 0, f"Evaluator crashed: {res.stderr}"
        rew = int((log_dir / "reward.txt").read_text(encoding="utf-8").strip())
        assert not (log_dir / "reward.json").exists(), "Must not emit reward.json"
        rep = json.loads((log_dir / "report.json").read_text(encoding="utf-8"))
        return rew, rep


def ellipse_to_conic(ell) -> np.ndarray:
    (xc, yc), (w, h), deg = ell
    a, b = max(w * 0.5, 1.0), max(h * 0.5, 1.0)
    th = math.radians(deg)
    ct, st = math.cos(th), math.sin(th)
    A = (ct / a) ** 2 + (st / b) ** 2
    B = 2.0 * ct * st * (1.0 / (a * a) - 1.0 / (b * b))
    C_c = (st / a) ** 2 + (ct / b) ** 2
    D = -2.0 * A * xc - B * yc
    E = -B * xc - 2.0 * C_c * yc
    F = A * xc * xc + B * xc * yc + C_c * yc * yc - 1.0
    return np.array([[A, 0.5 * B, 0.5 * D], [0.5 * B, C_c, 0.5 * E], [0.5 * D, 0.5 * E, F]], dtype=np.float64)


def detect_bull_and_outer_ellipse(im: np.ndarray) -> tuple[float, float, tuple, np.ndarray, np.ndarray]:
    b, g, r = im[:, :, 0].astype(np.float32), im[:, :, 1].astype(np.float32), im[:, :, 2].astype(np.float32)
    redness = r - np.maximum(g, b)
    greenness = g - 0.55 * r - 0.45 * b
    whiteness = np.minimum(np.minimum(r, g), b) - 0.35 * np.abs(r - b)

    red_bin = (redness > 22).astype(np.uint8)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(red_bin)
    best_sc = -1.0
    bx, by = 640.0, 240.0
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = centroids[i]
        if not (15 <= area <= 900 and 200 <= cx <= 1080 and 80 <= cy <= 450):
            continue
        bw, bh = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        if not (0.25 <= bh / max(bw, 1) <= 1.5 and bw <= 45 and bh <= 35):
            continue
        x0, x1 = max(0, int(cx - bw * 1.4 - 6)), min(im.shape[1], int(cx + bw * 1.4 + 7))
        y0, y1 = max(0, int(cy - bh * 1.4 - 5)), min(im.shape[0], int(cy + bh * 1.4 + 6))
        cm = (labels[y0:y1, x0:x1] == i)
        rg = greenness[y0:y1, x0:x1][~cm]
        if len(rg) == 0:
            continue
        sc = float((rg > 12.0).mean()) * float(np.maximum(rg, 0).mean()) * float(redness[y0:y1, x0:x1][cm].mean())
        if sc > best_sc:
            best_sc = sc
            pr = np.maximum(redness[y0:y1, x0:x1] - 15.0, 0.0) * cm
            yy, xx = np.mgrid[y0:y1, x0:x1]
            bx = float((pr * xx).sum() / pr.sum())
            by = float((pr * yy).sum() / pr.sum())

    rg_score = np.maximum(redness - 20.0, 0.0) + np.maximum(greenness - 14.0, 0.0)
    H_im, W_im = im.shape[:2]
    outer_pts = []
    for k in range(360):
        a = math.radians(k)
        ca, sa = math.cos(a), math.sin(a)
        ts = np.arange(35.0, 460.0, 1.0, dtype=np.float32)
        xs = bx + ca * ts
        ys = by + sa * ts
        valid = (xs >= 2) & (xs < W_im - 2) & (ys >= 2) & (ys < H_im - 2)
        if valid.sum() < 40:
            continue
        ts, xs, ys = ts[valid], xs[valid], ys[valid]
        vals = rg_score[ys.astype(int), xs.astype(int)]
        idx_peaks = np.where(vals > 14.0)[0]
        if len(idx_peaks) == 0:
            continue
        splits = np.where(np.diff(idx_peaks) > 12)[0] + 1
        segs = [s for s in np.split(idx_peaks, splits) if len(s) >= 2]
        if len(segs) >= 2:
            t_tr = float(ts[segs[0]].mean())
            for s_cand in segs[1:]:
                t_db = float(ts[s_cand].mean())
                if 1.32 <= t_db / t_tr <= 2.10:
                    t_outer = float(ts[s_cand[-1]]) + 0.5
                    outer_pts.append([bx + ca * t_outer, by + sa * t_outer])
                    break

    ell = cv2.fitEllipseAMS(np.asarray(outer_pts, dtype=np.float32).reshape(-1, 1, 2))
    obs_r = np.clip((redness - 15.0) / 50.0, 0.0, 1.0)
    obs_g = np.clip((greenness - 10.0) / 40.0, 0.0, 1.0)
    obs_w = np.clip((whiteness - 115.0) / 70.0, 0.0, 1.0)
    obs_3 = np.stack([obs_r, obs_g, obs_w], axis=2).astype(np.float32)
    obs_gray = cv2.GaussianBlur((0.50 * obs_w + 0.25 * obs_r + 0.25 * obs_g).astype(np.float32), (5, 5), 1.0)
    return bx, by, ell, obs_3, obs_gray


def align_mod36(H0: np.ndarray, obs_3: np.ndarray) -> np.ndarray:
    w_3 = cv2.warpPerspective(obs_3, H0, (SZ, SZ))
    N_ANG = 720
    phis = np.linspace(0.0, 2.0 * np.pi, N_ANG, endpoint=False)
    prof_sector = np.zeros(N_ANG, dtype=np.float64)
    for rn in (0.42, 0.76):
        sx = np.clip((C + rn * R_PX * np.sin(phis)).astype(int), 0, SZ - 1)
        sy = np.clip((C - rn * R_PX * np.cos(phis)).astype(int), 0, SZ - 1)
        prof_sector += w_3[sy, sx, 2]
    for rn in (0.59, 0.97):
        sx = np.clip((C + rn * R_PX * np.sin(phis)).astype(int), 0, SZ - 1)
        sy = np.clip((C - rn * R_PX * np.cos(phis)).astype(int), 0, SZ - 1)
        prof_sector += (w_3[sy, sx, 1] - w_3[sy, sx, 0])
    c10 = np.sum(prof_sector * (-np.cos(10.0 * phis)))
    s10 = np.sum(prof_sector * (-np.sin(10.0 * phis)))
    phi_mod36 = (math.degrees(math.atan2(s10, c10)) / 10.0) % 36.0
    M_rot0 = cv2.getRotationMatrix2D((C, C), phi_mod36, 1.0)
    return np.vstack([M_rot0, [0.0, 0.0, 1.0]]) @ H0


def rectify_camera_up_to_mod36(im: np.ndarray, use_pole_polar: bool = True) -> tuple[np.ndarray, np.ndarray]:
    bx, by, ell, obs_3, obs_gray = detect_bull_and_outer_ellipse(im)
    Q = ellipse_to_conic(ell)
    if use_pole_polar:
        p_bull = np.array([bx, by, 1.0], dtype=np.float64)
        l_inf = Q @ p_bull
        l_inf = l_inf / l_inf[2]
        H_p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [l_inf[0], l_inf[1], 1.0]], dtype=np.float64)
        Hp_inv = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-l_inf[0], -l_inf[1], 1.0]], dtype=np.float64)
        Q_a = Hp_inv.T @ Q @ Hp_inv
        pb_a = H_p @ p_bull
        ub, vb = pb_a[0] / pb_a[2], pb_a[1] / pb_a[2]
    else:
        (ub, vb) = ell[0]
        H_p = np.eye(3, dtype=np.float64)
        Q_a = Q

    T_c = np.array([[1.0, 0.0, -ub], [0.0, 1.0, -vb], [0.0, 0.0, 1.0]], dtype=np.float64)
    Tc_inv = np.array([[1.0, 0.0, ub], [0.0, 1.0, vb], [0.0, 0.0, 1.0]], dtype=np.float64)
    Q_0 = Tc_inv.T @ Q_a @ Tc_inv
    M_mat = Q_0[:2, :2] / (-Q_0[2, 2])
    eigvals, eigvecs = np.linalg.eigh(M_mat)
    W_mat = np.diag(np.sqrt(np.maximum(eigvals, 1e-12))) @ eigvecs.T
    H_unit = np.eye(3, dtype=np.float64)
    H_unit[:2, :2] = W_mat
    H_base = H_unit @ T_c @ H_p
    J = H_base[:2, :2] - np.outer(H_base[:2, 2], H_base[2, :2]) / H_base[2, 2]
    if np.linalg.det(J) < 0:
        H_base = np.diag([-1.0, 1.0, 1.0]) @ H_base
    S_can = np.array([[R_PX, 0.0, C], [0.0, R_PX, C], [0.0, 0.0, 1.0]], dtype=np.float64)
    H0 = S_can @ H_base
    return align_mod36(H0, obs_3), obs_gray


def calibrate_visit_3cam(
    ims: list[np.ndarray],
    use_pole_polar: bool = True,
    use_logo_orientation_shortcut: bool = False,
) -> list[np.ndarray]:
    H_mods, obs_grays, logo_vecs, num_vecs, jac_weights = [], [], [], [], []
    k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    for im in ims:
        Hm, og = rectify_camera_up_to_mod36(im, use_pole_polar=use_pole_polar)
        H_mods.append(Hm)
        obs_grays.append(og)
        w_im = cv2.warpPerspective(im, Hm, (SZ, SZ))
        wb, wg, wr = w_im[:, :, 0].astype(np.float32), w_im[:, :, 1].astype(np.float32), w_im[:, :, 2].astype(np.float32)
        l_red = np.maximum(wr - np.maximum(wg, wb) - 25.0, 0.0)
        l_wht = np.maximum(np.minimum(np.minimum(wr, wg), wb) - 135.0, 0.0)
        w_gray = cv2.cvtColor(w_im, cv2.COLOR_BGR2GRAY).astype(np.float32)
        tophat = cv2.morphologyEx(w_gray, cv2.MORPH_TOPHAT, k_th)

        Hm_inv = np.linalg.inv(Hm)
        l_vec = np.zeros(40, dtype=np.float64)
        n_vec = np.zeros(20, dtype=np.float64)
        j_vec = np.zeros(20, dtype=np.float64)
        for s_i in range(20):
            ac = 18.0 * s_i
            xc_s = C + 1.18 * R_PX * math.sin(math.radians(ac))
            yc_s = C - 1.18 * R_PX * math.cos(math.radians(ac))
            p0 = Hm_inv @ np.array([xc_s, yc_s, 1.0]); p0 = p0[:2] / p0[2]
            px1 = Hm_inv @ np.array([xc_s + 1.0, yc_s, 1.0]); px1 = px1[:2] / px1[2] - p0
            py1 = Hm_inv @ np.array([xc_s, yc_s + 1.0, 1.0]); py1 = py1[:2] / py1[2] - p0
            j_vec[s_i] = abs(px1[0] * py1[1] - px1[1] * py1[0])

            angs_l = np.radians(np.linspace(ac - 8.5, ac + 8.5, 25))
            rs_l = np.linspace(1.03, 1.125, 10)
            aa_l, rr_l = np.meshgrid(angs_l, rs_l)
            px_l = np.clip(np.round(C + rr_l * R_PX * np.sin(aa_l)).astype(int), 0, SZ - 1)
            py_l = np.clip(np.round(C - rr_l * R_PX * np.cos(aa_l)).astype(int), 0, SZ - 1)
            l_vec[2 * s_i] = 3.5 * float(l_red[py_l, px_l].mean())
            l_vec[2 * s_i + 1] = float(l_wht[py_l, px_l].mean())

            angs_n = np.radians(np.linspace(ac - 5.8, ac + 5.8, 25))
            rs_n = np.linspace(1.135, 1.24, 12)
            aa_n, rr_n = np.meshgrid(angs_n, rs_n)
            px_n = np.clip(np.round(C + rr_n * R_PX * np.sin(aa_n)).astype(int), 0, SZ - 1)
            py_n = np.clip(np.round(C - rr_n * R_PX * np.cos(aa_n)).astype(int), 0, SZ - 1)
            n_vec[s_i] = float((tophat[py_n, px_n] > 22.0).mean())
        logo_vecs.append(l_vec)
        num_vecs.append(n_vec)
        jac_weights.append(j_vec)

    rel_shifts = [0]
    for c_idx in (1, 2):
        best_sh, best_dot = 0, -1e18
        v0 = logo_vecs[0] - logo_vecs[0].mean()
        for sh in range(10):
            vc = np.roll(logo_vecs[c_idx], -4 * sh)
            vc = vc - vc.mean()
            dot = float(np.dot(v0, vc))
            if dot > best_dot:
                best_dot = dot
                best_sh = sh
        rel_shifts.append(best_sh)

    if use_logo_orientation_shortcut:
        fused_red = np.zeros(10, dtype=np.float64)
        for c_idx in range(3):
            sh = rel_shifts[c_idx]
            red20 = logo_vecs[c_idx][0::2]
            red_even = np.roll(red20, -2 * sh)[0::2]
            fused_red += red_even
        best_m0 = int(np.argmax(fused_red))
    else:
        fused_num = np.zeros(20, dtype=np.float64)
        w_sum = np.zeros(20, dtype=np.float64)
        for c_idx in range(3):
            sh = rel_shifts[c_idx]
            nv = np.roll(num_vecs[c_idx], -2 * sh)
            jw = np.roll(jac_weights[c_idx], -2 * sh) ** 1.5
            mu = np.average(nv, weights=jw)
            sd = math.sqrt(np.average((nv - mu) ** 2, weights=jw)) + 1e-6
            fused_num += jw * ((nv - mu) / sd)
            w_sum += jw
        fused_num /= np.maximum(w_sum, 1e-9)
        best_m0, best_c = 0, -1e18
        for m0 in range(10):
            cand = np.roll(fused_num, -2 * m0)
            sc = float(np.dot(cand - cand.mean(), DIGIT_WEIGHT))
            if sc > best_c:
                best_c = sc
                best_m0 = m0

    H_finals = []
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-6)
    for c_idx in range(3):
        total_m = (rel_shifts[c_idx] + best_m0) % 10
        phi_deg = 36.0 * total_m
        M_r = cv2.getRotationMatrix2D((C, C), phi_deg, 1.0)
        H_init = (np.vstack([M_r, [0.0, 0.0, 1.0]]) @ H_mods[c_idx]).astype(np.float64)
        if not use_pole_polar:
            H_finals.append(H_init)
            continue
        W_ecc = np.linalg.inv(H_init).astype(np.float32)
        W_ecc /= W_ecc[2, 2]
        try:
            _, W_ecc = cv2.findTransformECC(tmpl_gray, obs_grays[c_idx], W_ecc, cv2.MOTION_HOMOGRAPHY, criteria, mask_ecc, 5)
            H_ref = np.linalg.inv(W_ecc.astype(np.float64))
            H_ref /= H_ref[2, 2]
            chk = H_ref @ np.linalg.inv(H_init) @ np.array([C, C - R_PX, 1.0])
            if math.hypot(chk[0] / chk[2] - C, chk[1] / chk[2] - (C - R_PX)) < 12.0:
                H_finals.append(H_ref)
            else:
                H_finals.append(H_init)
        except (cv2.error, np.linalg.LinAlgError):
            H_finals.append(H_init)
    return H_finals


def score_point(xn: float, yn: float, board: dict) -> tuple[str, int]:
    r_do = float(board["double_outer_diameter"]) / 2.0
    r_mm = math.hypot(xn, yn) * r_do
    if r_mm <= float(board["bull_inner_diameter"]) / 2.0:
        return "DB", 50
    if r_mm <= float(board["bull_outer_diameter"]) / 2.0:
        return "SB", 25
    if r_mm > r_do:
        return "M", 0
    ang = (math.degrees(math.atan2(xn, yn)) + 360.0) % 360.0
    sec_idx = int(((ang + 9.0) % 360.0) // 18.0)
    sec = SECTORS[sec_idx]
    if r_mm >= r_do - float(board["double_bed_size"]):
        return f"D{sec}", 2 * sec
    r_to = float(board["treble_outer_diameter"]) / 2.0
    if r_to - float(board["treble_bed_size"]) <= r_mm <= r_to:
        return f"T{sec}", 3 * sec
    return f"S{sec}", sec


def adjudicate_order_independent_501(labels: list[str], points: list[int], start_rem: int) -> tuple[int, str, int]:
    total = int(sum(points))
    has_double = any(lbl == "DB" or lbl.startswith("D") for lbl in labels)
    rem = start_rem - total
    if rem == 0 and has_double:
        return total, "valid_checkout", 0
    if rem < 0 or rem == 1 or (rem == 0 and not has_double):
        return total, "bust", start_rem
    return total, "in_play", rem


def pack_visit_prediction(
    tips_mm: list[list[float]],
    decoded: list[tuple[str, int]],
    start_rem: int,
) -> dict:
    while len(decoded) < 3:
        decoded.append(("M", 0))
        tips_mm.append([200.0, 200.0])
    decoded = decoded[:3]
    tips_sorted = sorted([[round(float(p[0]), 2), round(float(p[1]), 2)] for p in tips_mm[:3]], key=lambda p: (p[0], p[1]))
    labels = sorted(lbl for lbl, _ in decoded)
    pts = [p for _, p in decoded]
    total, outcome, end_rem = adjudicate_order_independent_501(labels, pts, start_rem)
    return {
        "tip_positions_mm": tips_sorted,
        "dart_beds": labels,
        "visit_total": total,
        "checkout_outcome": outcome,
        "ending_remaining": end_rem,
    }


def precompute_homographies(
    state: dict,
    use_pole_polar: bool = True,
    use_logo_orientation_shortcut: bool = False,
) -> dict[str, list[np.ndarray]]:
    out = {}
    for visit in state["visits"]:
        ims0 = [cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR) for cam in visit["cameras"]]
        out[visit["visit_id"]] = calibrate_visit_3cam(
            ims0,
            use_pole_polar=use_pole_polar,
            use_logo_orientation_shortcut=use_logo_orientation_shortcut,
        )
    return out


def predict_single_camera_cc_centroid(state: dict, homos: dict[str, list[np.ndarray]], cam_idx: int) -> dict:
    board = state["board_geometry_mm"]
    visits_out = {}
    for visit in state["visits"]:
        cam = visit["cameras"][cam_idx]
        im0 = cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR)
        im3 = cv2.imread(str(ASSETS_DIR / cam["visit_image"]), cv2.IMREAD_COLOR)
        diff = cv2.GaussianBlur(np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2), (7, 7), 1.5)
        mask = (diff > 28.0).astype(np.uint8)
        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        comps = [
            (int(stats[i, cv2.CC_STAT_AREA]), float(centroids[i][0]), float(centroids[i][1]))
            for i in range(1, num)
            if int(stats[i, cv2.CC_STAT_AREA]) >= 25
        ]
        comps.sort(reverse=True)
        H = homos[visit["visit_id"]][cam_idx]
        decoded, tips = [], []
        for _, ux, uy in comps[:3]:
            pt = cv2.perspectiveTransform(np.array([[[ux, uy]]], dtype=np.float32), H)[0, 0]
            xn, yn = (float(pt[0]) - C) / R_PX, (C - float(pt[1])) / R_PX
            tips.append([xn * R_DO, yn * R_DO])
            decoded.append(score_point(xn, yn, board))
        visits_out[visit["visit_id"]] = pack_visit_prediction(tips, decoded, int(visit["starting_remaining"]))
    return {"visits": visits_out}


def predict_single_camera_warped_centroid(state: dict, homos: dict[str, list[np.ndarray]], cam_idx: int) -> dict:
    board = state["board_geometry_mm"]
    visits_out = {}
    for visit in state["visits"]:
        cam = visit["cameras"][cam_idx]
        im0 = cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR)
        im3 = cv2.imread(str(ASSETS_DIR / cam["visit_image"]), cv2.IMREAD_COLOR)
        diff = np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2)
        H = homos[visit["visit_id"]][cam_idx]
        work = cv2.GaussianBlur(cv2.warpPerspective(diff, H, (SZ, SZ)), (31, 31), 8.0) * valid_mask
        decoded, tips = [], []
        for _ in range(3):
            py, px = divmod(int(np.argmax(work)), SZ)
            xn, yn = (px - C) / R_PX, (C - py) / R_PX
            tips.append([xn * R_DO, yn * R_DO])
            decoded.append(score_point(xn, yn, board))
            cv2.circle(work, (px, py), 45, 0.0, -1)
        visits_out[visit["visit_id"]] = pack_visit_prediction(tips, decoded, int(visit["starting_remaining"]))
    return {"visits": visits_out}


def predict_single_camera_with_tip_filter(state: dict, homos: dict[str, list[np.ndarray]], cam_idx: int) -> dict:
    board = state["board_geometry_mm"]
    visits_out = {}
    for visit in state["visits"]:
        cam = visit["cameras"][cam_idx]
        im0 = cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR)
        im3 = cv2.imread(str(ASSETS_DIR / cam["visit_image"]), cv2.IMREAD_COLOR)
        diff = cv2.GaussianBlur(np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2), (5, 5), 1.0)
        above = cv2.boxFilter(diff, -1, (7, 25), anchor=(3, 24), borderType=cv2.BORDER_REPLICATE)
        below = cv2.boxFilter(diff, -1, (9, 15), anchor=(4, 0), borderType=cv2.BORDER_REPLICATE)
        tip = np.minimum(diff, above) * np.exp(-below / 35.0)
        H = homos[visit["visit_id"]][cam_idx]
        work = cv2.GaussianBlur(cv2.warpPerspective(tip, H, (SZ, SZ)), (9, 9), 2.0) * valid_mask
        decoded, tips = [], []
        for _ in range(3):
            py, px = divmod(int(np.argmax(work)), SZ)
            xn, yn = (px - C) / R_PX, (C - py) / R_PX
            tips.append([xn * R_DO, yn * R_DO])
            decoded.append(score_point(xn, yn, board))
            cv2.circle(work, (px, py), 16, 0.0, -1)
        visits_out[visit["visit_id"]] = pack_visit_prediction(tips, decoded, int(visit["starting_remaining"]))
    return {"visits": visits_out}


def predict_three_camera_consensus(state: dict, homos: dict[str, list[np.ndarray]], use_tip_filter: bool = True) -> dict:
    board = state["board_geometry_mm"]
    visits_out = {}
    for visit in state["visits"]:
        warped_tip, warped_raw, warped_sharp = [], [], []
        Hs = homos[visit["visit_id"]]
        for cam, H in zip(visit["cameras"], Hs):
            im0 = cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR)
            im3 = cv2.imread(str(ASSETS_DIR / cam["visit_image"]), cv2.IMREAD_COLOR)
            raw_d = np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2)
            diff = cv2.GaussianBlur(raw_d, (5, 5), 1.0)
            warped_raw.append(cv2.warpPerspective(diff, H, (SZ, SZ)))
            warped_sharp.append(cv2.warpPerspective(cv2.GaussianBlur(raw_d, (3, 3), 0.7), H, (SZ, SZ)))
            if use_tip_filter:
                above = cv2.boxFilter(diff, -1, (7, 25), anchor=(3, 24), borderType=cv2.BORDER_REPLICATE)
                below = cv2.boxFilter(diff, -1, (9, 15), anchor=(4, 0), borderType=cv2.BORDER_REPLICATE)
                tip = np.minimum(diff, above) * np.exp(-below / 35.0)
                warped_tip.append(cv2.warpPerspective(tip, H, (SZ, SZ)))

        min_raw = np.min(np.stack(warped_raw, axis=0), axis=0)
        sharp_s = np.stack(warped_sharp, axis=0)
        z0_int = np.cbrt(np.maximum(sharp_s[0], 0.0) * np.maximum(sharp_s[1], 0.0) * np.maximum(sharp_s[2], 0.0)) * np.min(sharp_s, axis=0)
        if use_tip_filter:
            med_tip = np.median(np.stack(warped_tip, axis=0), axis=0)
            score_map = cv2.GaussianBlur(med_tip * np.sqrt(np.maximum(min_raw, 0.0)), (9, 9), 2.0)
            supp_r = 16
        else:
            score_map = cv2.GaussianBlur(min_raw, (15, 15), 3.0)
            supp_r = 24

        work = score_map * valid_mask
        decoded, tips = [], []
        for _ in range(3):
            py, px = divmod(int(np.argmax(work)), SZ)
            if use_tip_filter:
                y0, y1 = max(0, py - 3), min(SZ, py + 4)
                x0, x1 = max(0, px - 3), min(SZ, px + 4)
                patch = work[y0:y1, x0:x1]
                wsum = float(patch.sum())
                if wsum > 0.0:
                    gy, gx = np.mgrid[y0:y1, x0:x1]
                    cx1 = float((patch * gx).sum() / wsum)
                    cy1 = float((patch * gy).sum() / wsum)
                else:
                    cx1, cy1 = float(px), float(py)
                if math.hypot(cx1 - C, cy1 - C) <= 1.02 * R_PX:
                    ys0, ys1 = max(0, py - 6), min(SZ, py + 7)
                    xs0, xs1 = max(0, px - 6), min(SZ, px + 7)
                    sub_z = cv2.GaussianBlur(z0_int[ys0:ys1, xs0:xs1], (5, 5), 1.0)
                    ry, rx = divmod(int(np.argmax(sub_z)), xs1 - xs0)
                    cx2, cy2 = float(xs0 + rx), float(ys0 + ry)
                    cx, cy = 0.65 * cx1 + 0.35 * cx2, 0.65 * cy1 + 0.35 * cy2
                else:
                    cx, cy = cx1, cy1
                supp_cx, supp_cy = cx1, cy1
            else:
                cx, cy = float(px), float(py)
                supp_cx, supp_cy = cx, cy
            xn, yn = (cx - C) / R_PX, (C - cy) / R_PX
            tips.append([xn * R_DO, yn * R_DO])
            decoded.append(score_point(xn, yn, board))
            cv2.circle(work, (int(round(supp_cx)), int(round(supp_cy))), supp_r, 0.0, -1)
        visits_out[visit["visit_id"]] = pack_visit_prediction(tips, decoded, int(visit["starting_remaining"]))
    return {"visits": visits_out}


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    assert "cardinal_wire_angles_deg_cw_from_12oclock" not in state, "Uncalibrated match_state must not leak wire angles"
    for v in state["visits"]:
        for c in v["cameras"]:
            assert "calibration_pixels" not in c, "Uncalibrated match_state must not leak calibration_pixels"

    gt_clean = {
        vid: {
            "tip_positions_mm": sorted([[gx * R_DO, gy * R_DO] for gx, gy in g["gt_board_positions_norm"]], key=lambda p: (p[0], p[1])),
            "dart_beds": g["dart_beds"],
            "visit_total": g["visit_total"],
            "checkout_outcome": g["checkout_outcome"],
            "ending_remaining": g["ending_remaining"],
        }
        for vid, g in gt["visits"].items()
    }

    # --- Group A: Verifier schema, exact Decimal boundary & huge-int edge-case checks ---
    assert run_eval(None)[0] == 0, "Missing file must fail"
    assert run_eval("{broken json")[0] == 0, "Malformed JSON must fail"

    dup_json = '{"visits": ' + json.dumps(gt_clean) + ', "visits": ' + json.dumps(gt_clean) + "}"
    assert run_eval(dup_json)[0] == 0, "Duplicate key must fail"

    ws_entries = [f'"{vid}": {json.dumps(val)}' for vid, val in gt_clean.items()]
    ws_entries.append(f'" visit_01 ": {json.dumps(gt_clean["visit_01"])}')
    ws_dup_json = '{"visits": {' + ", ".join(ws_entries) + "}}"
    assert run_eval(ws_dup_json)[0] == 0, "Whitespace-colliding JSON key must fail"

    bool_fake = json.loads(json.dumps({"visits": gt_clean}))
    bool_fake["visits"]["visit_02"]["ending_remaining"] = False
    assert run_eval(json.dumps(bool_fake))[0] == 0, "Boolean masquerading as int must fail"

    huge_int = json.loads(json.dumps({"visits": gt_clean}))
    huge_int["visits"]["visit_01"]["tip_positions_mm"][0][0] = 10**351
    assert run_eval(json.dumps(huge_int))[0] == 0, "351-digit int must exit 0 with reward=0"

    unsorted_tips = json.loads(json.dumps({"visits": gt_clean}))
    unsorted_tips["visits"]["visit_01"]["tip_positions_mm"] = list(reversed(unsorted_tips["visits"]["visit_01"]["tip_positions_mm"]))
    assert run_eval(json.dumps(unsorted_tips))[0] == 0, "Unsorted tip_positions_mm must fail"

    # Exact inclusive 4.2 mm Decimal boundary regression check (+4.2 mm passes, +4.2001 mm fails)
    exact_bnd = json.loads(json.dumps({"visits": gt_clean}))
    exact_bnd["visits"]["visit_01"]["tip_positions_mm"][2][1] = round(exact_bnd["visits"]["visit_01"]["tip_positions_mm"][2][1] + 4.2, 6)
    assert run_eval(json.dumps(exact_bnd))[0] == 1, "Exact +4.2 mm inclusive boundary must pass"

    over_bnd = json.loads(json.dumps({"visits": gt_clean}))
    over_bnd["visits"]["visit_01"]["tip_positions_mm"][2][1] = round(over_bnd["visits"]["visit_01"]["tip_positions_mm"][2][1] + 4.2001, 6)
    assert run_eval(json.dumps(over_bnd))[0] == 0, "+4.2001 mm outside boundary must fail"

    # --- Group B: Non-visual & bed-center eyeball baselines ---
    # Eyeball bed-center baseline: even if someone knew ALL 24 exact bed labels and placed tips at the geometric center of each bed!
    bed_center_pred = {"visits": {}}
    for v in state["visits"]:
        vid = v["visit_id"]
        g = gt["visits"][vid]
        tips_bc = []
        for lbl in g["dart_beds"]:
            if lbl == "DB":
                tips_bc.append([0.0, 0.0])
            elif lbl == "SB":
                tips_bc.append([0.0, 12.0])
            elif lbl == "M":
                tips_bc.append([-150.0, -100.0])
            else:
                ring, sec = lbl[0], int(lbl[1:])
                r_mid = {"D": 165.0, "T": 102.0, "S": 60.0}[ring]
                th = math.radians(SECTORS.index(sec) * 18.0)
                tips_bc.append([r_mid * math.sin(th), r_mid * math.cos(th)])
        tips_bc.sort(key=lambda p: (p[0], p[1]))
        bed_center_pred["visits"][vid] = {
            "tip_positions_mm": tips_bc,
            "dart_beds": g["dart_beds"],
            "visit_total": g["visit_total"],
            "checkout_outcome": g["checkout_outcome"],
            "ending_remaining": g["ending_remaining"],
        }
    rew_bc, rep_bc = run_eval(json.dumps(bed_center_pred))
    assert rew_bc == 0, "Oracle-bed-label geometric-center eyeball shortcut must score 0"
    print(
        f"[Anti-Eyeball Ablation] Known-bed geometric-center guess: "
        f"{rep_bc['tips_within_4p2mm']}/24 tips <=4.2mm, {rep_bc['exact_darts']}/24 beds, reward={rew_bc}"
    )

    # --- Group C: Self-calibration anti-shortcut ablations ---
    homos_affine = precompute_homographies(state, use_pole_polar=False, use_logo_orientation_shortcut=False)
    pred_affine = predict_three_camera_consensus(state, homos_affine, use_tip_filter=True)
    rew, rep = run_eval(json.dumps(pred_affine))
    assert rew == 0
    print(
        f"[Calibration Ablation] Naive 2D ellipse-center affine warp (no pole-polar l_inf): "
        f"{rep['tips_within_4p2mm']}/24 tips <=4.2mm, {rep['exact_darts']}/24 beds, reward={rew}"
    )

    homos_logo = precompute_homographies(state, use_pole_polar=True, use_logo_orientation_shortcut=True)
    pred_logo = predict_three_camera_consensus(state, homos_logo, use_tip_filter=True)
    rew, rep = run_eval(json.dumps(pred_logo))
    assert rew == 0
    print(
        f"[Calibration Ablation] Brand-logo fixed-orientation shortcut (no wire-number decoding): "
        f"{rep['tips_within_4p2mm']}/24 tips <=4.2mm, {rep['exact_darts']}/24 beds, reward={rew}"
    )

    # --- Group D: Parallax & multi-view visual ablations ---
    homos_full = precompute_homographies(state, use_pole_polar=True, use_logo_orientation_shortcut=False)

    for cam_idx in range(3):
        pred_cc = predict_single_camera_cc_centroid(state, homos_full, cam_idx)
        rew, rep = run_eval(json.dumps(pred_cc))
        assert rew == 0
        print(
            f"[Visual Ablation] Single-cam foreground CC centroid + self-cal H (cam{cam_idx}): "
            f"{rep['tips_within_4p2mm']}/24 tips <=4.2mm, {rep['exact_darts']}/24 beds, reward={rew}"
        )

    for cam_idx in range(3):
        pred_tip1 = predict_single_camera_with_tip_filter(state, homos_full, cam_idx)
        rew, rep = run_eval(json.dumps(pred_tip1))
        assert rew == 0
        print(
            f"[Visual Ablation] Single-cam WITH tip filter, no multi-view (cam{cam_idx}): "
            f"{rep['tips_within_4p2mm']}/24 tips <=4.2mm, {rep['exact_darts']}/24 beds, reward={rew}"
        )

    pred_3cam_notip = predict_three_camera_consensus(state, homos_full, use_tip_filter=False)
    rew, rep = run_eval(json.dumps(pred_3cam_notip))
    assert rew == 0
    print(
        f"[Visual Ablation] 3-cam z=0 min-consensus WITHOUT tip filter: "
        f"{rep['tips_within_4p2mm']}/24 tips <=4.2mm, {rep['exact_darts']}/24 beds, reward={rew}"
    )

    if FRONTIER_EVAL_PATH.is_file():
        fe = json.loads(FRONTIER_EVAL_PATH.read_text(encoding="utf-8"))
        rew_fe, rep_fe = run_eval(json.dumps(fe["prediction"]))
        assert rew_fe == 0, "Frontier self-evaluation log must reproduce reward=0"
        print(
            f"[Frontier Eval Replay] {fe['model']}: "
            f"{rep_fe['tips_within_4p2mm']}/24 tips <=4.2mm, {rep_fe['exact_darts']}/24 beds, reward={rew_fe}"
        )

    # --- Group E: Full 3-camera uncalibrated reference solver + exact GT sanity checks ---
    pred_oracle = predict_three_camera_consensus(state, homos_full, use_tip_filter=True)
    rew_oracle, rep_oracle = run_eval(json.dumps(pred_oracle))
    assert rew_oracle == 1 and rep_oracle["tips_within_4p2mm"] == 24 and rep_oracle["exact_darts"] == 24, (
        f"3-cam uncalibrated oracle must achieve 24/24 tips & beds: {rep_oracle}"
    )
    print(
        f"[Oracle Sanity] Full 3-cam uncalibrated projective pole-polar + wire-ring + z=0 tip localization: "
        f"{rep_oracle['tips_within_4p2mm']}/24 tips <=4.2mm, {rep_oracle['exact_darts']}/24 beds, reward={rew_oracle}"
    )

    assert run_eval(json.dumps({"visits": gt_clean}))[0] == 1, "Exact GT must pass"
    print("All negative/eyeball/calibration/parallax ablations scored 0, and both 3-cam oracle & exact GT scored 1.")


if __name__ == "__main__":
    main()
