#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
from __future__ import annotations
import json
import math
from pathlib import Path
import cv2
import numpy as np

WORKSPACE = Path("/workspace")
STATE_PATH = WORKSPACE / "match_state.json"
OUT_PATH = WORKSPACE / "answer.json"

SECTORS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
DIGIT_WEIGHT = np.array([2 if s >= 10 else 1 for s in SECTORS], dtype=np.float64)
DIGIT_WEIGHT -= DIGIT_WEIGHT.mean()

SZ = 600
C = 300.0
R_PX = 240.0

yy_c, xx_c = np.mgrid[0:SZ, 0:SZ]
xn_c = (xx_c - C) / R_PX
yn_c = (C - yy_c) / R_PX
r_mm_c = np.hypot(xn_c, yn_c) * 170.0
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


def rectify_camera_up_to_mod36(im: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, g, r = im[:, :, 0].astype(np.float32), im[:, :, 1].astype(np.float32), im[:, :, 2].astype(np.float32)
    redness = r - np.maximum(g, b)
    greenness = g - 0.55 * r - 0.45 * b
    whiteness = np.minimum(np.minimum(r, g), b) - 0.35 * np.abs(r - b)

    # 1. Sub-pixel projective bullseye localization via red-inner-bull enclosed in green-outer-bull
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

    # 2. Radial chromatic ray-casting for DoubleOuter conic Q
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
    Q = ellipse_to_conic(ell)

    # 3. Projective pole-polar rectification (line at infinity l_inf = Q @ p_bull)
    p_bull = np.array([bx, by, 1.0], dtype=np.float64)
    l_inf = Q @ p_bull
    l_inf = l_inf / l_inf[2]
    H_p = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [l_inf[0], l_inf[1], 1.0]], dtype=np.float64)
    Hp_inv = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-l_inf[0], -l_inf[1], 1.0]], dtype=np.float64)
    Q_a = Hp_inv.T @ Q @ Hp_inv
    pb_a = H_p @ p_bull
    ub, vb = pb_a[0] / pb_a[2], pb_a[1] / pb_a[2]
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

    obs_r = np.clip((redness - 15.0) / 50.0, 0.0, 1.0)
    obs_g = np.clip((greenness - 10.0) / 40.0, 0.0, 1.0)
    obs_w = np.clip((whiteness - 115.0) / 70.0, 0.0, 1.0)
    obs_3 = np.stack([obs_r, obs_g, obs_w], axis=2).astype(np.float32)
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
    H_mod36 = np.vstack([M_rot0, [0.0, 0.0, 1.0]]) @ H0
    obs_gray = cv2.GaussianBlur((0.50 * obs_w + 0.25 * obs_r + 0.25 * obs_g).astype(np.float32), (5, 5), 1.0)
    return H_mod36, obs_gray


def calibrate_visit_3cam(ims: list[np.ndarray]) -> list[np.ndarray]:
    H_mods, obs_grays, logo_vecs, num_vecs, jac_weights = [], [], [], [], []
    k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    for im in ims:
        Hm, og = rectify_camera_up_to_mod36(im)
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

    # Cross-camera relative sector alignment + Jacobian-weighted 20-sector metal digit-width necklace decoding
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


def adjudicate_501(labels: list[str], points: list[int], start_rem: int) -> tuple[int, str, int]:
    total = int(sum(points))
    has_double = any(lbl == "DB" or lbl.startswith("D") for lbl in labels)
    rem = start_rem - total
    if rem == 0 and has_double:
        return total, "valid_checkout", 0
    if rem < 0 or rem == 1 or (rem == 0 and not has_double):
        return total, "bust", start_rem
    return total, "in_play", rem


def solve_visit(visit: dict, board: dict) -> dict:
    ims0, ims3 = [], []
    for cam in visit["cameras"]:
        im0 = cv2.imread(str(WORKSPACE / cam["empty_image"]), cv2.IMREAD_COLOR)
        im3 = cv2.imread(str(WORKSPACE / cam["visit_image"]), cv2.IMREAD_COLOR)
        if im0 is None or im3 is None:
            raise RuntimeError(f"Failed to read camera imagery for {visit['visit_id']}")
        ims0.append(im0)
        ims3.append(im3)

    Hs = calibrate_visit_3cam(ims0)

    warped_tip, warped_raw, warped_sharp = [], [], []
    for im0, im3, H in zip(ims0, ims3, Hs):
        raw_d = np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2)
        diff = cv2.GaussianBlur(raw_d, (5, 5), 1.0)
        above = cv2.boxFilter(diff, -1, (7, 25), anchor=(3, 24), borderType=cv2.BORDER_REPLICATE)
        below = cv2.boxFilter(diff, -1, (9, 15), anchor=(4, 0), borderType=cv2.BORDER_REPLICATE)
        tip = np.minimum(diff, above) * np.exp(-below / 35.0)
        warped_tip.append(cv2.warpPerspective(tip, H, (SZ, SZ)))
        warped_raw.append(cv2.warpPerspective(diff, H, (SZ, SZ)))
        warped_sharp.append(cv2.warpPerspective(cv2.GaussianBlur(raw_d, (3, 3), 0.7), H, (SZ, SZ)))

    med_tip = np.median(np.stack(warped_tip, axis=0), axis=0)
    min_raw = np.min(np.stack(warped_raw, axis=0), axis=0)
    sharp_s = np.stack(warped_sharp, axis=0)
    z0_int = np.cbrt(np.maximum(sharp_s[0], 0.0) * np.maximum(sharp_s[1], 0.0) * np.maximum(sharp_s[2], 0.0)) * np.min(sharp_s, axis=0)
    score_map = cv2.GaussianBlur(med_tip * np.sqrt(np.maximum(min_raw, 0.0)), (9, 9), 2.0)

    valid_mask = (np.hypot(xx_c - C, yy_c - C) <= 1.25 * R_PX).astype(np.float32)
    work = score_map * valid_mask

    r_do = float(board["double_outer_diameter"]) / 2.0
    decoded = []
    tips_mm = []
    for _ in range(3):
        idx = int(np.argmax(work))
        py, px = divmod(idx, SZ)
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
            cx = 0.65 * cx1 + 0.35 * cx2
            cy = 0.65 * cy1 + 0.35 * cy2
        else:
            cx, cy = cx1, cy1

        xn = (cx - C) / R_PX
        yn = (C - cy) / R_PX
        tips_mm.append([round(xn * r_do, 2), round(yn * r_do, 2)])
        decoded.append(score_point(xn, yn, board))
        cv2.circle(work, (int(round(cx1)), int(round(cy1))), 16, 0.0, -1)

    tips_mm.sort(key=lambda p: (p[0], p[1]))
    labels = sorted(lbl for lbl, _ in decoded)
    pts = [p for _, p in decoded]
    total, outcome, end_rem = adjudicate_501(labels, pts, int(visit["starting_remaining"]))
    return {
        "tip_positions_mm": tips_mm,
        "dart_beds": labels,
        "visit_total": total,
        "checkout_outcome": outcome,
        "ending_remaining": end_rem,
    }


def main() -> None:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    board = state["board_geometry_mm"]
    out = {"visits": {}}
    for visit in state["visits"]:
        out["visits"][visit["visit_id"]] = solve_visit(visit, board)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PY
