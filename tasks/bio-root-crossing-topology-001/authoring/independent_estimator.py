#!/usr/bin/env python3
"""Independent 2nd CV estimator: Steger (1998) subpixel Taylor zero-crossing + Savitzky-Golay spline.

Verifies:
- Zero imports from solution/solve_topology.py or tests/gt.json during inference.
- Distinct centerline detector and curve-length functional from solve_topology.py:
  1. Analytical 1D separable Gaussian 2nd-derivative neuriteness + Steger (1998) subpixel
     2nd-order Taylor zero-crossing (x + t*nx, y + t*ny) vs. discrete 3x3 cv2.Sobel box NMS
     at integer pixels in solve_topology.py.
  2. Local quadratic Savitzky-Golay curve integration (window_length=17, polyorder=2)
     vs. Gaussian kernel polyline convolution (sigma=1.85) in solve_topology.py.
- Matches 100% of query discrete lineages, satisfies max |estimator_2 - gt| <= 0.45 * tolerance,
  and remains 100% invariant under +1 px image shift perturbation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter


def remove_bright_grid_lines(gray: np.ndarray) -> np.ndarray:
    f = gray.astype(np.float32)
    h_open = cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((1, 11), dtype=np.uint8))
    v_bright = gaussian_filter(np.clip(f - h_open, 0.0, None), sigma=(35.0, 0.8))
    v_open = cv2.morphologyEx(f, cv2.MORPH_OPEN, np.ones((11, 1), dtype=np.uint8))
    h_bright = gaussian_filter(np.clip(f - v_open, 0.0, None), sigma=(0.8, 35.0))
    return (
        f
        - np.where(v_bright > 2.5, 0.9 * np.clip(f - h_open, 0.0, 28.0), 0.0)
        - np.where(h_bright > 2.5, 0.9 * np.clip(f - v_open, 0.0, 28.0), 0.0)
    )


def zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    img = (binary > 0).astype(np.uint8)
    while True:
        changed = False
        for step in (0, 1):
            p2, p3, p4, p5 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:], img[2:, 2:]
            p6, p7, p8, p9 = img[2:, 1:-1], img[2:, :-2], img[1:-1, :-2], img[:-2, :-2]
            b_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a_tr = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            m1 = p2 * p4 * p6 if step == 0 else p2 * p4 * p8
            m2 = p4 * p6 * p8 if step == 0 else p2 * p6 * p8
            cond = (img[1:-1, 1:-1] == 1) & (b_sum >= 2) & (b_sum <= 6) & (a_tr == 1) & (m1 == 0) & (m2 == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img


def savgol_polyline(pts: np.ndarray) -> np.ndarray:
    if len(pts) <= 3:
        return pts.astype(np.float64)
    dense = [pts[0].astype(np.float64)]
    for i in range(len(pts) - 1):
        p0, p1 = pts[i].astype(np.float64), pts[i + 1].astype(np.float64)
        n_seg = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / 1.25)))
        for k in range(1, n_seg + 1):
            dense.append(p0 + (k / n_seg) * (p1 - p0))
    arr = np.array(dense, dtype=np.float64)
    if len(arr) < 17:
        return arr
    out = arr.copy()
    out[:, 0] = savgol_filter(arr[:, 0], window_length=17, polyorder=2, mode="interp")
    out[:, 1] = savgol_filter(arr[:, 1], window_length=17, polyorder=2, mode="interp")
    pin = min(4, len(out) // 2)
    for i in range(pin):
        w = i / float(pin)
        out[i] = (1.0 - w) * arr[0] + w * out[i]
        out[-1 - i] = (1.0 - w) * arr[-1] + w * out[-1 - i]
    return out


def poly_arc(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    diffs = np.diff(pts, axis=0)
    return float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))


def estimate_plate_steger_savgol(
    gray: np.ndarray,
    collars: dict[str, list[float]],
    query_tips: dict[str, list[float]],
) -> dict[str, dict]:
    f = remove_bright_grid_lines(gray).astype(np.float64)
    bg = gaussian_filter(f, sigma=24.0)
    dark = np.clip(bg - f, 0.0, None)
    neur = np.zeros_like(dark)
    for sig in (1.1, 1.8, 2.7):
        hxx = gaussian_filter(f, sigma=sig, order=(0, 2)) * (sig ** 2)
        hyy = gaussian_filter(f, sigma=sig, order=(2, 0)) * (sig ** 2)
        hxy = gaussian_filter(f, sigma=sig, order=(1, 1)) * (sig ** 2)
        l1 = 0.5 * ((hxx + hyy) + np.sqrt(np.maximum(0.0, (hxx - hyy) ** 2 + 4.0 * hxy * hxy)))
        neur = np.maximum(neur, np.clip(l1, 0.0, None))
    ridge = np.clip(
        0.55 * (dark / (np.percentile(dark, 99.5) + 1e-6))
        + 0.45 * (neur / (np.percentile(neur, 99.5) + 1e-6)),
        0.0,
        1.5,
    )
    h_im, w_im = ridge.shape

    fg_raw = cv2.morphologyEx((ridge > 0.14).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    num_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_raw, connectivity=8)
    fg = np.zeros_like(fg_raw)
    for lid in range(1, num_lbl):
        if stats[lid, cv2.CC_STAT_AREA] >= 35:
            fg[lbl == lid] = 1

    skel = zhang_suen_thinning(fg)
    k3 = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    nbr_cnt = cv2.filter2D(skel, cv2.CV_16U, k3)
    raw_ly, raw_lx = np.where((skel == 1) & (nbr_cnt == 1))
    true_leaves = []
    for lx, ly in zip(raw_lx, raw_ly):
        cx, cy = int(lx), int(ly)
        px_prev, py_prev = -1, -1
        is_spur = False
        for step_idx in range(9):
            if step_idx > 0 and nbr_cnt[cy, cx] >= 3:
                is_spur = True
                break
            nxt = None
            for dy_s in (-1, 0, 1):
                for dx_s in (-1, 0, 1):
                    if dx_s == 0 and dy_s == 0:
                        continue
                    nx_s, ny_s = cx + dx_s, cy + dy_s
                    if (nx_s, ny_s) == (px_prev, py_prev):
                        continue
                    if 0 <= nx_s < w_im and 0 <= ny_s < h_im and skel[ny_s, nx_s] == 1:
                        nxt = (nx_s, ny_s)
                        break
                if nxt is not None:
                    break
            if nxt is None:
                break
            px_prev, py_prev = cx, cy
            cx, cy = nxt
        if not is_spur:
            true_leaves.append([float(lx), float(ly)])
    leaf_pts = np.array(true_leaves, dtype=np.float64) if true_leaves else np.zeros((0, 2), dtype=np.float64)

    ry, rx = np.gradient(gaussian_filter(f, sigma=1.6))
    ryy, rxy = np.gradient(ry)
    _, rxx = np.gradient(rx)
    theta = 0.5 * np.arctan2(2.0 * rxy, rxx - ryy)
    nx, ny = np.cos(theta), np.sin(theta)
    r2n = rxx * nx * nx + 2.0 * rxy * nx * ny + ryy * ny * ny
    r1n = rx * nx + ry * ny
    t = np.where(r2n > 1e-5, -r1n / np.where(r2n > 1e-5, r2n, 1.0), 99.0)
    steger_mask = (fg > 0) & (ridge > 0.15) & (r2n > 0.05) & (np.abs(t * nx) <= 0.75) & (np.abs(t * ny) <= 0.75)
    ys, xs = np.where(steger_mask)
    order_idx = np.argsort(-ridge[ys, xs])
    xs, ys = xs[order_idx], ys[order_idx]
    tv = np.clip(t[ys, xs], -0.60, 0.60)
    pts = np.column_stack([xs + tv * nx[ys, xs], ys + tv * ny[ys, xs]]).astype(np.float64)

    taken = np.zeros((h_im, w_im), dtype=bool)
    for lx, ly in leaf_pts:
        ix, iy = int(lx), int(ly)
        taken[max(0, iy - 2) : iy + 3, max(0, ix - 2) : ix + 3] = True
    keep_idx = []
    for i, (x, y) in enumerate(pts):
        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < w_im and 0 <= iy < h_im and not taken[iy, ix]:
            keep_idx.append(i)
            taken[max(0, iy - 2) : iy + 3, max(0, ix - 2) : ix + 3] = True

    base_pts = np.vstack([leaf_pts, pts[keep_idx]]) if len(keep_idx) else leaf_pts.copy()
    num_leaves = len(leaf_pts)
    collar_keys = sorted(collars.keys(), key=lambda s: int(s[1:]))
    query_keys = list(query_tips.keys())
    extra_pts = [collars[k] for k in collar_keys] + [query_tips[qk] for qk in query_keys]
    base_m = len(base_pts)
    g_pts = np.vstack([base_pts, np.array(extra_pts, dtype=np.float64)])
    collar_idx = {k: base_m + idx for idx, k in enumerate(collar_keys)}
    query_idx = [base_m + len(collar_keys) + idx for idx in range(len(query_keys))]

    m = len(g_pts)
    cell_sz = 20
    gbuckets: dict[tuple[int, int], list[int]] = {}
    for i, (x, y) in enumerate(g_pts):
        gbuckets.setdefault((int(x) // cell_sz, int(y) // cell_sz), []).append(i)

    edges_out: list[list[tuple[int, float, float, float, float]]] = [[] for _ in range(m)]
    cu_l: list[int] = []
    cv_l: list[int] = []
    for u in range(m):
        ux, uy = g_pts[u]
        bx, by = int(ux) // cell_sz, int(uy) // cell_sz
        for dx_b in (-1, 0, 1):
            for dy_b in (-1, 0, 1):
                for v in gbuckets.get((bx + dx_b, by + dy_b), ()):
                    if v != u:
                        d2 = (g_pts[v, 0] - ux) ** 2 + (g_pts[v, 1] - uy) ** 2
                        if 2.25 <= d2 <= 361.0:
                            cu_l.append(u)
                            cv_l.append(v)

    if cu_l:
        cu = np.array(cu_l, dtype=np.int32)
        cv_a = np.array(cv_l, dtype=np.int32)
        ux_a, uy_a = g_pts[cu, 0], g_pts[cu, 1]
        ddx_a, ddy_a = g_pts[cv_a, 0] - ux_a, g_pts[cv_a, 1] - uy_a
        dist_a = np.hypot(ddx_a, ddy_a)
        ang_a = np.arctan2(ddy_a, ddx_a)
        ts = np.linspace(0.15, 0.85, 29)[None, :]
        sx = np.clip(np.round(ux_a[:, None] + ddx_a[:, None] * ts).astype(np.int32), 0, w_im - 1)
        sy = np.clip(np.round(uy_a[:, None] + ddy_a[:, None] * ts).astype(np.int32), 0, h_im - 1)
        r_mat = ridge[sy, sx]
        mean_r_a = np.mean(r_mat, axis=1)
        min_r_a = np.min(r_mat, axis=1)
        is_anc_a = (cu >= base_m) | (cv_a >= base_m)
        keep_e = (
            (is_anc_a & (dist_a <= 9.0))
            | (is_anc_a & (dist_a > 9.0) & (mean_r_a >= 0.11) & (min_r_a >= 0.03))
            | ((~is_anc_a) & (dist_a <= 9.5) & (mean_r_a >= 0.13))
            | ((~is_anc_a) & (dist_a > 9.5) & (mean_r_a >= 0.10) & (min_r_a >= 0.025))
        )
        for idx_e in np.where(keep_e)[0]:
            u_i, v_i = int(cu[idx_e]), int(cv_a[idx_e])
            d_f = float(dist_a[idx_e])
            mr_f = float(mean_r_a[idx_e])
            mn_f = float(min_r_a[idx_e])
            gap_p = d_f * max(0.0, 0.44 - mr_f) * 4.5 + max(0.0, d_f - 8.5) * 2.0
            if d_f <= 9.5 and mn_f < 0.12:
                gap_p += 10.0 * (0.12 - mn_f) * d_f
            elif d_f > 9.5 and mn_f < 0.09:
                gap_p += 8.0 * (0.09 - mn_f) * d_f
            edges_out[u_i].append((v_i, d_f, float(ang_a[idx_e]), gap_p, mn_f))

    primary_paths: dict[str, dict] = {}
    for cid in collar_keys:
        c_u = collar_idx[cid]
        best_e: dict[tuple[int, int], float] = {}
        par_e: dict[tuple[int, int], tuple[int, int] | None] = {}
        pq = []
        for v, dist, ang, gap_pen, _ in edges_out[c_u]:
            d_init = abs(math.atan2(math.sin(ang - math.pi / 2), math.cos(ang - math.pi / 2)))
            if d_init > math.radians(82):
                continue
            c0 = dist + gap_pen + 3.5 * (d_init ** 2)
            st = (c_u, v)
            best_e[st] = c0
            par_e[st] = None
            heapq.heappush(pq, (c0, dist, c_u, v, ang))

        node_best_cost = np.full(m, np.inf)
        node_best_arc = np.zeros(m)
        node_best_state: list[tuple[int, int] | None] = [None] * m
        while pq:
            cost, alen, u, v, ang_uv = heapq.heappop(pq)
            st = (u, v)
            if cost > best_e.get(st, np.inf):
                continue
            if cost < node_best_cost[v]:
                node_best_cost[v] = cost
                node_best_arc[v] = alen
                node_best_state[v] = st
            for w, dist_vw, ang_vw, gap_vw, _ in edges_out[v]:
                if w == u:
                    continue
                dth = abs(math.atan2(math.sin(ang_vw - ang_uv), math.cos(ang_vw - ang_uv)))
                max_a = math.radians(34) if dist_vw > 9.5 else math.radians(65)
                if dth > max_a:
                    continue
                nc = cost + dist_vw + gap_vw + 36.0 * (dth ** 2) + 14.0 * max(0.0, -math.sin(ang_vw)) * dist_vw
                nst = (v, w)
                if nc < best_e.get(nst, np.inf):
                    best_e[nst] = nc
                    par_e[nst] = st
                    heapq.heappush(pq, (nc, alen + dist_vw, v, w, ang_vw))
        primary_paths[cid] = {
            "node_cost": node_best_cost,
            "node_arc": node_best_arc,
            "node_state": node_best_state,
            "par_e": par_e,
        }

    def reconstruct_chain(par_e_map, end_st: tuple[int, int]) -> np.ndarray:
        chain = [end_st[1]]
        cur: tuple[int, int] | None = end_st
        while cur is not None:
            chain.append(cur[0])
            cur = par_e_map[cur]
        chain.reverse()
        return savgol_polyline(g_pts[chain])

    min_cy = min(c[1] for c in collars.values())
    downward_terminals = set(range(num_leaves))
    for u in range(base_m):
        if g_pts[u, 1] - min_cy < 240.0:
            continue
        has_lower = False
        for v, dist_uv, _, _, mn_r in edges_out[u]:
            if v < base_m and dist_uv <= 11.0 and g_pts[v, 1] - g_pts[u, 1] >= 2.5 and mn_r >= 0.08:
                has_lower = True
                break
        if not has_lower:
            downward_terminals.add(u)

    raw_tips = [i for i in downward_terminals if g_pts[i, 1] - min_cy >= 240.0]
    raw_tips.sort(key=lambda i: (-g_pts[i, 1], 0 if i < num_leaves else 1))
    distinct_tips: list[int] = []
    for i in raw_tips:
        if all(np.linalg.norm(g_pts[i] - g_pts[j]) >= 14.0 for j in distinct_tips):
            distinct_tips.append(i)

    k_cnt, t_cnt = len(collar_keys), len(distinct_tips)
    trunk_poly: dict[str, np.ndarray] = {}
    trunk_cum_arc: dict[str, np.ndarray] = {}
    if t_cnt >= k_cnt:
        cost_mat = np.full((k_cnt, t_cnt), 1e6, dtype=np.float64)
        for ci, cid in enumerate(collar_keys):
            c_xy = collars[cid]
            nc = primary_paths[cid]["node_cost"]
            na = primary_paths[cid]["node_arc"]
            for ti, v in enumerate(distinct_tips):
                if not np.isfinite(nc[v]):
                    continue
                dy = g_pts[v, 1] - c_xy[1]
                if dy < 220.0:
                    continue
                cost_mat[ci, ti] = 2.5 * (nc[v] - na[v]) - 1.15 * dy
        row_ind, col_ind = linear_sum_assignment(cost_mat)
        for ci, ti in zip(row_ind, col_ind):
            cid = collar_keys[ci]
            v = distinct_tips[ti]
            st = primary_paths[cid]["node_state"][v]
            if st is not None:
                sm_p = reconstruct_chain(primary_paths[cid]["par_e"], st)
                trunk_poly[cid] = sm_p
                d = np.diff(sm_p, axis=0)
                trunk_cum_arc[cid] = np.concatenate([[0.0], np.cumsum(np.hypot(d[:, 0], d[:, 1]))])

    trunk_proximity: dict[int, list[tuple[str, float, float, float]]] = {}
    for cid, sm_p in trunk_poly.items():
        cum = trunk_cum_arc[cid]
        tot_c = float(cum[-1])
        for u in range(m):
            ux, uy = g_pts[u]
            d2 = (sm_p[:, 0] - ux) ** 2 + (sm_p[:, 1] - uy) ** 2
            k = int(np.argmin(d2))
            dist = math.sqrt(float(d2[k]))
            if dist <= 3.2 and (tot_c - float(cum[k])) >= 18.0:
                k0, k1 = max(0, k - 3), min(len(sm_p) - 1, k + 3)
                tang = math.atan2(sm_p[k1, 1] - sm_p[k0, 1], sm_p[k1, 0] - sm_p[k0, 0])
                trunk_proximity.setdefault(u, []).append((cid, float(cum[k]), tang, dist))

    out: dict[str, dict] = {}
    for qk, q_u in zip(query_keys, query_idx):
        q_xy = g_pts[q_u]
        prim_match = next((cid for cid, sm_p in trunk_poly.items() if np.linalg.norm(sm_p[-1] - q_xy) <= 13.0), None)
        if prim_match is not None:
            st = primary_paths[prim_match]["node_state"][q_u]
            alen = poly_arc(reconstruct_chain(primary_paths[prim_match]["par_e"], st)) if st is not None else float(trunk_cum_arc[prim_match][-1])
            out[qk] = {
                "collar_id": prim_match,
                "branching_order": 0,
                "insertion_depth_px": 0.0,
                "collar_to_tip_px": round(alen, 2),
            }
            continue

        best_e2: dict[tuple[int, int], float] = {}
        par_e2: dict[tuple[int, int], tuple[int, int] | None] = {}
        pq2 = []
        for v, dist, ang, gap_pen, _ in edges_out[q_u]:
            st = (q_u, v)
            best_e2[st] = dist + gap_pen
            par_e2[st] = None
            heapq.heappush(pq2, (dist + gap_pen, dist, q_u, v, ang, ang))

        docks = []
        best_cost_so_far = np.inf
        while pq2:
            cost, lat_traveled, u, v, ang_uv, macro_ang = heapq.heappop(pq2)
            if cost > best_cost_so_far + 145.0:
                break
            if cost > best_e2.get((u, v), np.inf):
                continue
            if v in trunk_proximity and lat_traveled >= 10.0:
                vx, vy = g_pts[v]
                for cid, ins_arc, trunk_tang, pdist in trunk_proximity[v]:
                    tp = trunk_poly[cid]
                    ux_d, uy_d = math.cos(macro_ang), math.sin(macro_ang)
                    opp_hits = 0
                    for dp in (6.5, 9.5, 12.5):
                        px_p, py_p = vx + dp * ux_d, vy + dp * uy_d
                        ix_p, iy_p = int(round(px_p)), int(round(py_p))
                        if 0 <= ix_p < w_im and 0 <= iy_p < h_im and ridge[iy_p, ix_p] >= 0.15:
                            if math.sqrt(float(np.min((tp[:, 0] - px_p) ** 2 + (tp[:, 1] - py_p) ** 2))) >= 3.4:
                                opp_hits += 1
                    cross_angle = abs(math.sin(macro_ang - trunk_tang))
                    dock_pen = 22.0 if cross_angle < 0.15 else (105.0 if opp_hits >= 2 else 0.0)
                    excess = cost - lat_traveled
                    tot_dock = excess + 0.36 * lat_traveled + pdist * 1.5 + dock_pen + max(0.0, g_pts[v, 1] - q_xy[1] - 4.0) * 1.6
                    docks.append((tot_dock, cid, ins_arc, (u, v)))
                    if tot_dock < best_cost_so_far:
                        best_cost_so_far = tot_dock

            on_any_trunk = any(td < 2.6 for _, _, _, td in trunk_proximity.get(v, ()))
            for w, dist_vw, ang_vw, gap_vw, _ in edges_out[v]:
                if w == u:
                    continue
                if on_any_trunk:
                    cids_v = {c for c, _, _, td in trunk_proximity.get(v, ()) if td < 2.6}
                    cids_w = {c for c, _, _, td in trunk_proximity.get(w, ()) if td < 2.6}
                    if cids_v & cids_w:
                        continue
                dth = abs(math.atan2(math.sin(ang_vw - ang_uv), math.cos(ang_vw - ang_uv)))
                if dist_vw > 9.5 and dth > math.radians(30):
                    continue
                if dth > (math.radians(30) if on_any_trunk else math.radians(60)):
                    continue
                nc = cost + dist_vw + gap_vw + 27.0 * (dth ** 2)
                nst = (v, w)
                if nc < best_e2.get(nst, np.inf):
                    best_e2[nst] = nc
                    par_e2[nst] = (u, v)
                    alpha = min(0.85, dist_vw / 12.0)
                    mx = (1.0 - alpha) * math.cos(macro_ang) + alpha * math.cos(ang_vw)
                    my = (1.0 - alpha) * math.sin(macro_ang) + alpha * math.sin(ang_vw)
                    heapq.heappush(pq2, (nc, lat_traveled + dist_vw, v, w, ang_vw, math.atan2(my, mx)))

        if not docks:
            d_best, c_best, k_best = 1e18, collar_keys[0], 0
            for cid, tp in trunk_poly.items():
                d2 = (tp[:, 0] - q_xy[0]) ** 2 + (tp[:, 1] - q_xy[1]) ** 2
                k = int(np.argmin(d2))
                if d2[k] < d_best:
                    d_best, c_best, k_best = float(d2[k]), cid, k
            ins_exact = float(trunk_cum_arc[c_best][k_best])
            out[qk] = {
                "collar_id": c_best,
                "branching_order": 1,
                "insertion_depth_px": round(ins_exact, 2),
                "collar_to_tip_px": round(ins_exact + math.sqrt(d_best), 2),
            }
            continue

        docks.sort(key=lambda x: x[0])
        _, cid, _, end_st = docks[0]
        sm_lat = reconstruct_chain(par_e2, end_st)
        tp = trunk_poly[cid]
        d2 = (tp[:, 0] - sm_lat[-1, 0]) ** 2 + (tp[:, 1] - sm_lat[-1, 1]) ** 2
        k_proj = int(np.argmin(d2))
        ins_exact = float(trunk_cum_arc[cid][k_proj])
        lat_len = poly_arc(sm_lat) + math.sqrt(float(d2[k_proj]))
        out[qk] = {
            "collar_id": cid,
            "branching_order": 1,
            "insertion_depth_px": round(ins_exact, 2),
            "collar_to_tip_px": round(ins_exact + lat_len, 2),
        }
    return out


def _est_worker(item: tuple[str, Path, dict]) -> tuple[str, dict[str, dict], dict[str, dict]]:
    pid, img_p, pspec = item
    gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
    est = estimate_plate_steger_savgol(gray, pspec["collars"], pspec["query_tips"])
    shifted = np.roll(gray, shift=1, axis=1)
    shifted[:, 0] = shifted[:, 1]
    sh_c = {cid: [xy[0] + 1.0, xy[1]] for cid, xy in pspec["collars"].items()}
    sh_q = {qid: [xy[0] + 1.0, xy[1]] for qid, xy in pspec["query_tips"].items()}
    est_shift = estimate_plate_steger_savgol(shifted, sh_c, sh_q)
    return pid, est, est_shift


def main() -> int:
    task_dir = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", "--assets-dir", dest="assets", type=Path, default=None)
    ap.add_argument("--gt", type=Path, default=task_dir / "tests" / "gt.json")
    args = ap.parse_args()

    assets_dir = args.assets
    if assets_dir is None:
        for cand in (task_dir / "environment" / "assets", Path("/workspace/assets"), Path("/workspace")):
            if (cand / "queries.json").is_file():
                assets_dir = cand
                break
        if assets_dir is None:
            assets_dir = task_dir / "environment" / "assets"

    q_data = json.loads((assets_dir / "queries.json").read_text(encoding="utf-8"))
    gt_data = json.loads(args.gt.read_text(encoding="utf-8"))
    tol = float(gt_data["tolerance_px"])

    jobs = [(pid, assets_dir / f"{pid}.png", pspec) for pid, pspec in q_data["plates"].items()]
    max_delta = 0.0
    max_shift_delta = 0.0
    discrete_mismatches = 0
    shift_mismatches = 0
    total = 0

    with ProcessPoolExecutor(max_workers=min(8, max(1, len(jobs)))) as ex:
        for pid, est, est_shift in ex.map(_est_worker, jobs):
            for qid, g in gt_data["plates"][pid].items():
                e = est[qid]
                es = est_shift[qid]
                total += 1
                if e["collar_id"] != g["collar_id"] or e["branching_order"] != g["branching_order"]:
                    discrete_mismatches += 1
                if es["collar_id"] != g["collar_id"] or es["branching_order"] != g["branching_order"]:
                    shift_mismatches += 1
                max_delta = max(
                    max_delta,
                    abs(e["insertion_depth_px"] - g["insertion_depth_px"]),
                    abs(e["collar_to_tip_px"] - g["collar_to_tip_px"]),
                )
                max_shift_delta = max(
                    max_shift_delta,
                    abs(es["insertion_depth_px"] - g["insertion_depth_px"]),
                    abs(es["collar_to_tip_px"] - g["collar_to_tip_px"]),
                )

    ratio = max_delta / tol
    print(f"Independent 2nd Estimator (Steger Subpixel Taylor + Savitzky-Golay) across {total} queries:")
    print(f"  discrete_mismatches = {discrete_mismatches}")
    print(f"  max_abs_delta_px    = {max_delta:.2f} px (tolerance = {tol:.1f} px, ratio = {ratio:.4f} <= 0.45)")
    print(f"  +1px_shift_check    = {shift_mismatches} discrete mismatches, max_abs_delta = {max_shift_delta:.2f} px <= {tol:.1f} px")
    assert discrete_mismatches == 0, f"Unexpected discrete mismatches: {discrete_mismatches}"
    assert ratio <= 0.45, f"Independent estimator exceeded 0.45 * tolerance: {ratio:.4f}"
    assert shift_mismatches == 0 and max_shift_delta <= tol, "Failed +1 px perturbation stability check"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
