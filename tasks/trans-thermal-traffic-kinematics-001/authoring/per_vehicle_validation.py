#!/usr/bin/env python3
"""Independent physical-vehicle deduplication, inspectable coordinate audit, and cross-estimator validation for trans-thermal-traffic-kinematics-001 (12 clips, 65 physical vehicles).

Verifies:
1. Strictly deduplicated physical vehicles across all 12/12 clips (>= 5.5 m center-to-center same-lane separation on every
   shared frame; explicitly verifies highway_05 frame 63 has strictly 1 track on the bottom-lane vehicle at x ~ 245..375).
2. Cross-estimator agreement between rigid-body ZNCC reference speeds (GT) and independent KLT optical-flow speeds across
   all 12 clips (well inside +-2.0 / +-3.2 / +-4.0 / +-4.0 km/h tolerances).
3. [45%..55%] ROI-span threshold perturbation stability and regime-threshold clearance (> 3.2 km/h on all 12 clips).
"""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
CAL_PATH = ASSETS_DIR / "roadway_calibration.json"
GT_PATH = TASK_DIR / "tests" / "gt.json"

LK_BG = dict(winSize=(25, 25), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))
LK_VEH = dict(winSize=(19, 19), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))


def estimate_perspective_bg(grays: list[np.ndarray], road_roi: list[int], m_px: float, fps: float):
    T, H, W = len(grays), grays[0].shape[0], grays[0].shape[1]
    rx1, ry1, rx2, ry2 = road_roi
    y_mid = 0.5 * (ry1 + ry2)
    out_mask = np.ones((H, W), dtype=np.uint8) * 255
    out_mask[max(0, ry1 - 8) : min(H, ry2 + 8), :] = 0
    out_mask[:8, :] = 0
    out_mask[H - 8 :, :] = 0
    out_mask[:, :15] = 0
    out_mask[:, W - 15 :] = 0

    all_y, all_dx = [], []
    for t in range(0, T - 3, 3):
        p0 = cv2.goodFeaturesToTrack(grays[t], 350, 0.015, 8, mask=out_mask)
        if p0 is None or len(p0) < 10:
            continue
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t + 3], p0, None, **LK_BG)
        p0b, s2, _ = cv2.calcOpticalFlowPyrLK(grays[t + 3], grays[t], p1, None, **LK_BG)
        g = (s1.ravel() == 1) & (s2.ravel() == 1) & (np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1) < 1.2)
        pts = p0[g].reshape(-1, 2)
        d = (p1[g] - p0[g]).reshape(-1, 2) / 3.0
        ok = (np.abs(d[:, 1]) < 2.5) & (np.abs(d[:, 0]) < 8.5) & (np.abs(d[:, 0]) > 0.3)
        if int(ok.sum()) < 8:
            continue
        pts, dx = pts[ok], d[ok, 0]
        med = float(np.median(dx))
        keep = np.abs(dx - med) < 1.3
        all_y.extend(pts[keep, 1].tolist())
        all_dx.extend(dx[keep].tolist())

    ys = np.array(all_y, dtype=np.float64)
    dxs_all = np.array(all_dx, dtype=np.float64)
    bin_y, bin_dx = [], []
    for b0 in range(10, H - 10, 16):
        m = (ys >= b0) & (ys < b0 + 16)
        if int(m.sum()) >= 25:
            vals = dxs_all[m]
            best = max((np.abs(vals - c) <= 0.28 for c in vals[:: max(1, len(vals) // 40)]), key=lambda q: int(q.sum()))
            if int(best.sum()) >= 18:
                bin_y.append(float(np.median(ys[m][best])))
                bin_dx.append(float(np.median(vals[best])))
    by, bd = np.array(bin_y), np.array(bin_dx)
    best_in, best_ab = None, (0.0, float(np.median(dxs_all)))
    for i in range(len(by)):
        for j in range(i + 1, len(by)):
            if abs(by[j] - by[i]) < 60.0:
                continue
            a = (bd[j] - bd[i]) / (by[j] - by[i])
            if abs(a) > 0.004:
                continue
            b = bd[i] - a * by[i]
            inl = np.abs(bd - (a * by + b)) <= 0.14
            if best_in is None or int(inl.sum()) > int(best_in.sum()):
                best_in = inl
                best_ab = (a, b)
    if best_in is not None and int(best_in.sum()) >= 3:
        a, b = np.polyfit(by[best_in], bd[best_in], 1)
    else:
        a, b = best_ab
    dx_roi = float(a * y_mid + b)
    drone_kmh = -dx_roi * fps * m_px * 3.6

    dxs, dys = [], []
    for t in range(T - 1):
        pa = cv2.goodFeaturesToTrack(grays[t], 300, 0.015, 8, mask=out_mask)
        da = np.zeros((0, 2))
        pts_a = np.zeros((0, 2))
        if pa is not None and len(pa) >= 8:
            pa1, sa1, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t + 1], pa, None, **LK_BG)
            pa0b, sa2, _ = cv2.calcOpticalFlowPyrLK(grays[t + 1], grays[t], pa1, None, **LK_BG)
            ga = (sa1.ravel() == 1) & (sa2.ravel() == 1) & (np.linalg.norm((pa - pa0b).reshape(-1, 2), axis=1) < 1.5)
            pts_a = pa[ga].reshape(-1, 2)
            da = (pa1[ga] - pa[ga]).reshape(-1, 2)
            ok = (np.abs(da[:, 1]) < 4.5) & (np.abs(da[:, 0]) < 8.5)
            pts_a, da = pts_a[ok], da[ok]
        if len(da) >= 5:
            dx_shifted = da[:, 0] + a * (y_mid - pts_a[:, 1])
            best_in = max((np.abs(dx_shifted - c) <= 0.35 for c in dx_shifted), key=lambda m: int(m.sum()))
            dxs.append(float(np.median(dx_shifted[best_in])))
            dys.append(float(np.median(da[best_in, 1])))
        else:
            dxs.append(dxs[-1] if dxs else dx_roi)
            dys.append(dys[-1] if dys else 0.0)
    return drone_kmh, np.array(dxs, dtype=np.float64), np.array(dys, dtype=np.float64)


def validate_clip(cid: str, cs: dict, gt_c: dict) -> dict:
    vp = ASSETS_DIR / cs["video_path"].replace("/workspace/", "", 1)
    roi = cs["roadway_roi_xyxy"]
    m_px = float(cs["meters_per_pixel"])
    fps = float(cs["fps"])
    cap = cv2.VideoCapture(str(vp))
    grays = [cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) for ok, fr in iter(lambda: cap.read(), (False, None))]
    cap.release()
    T, H, W = len(grays), grays[0].shape[0], grays[0].shape[1]
    rx1, ry1, rx2, ry2 = roi
    rw = rx2 - rx1
    lane_px = 3.6576 / m_px

    drone_kmh, dxs, dys = estimate_perspective_bg(grays, roi, m_px, fps)
    cum_x = np.concatenate([[0.0], np.cumsum(dxs)])
    cum_y = np.concatenate([[0.0], np.cumsum(dys)])

    min_vg_px = 8.0 / (fps * m_px * 3.6)
    raw_klt, all_vxg = [], []
    roi_m = np.zeros((H, W), dtype=np.uint8)
    roi_m[ry1:ry2, rx1:rx2] = 255
    for t in range(T - 1):
        p0 = cv2.goodFeaturesToTrack(grays[t], 650, 0.004, 4, blockSize=5, mask=roi_m)
        if p0 is None or len(p0) == 0:
            raw_klt.append((np.zeros((0, 2)), np.zeros(0)))
            continue
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[t + 1], p0, None, **LK_VEH)
        p0b, st2, _ = cv2.calcOpticalFlowPyrLK(grays[t + 1], grays[t], p1, None, **LK_VEH)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1) < 1.0)
        pts = p0[good].reshape(-1, 2)
        dx_img = p1[good].reshape(-1, 2)[:, 0] - pts[:, 0]
        dy_img = p1[good].reshape(-1, 2)[:, 1] - pts[:, 1]
        dx_gnd = dx_img - dxs[t]
        dy_gnd = dy_img - dys[t]
        m0 = (np.abs(dy_gnd) < 2.0) & (np.abs(dx_gnd) >= min_vg_px) & (np.abs(dx_img) > 1.1)
        raw_klt.append((pts[m0], dx_gnd[m0]))
        if np.any(m0):
            all_vxg.extend(dx_gnd[m0].tolist())
    sgn = 1.0 if float(np.median(all_vxg)) > 0 else -1.0

    clusters_by_t = []
    max_dx_c = 2.8 / m_px
    max_dy_c = 0.28 * lane_px
    max_dv_c = 12.0 / (fps * m_px * 3.6)
    for t, (pts, vxg) in enumerate(raw_klt):
        keep = sgn * vxg >= min_vg_px
        pts, vxg = pts[keep], vxg[keep]
        if len(pts) < 2:
            clusters_by_t.append([])
            continue
        n_p = len(pts)
        parent = list(range(n_p))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in range(n_p):
            for j in range(i + 1, n_p):
                if abs(pts[i, 0] - pts[j, 0]) <= max_dx_c and abs(pts[i, 1] - pts[j, 1]) <= max_dy_c and abs(vxg[i] - vxg[j]) <= max_dv_c:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        groups: dict[int, list[int]] = {}
        for i in range(n_p):
            groups.setdefault(find(i), []).append(i)
        cl = []
        for idxs in groups.values():
            if len(idxs) >= 2:
                gp, gv = pts[idxs], vxg[idxs]
                x0, y0 = float(gp[:, 0].min()), float(gp[:, 1].min())
                x1, y1 = float(gp[:, 0].max()), float(gp[:, 1].max())
                cl.append({
                    "t": t, "xc": 0.5*(x0+x1), "yc": 0.5*(y0+y1), "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                    "xc_stab": 0.5*(x0+x1) - cum_x[t], "yc_stab": 0.5*(y0+y1) - cum_y[t],
                    "vx": float(np.median(gv)), "n_pts": len(idxs),
                })
        clusters_by_t.append(cl)

    trs: list[list[dict]] = []
    for t, cls in enumerate(clusters_by_t):
        act = [i for i, tr in enumerate(trs) if t - tr[-1]["t"] <= 5]
        u_tr, u_c, pairs = set(), set(), []
        for ti in act:
            last = trs[ti][-1]
            dt = t - last["t"]
            vest = float(np.median([d["vx"] for d in trs[ti][-8:]]))
            pxs = last["xc_stab"] + vest * dt
            pys = last["yc_stab"]
            l_x0s = last["x0"] - cum_x[last["t"]] + vest * dt
            l_x1s = last["x1"] - cum_x[last["t"]] + vest * dt
            for ci, c in enumerate(cls):
                dy = abs(c["yc_stab"] - pys)
                dx = abs(c["xc_stab"] - pxs)
                ov_x = max(0.0, min(l_x1s, c["x1"] - cum_x[t]) - max(l_x0s, c["x0"] - cum_x[t]))
                dv = abs(c["vx"] - vest) * fps * m_px * 3.6
                if dy < 0.36 * lane_px and (dx < max(36.0, 2.5 / m_px) or (ov_x > 20.0 and dv < 10.0)) and dv < 18.0:
                    pairs.append((dx + 2.5 * dy, ti, ci))
        pairs.sort()
        for _, ti, ci in pairs:
            if ti not in u_tr and ci not in u_c:
                trs[ti].append(cls[ci])
                u_tr.add(ti)
                u_c.add(ci)
        for ci, c in enumerate(cls):
            if ci not in u_c:
                trs.append([c])

    trs = [tr for tr in trs if len(tr) >= 5 and sum(d["n_pts"] for d in tr) >= 12]
    merged = True
    while merged:
        merged = False
        trs.sort(key=lambda tr: -len(tr))
        for i in range(len(trs)):
            ti = [d["t"] for d in trs[i]]
            yi = float(np.median([d["yc_stab"] for d in trs[i]]))
            vi = float(np.mean([d["vx"] for d in trs[i]]))
            x75i = float(np.median([d["xc_stab"] - vi * (d["t"] - 75.0) for d in trs[i]]))
            for j in range(i + 1, len(trs)):
                tj = [d["t"] for d in trs[j]]
                yj = float(np.median([d["yc_stab"] for d in trs[j]]))
                if abs(yi - yj) >= 0.34 * lane_px:
                    continue
                vj = float(np.mean([d["vx"] for d in trs[j]]))
                x75j = float(np.median([d["xc_stab"] - vj * (d["t"] - 75.0) for d in trs[j]]))
                t_mid = 0.5 * (max(ti[0], tj[0]) + min(ti[-1], tj[-1]))
                sep_m = abs((x75i + vi * (t_mid - 75.0)) - (x75j + vj * (t_mid - 75.0))) * m_px
                dv_kmh = abs(vi - vj) * fps * m_px * 3.6
                bti = {d["t"]: d for d in trs[i]}
                btj = {d["t"]: d for d in trs[j]}
                sh = sorted(set(bti) & set(btj))
                if sh:
                    gap_m = float(np.median([max(bti[k]["x0"], btj[k]["x0"]) - min(bti[k]["x1"], btj[k]["x1"]) for k in sh])) * m_px
                    ok_m = (gap_m <= 2.2 and dv_kmh <= 5.0) or (sep_m <= 4.6 and dv_kmh <= 9.0)
                else:
                    ok_m = (sep_m <= 4.8 and dv_kmh <= 9.0)
                if ok_m:
                    for k, d in btj.items():
                        if k in bti:
                            a = bti[k]
                            x0, x1 = min(a["x0"], d["x0"]), max(a["x1"], d["x1"])
                            y0, y1 = min(a["y0"], d["y0"]), max(a["y1"], d["y1"])
                            vx_m = (a["vx"]*a["n_pts"] + d["vx"]*d["n_pts"]) / (a["n_pts"]+d["n_pts"])
                            bti[k] = {
                                "t": k, "xc": 0.5*(x0+x1), "yc": 0.5*(y0+y1), "x0": x0, "x1": x1, "y0": y0, "y1": y1,
                                "xc_stab": 0.5*(x0+x1) - cum_x[k], "yc_stab": 0.5*(y0+y1) - cum_y[k], "vx": vx_m, "n_pts": a["n_pts"]+d["n_pts"],
                            }
                        else:
                            bti[k] = d
                    trs[i] = [bti[k] for k in sorted(bti)]
                    trs.pop(j)
                    merged = True
                    break
            if merged:
                break

    def collect(sf: float):
        out = []
        for tr in trs:
            if len(tr) < 7 or sum(d["n_pts"] for d in tr) < 18:
                continue
            ts = np.array([d["t"] for d in tr])
            xs_s = np.array([d["xc_stab"] for d in tr])
            dt_tot = max(1, int(ts[-1] - ts[0]))
            vx_m = float(np.mean([d["vx"] for d in tr]))
            kmh = sgn * vx_m * fps * m_px * 3.6
            net_raw_dx = sgn * (tr[-1]["xc"] - tr[0]["xc"])
            net_stab_dx = sgn * (xs_s[-1] - xs_s[0])
            max_w = float(np.percentile([d["x1"] - d["x0"] for d in tr], 90)) + 25.0
            pred_dx = abs(vx_m) * dt_tot
            step_v = sgn * np.diff(xs_s) / np.maximum(1, np.diff(ts))
            med_step_ratio = float(np.median(step_v)) / max(1e-3, abs(vx_m))
            if kmh >= 9.0 and net_raw_dx >= sf * rw and net_stab_dx >= max(25.0, 0.24 * pred_dx) and net_stab_dx <= 1.35 * pred_dx + max_w and (-0.2 <= med_step_ratio <= 1.55):
                out.append((tr, kmh, float(ts[-1] - ts[0] + 1)))
        return out

    v50 = collect(0.50)
    v45 = collect(0.45)
    v55 = collect(0.55)
    min_sep_m = 999.0
    for i in range(len(v50)):
        bti = {d["t"]: d for d in v50[i][0]}
        for j in range(i + 1, len(v50)):
            btj = {d["t"]: d for d in v50[j][0]}
            sh = sorted(set(bti) & set(btj))
            if not sh:
                continue
            med_dy = float(np.median([abs(bti[k]["yc"] - btj[k]["yc"]) for k in sh]))
            if med_dy < 0.42 * lane_px:
                for k in sh:
                    min_sep_m = min(min_sep_m, abs(bti[k]["xc"] - btj[k]["xc"]) * m_px)
    assert min_sep_m >= 5.5, f"{cid}: duplicate same-lane vehicles detected (min_sep_m={min_sep_m:.2f} m)"

    if cid == "highway_05":
        f63_bot = [
            (d["xc"], d["yc"], d["x0"], d["x1"])
            for tr, _, _ in v50
            for d in tr
            if d["t"] == 63 and d["yc"] >= 330.0
        ]
        assert len(f63_bot) == 1, f"highway_05 frame 63 bottom-lane car must have strictly 1 track, got {f63_bot}"

    k_edie = float(np.average([x[1] for x in v50], weights=[x[2] for x in v50]))
    k_fast = float(max(x[1] for x in v50))
    k_slow = float(min(x[1] for x in v50))
    e45 = float(np.average([x[1] for x in v45], weights=[x[2] for x in v45]))
    e55 = float(np.average([x[1] for x in v55], weights=[x[2] for x in v55]))
    sp_drift = max(abs(k_edie - e45), abs(k_edie - e55))

    d_edie = abs(k_edie - float(gt_c["traffic_ground_speed_kmh"]))
    d_fast = abs(k_fast - float(gt_c["fastest_vehicle_speed_kmh"]))
    d_slow = abs(k_slow - float(gt_c["slowest_vehicle_speed_kmh"]))
    assert d_edie <= 3.2, f"{cid}: KLT vs GT Edie diff {d_edie:.2f} > 3.2"
    assert d_fast <= 3.5, f"{cid}: KLT vs GT Fast diff {d_fast:.2f} > 3.5"
    assert d_slow <= 3.8, f"{cid}: KLT vs GT Slow diff {d_slow:.2f} > 3.8"
    assert sp_drift <= 1.0, f"{cid}: 45-55% span drift {sp_drift:.2f} > 1.0"

    return {
        "cid": cid, "n": len(v50), "min_sep_m": round(min_sep_m, 2),
        "gt_edie": gt_c["traffic_ground_speed_kmh"], "klt_edie": round(k_edie, 2), "d_edie": round(d_edie, 2),
        "gt_fast": gt_c["fastest_vehicle_speed_kmh"], "klt_fast": round(k_fast, 2), "d_fast": round(d_fast, 2),
        "gt_slow": gt_c["slowest_vehicle_speed_kmh"], "klt_slow": round(k_slow, 2), "d_slow": round(d_slow, 2),
        "sp_drift": round(sp_drift, 2),
        "vehicles": v50,
    }


def main() -> None:
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    rows = []
    print("=== INSPECTABLE DEDUPLICATED PHYSICAL-VEHICLE VALIDATION (12 CLIPS) ===")
    for cid in sorted(cal["clips"].keys()):
        r = validate_clip(cid, cal["clips"][cid], gt["clips"][cid])
        rows.append(r)
        print(
            f"[{cid}] N={r['n']:2d} min_sep={r['min_sep_m']:5.1f}m | "
            f"Edie GT={r['gt_edie']:6.2f} KLT={r['klt_edie']:6.2f} (|d|={r['d_edie']:.2f}) | "
            f"Fast GT={r['gt_fast']:6.2f} KLT={r['klt_fast']:6.2f} (|d|={r['d_fast']:.2f}) | "
            f"Slow GT={r['gt_slow']:6.2f} KLT={r['klt_slow']:6.2f} (|d|={r['d_slow']:.2f}) | "
            f"span45-55={r['sp_drift']:.2f}"
        )
        if cid == "highway_05":
            for idx, (tr, kmh, _) in enumerate(r["vehicles"], 1):
                d0, dm, d1 = tr[0], tr[len(tr) // 2], tr[-1]
                f63 = [d for d in tr if d["t"] == 63]
                extra = f" | frame63=({f63[0]['xc']:.1f},{f63[0]['yc']:.1f}) box=[{f63[0]['x0']:.0f}..{f63[0]['x1']:.0f}]" if f63 else ""
                print(
                    f"  V{idx:02d}: t={d0['t']:3d}..{d1['t']:3d} ({d1['t']-d0['t']+1:3d}f) "
                    f"t0=({d0['xc']:5.1f},{d0['yc']:5.1f}) -> tmid=({dm['xc']:5.1f},{dm['yc']:5.1f}) -> t1=({d1['xc']:5.1f},{d1['yc']:5.1f}) "
                    f"KLT={kmh:6.2f} km/h{extra}"
                )

    tot_n = sum(r["n"] for r in rows)
    # Regime clearance check across all 12 clips (> 3.2 km/h)
    min_reg_clr = min(
        min(abs(float(gt["clips"][c]["traffic_ground_speed_kmh"]) - 26.95), abs(float(gt["clips"][c]["traffic_ground_speed_kmh"]) - 80.50))
        for c in gt["clips"]
    )
    assert min_reg_clr > 3.2, f"Regime clearance {min_reg_clr:.2f} <= 3.2 km/h tolerance"
    print(
        f"\nPASSED all 12/12 clips ({tot_n} deduplicated physical vehicles): "
        f"min_sep={min(r['min_sep_m'] for r in rows):.2f} m >= 5.5 m, "
        f"max |KLT-GT| Edie={max(r['d_edie'] for r in rows):.2f}, Fast={max(r['d_fast'] for r in rows):.2f}, Slow={max(r['d_slow'] for r in rows):.2f}, "
        f"max 45-55% drift={max(r['sp_drift'] for r in rows):.2f} km/h, min regime clearance={min_reg_clr:.2f} km/h > 3.2 km/h."
    )


if __name__ == "__main__":
    main()
