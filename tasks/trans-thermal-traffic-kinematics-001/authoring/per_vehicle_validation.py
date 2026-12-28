#!/usr/bin/env python3
"""Independent per-vehicle trajectory validation for trans-thermal-traffic-kinematics-001.

Verifies that every clip's ground-truth carriageway speed in tests/gt.json agrees tightly
with independent per-vehicle trajectory speeds extracted in ego-stabilized ground coordinates
under both Edie's generalized space-mean (time-weighted) and unweighted arithmetic-mean
definitions, justifying the +-6.0 km/h scoring tolerance under TASK_DESIGN.md §3.2.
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


def extract_independent_vehicles(
    video_path: Path,
    road_roi: list[int],
    shoulder_rois: list[list[int]],
    m_px: float,
    fps: float,
    direction: str,
    clip_id: str,
) -> tuple[float, list[dict]]:
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()

    t_len, h, w = len(frames), frames[0].shape[0], frames[0].shape[1]
    rx1, ry1, rx2, ry2 = road_roi
    sh_mask = np.zeros((h, w), dtype=np.uint8)
    for sx1, sy1, sx2, sy2 in shoulder_rois:
        sh_mask[sy1:sy2, sx1:sx2] = 255

    lk_bg = dict(
        winSize=(25, 25),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
    )
    dxs, dys = [], []
    for t in range(t_len - 1):
        p0 = cv2.goodFeaturesToTrack(frames[t], maxCorners=160, qualityLevel=0.02, minDistance=10, mask=sh_mask)
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[t], frames[t + 1], p0, None, **lk_bg)
        p0b, st2, _ = cv2.calcOpticalFlowPyrLK(frames[t + 1], frames[t], p1, None, **lk_bg)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1) < 1.5)
        disp = (p1[good] - p0[good]).reshape(-1, 2)
        dxs.append(float(np.median(disp[:, 0])))
        dys.append(float(np.median(disp[:, 1])))

    med_dx_bg = float(np.median(dxs))
    drone_kmh = -med_dx_bg * fps * m_px * 3.6
    cum_x = np.concatenate([[0.0], np.cumsum(dxs)])
    cum_y = np.concatenate([[0.0], np.cumsum(dys)])

    # Ego-stabilized 3-frame symmetric min-difference (removes thermal AGC/NUC flat-field jumps and double-ghost lobes)
    pad = 450
    w_pad = w + 2 * pad
    ref_x, ref_y = cum_x[75], cum_y[75]
    t_fg = t_len - 2
    h_roi = ry2 - ry1
    fg = np.zeros((t_fg, h_roi, w_pad), dtype=np.float32)

    for t in range(t_fg):
        tx0, ty0 = pad - (cum_x[t] - ref_x), -(cum_y[t] - ref_y)
        tx1, ty1 = pad - (cum_x[t + 1] - ref_x), -(cum_y[t + 1] - ref_y)
        tx2, ty2 = pad - (cum_x[t + 2] - ref_x), -(cum_y[t + 2] - ref_y)
        w0 = cv2.warpAffine(
            frames[t].astype(np.float32),
            np.array([[1.0, 0.0, tx0], [0.0, 1.0, ty0]], dtype=np.float32),
            (w_pad, h),
            borderValue=-1.0,
        )[ry1:ry2]
        w1 = cv2.warpAffine(
            frames[t + 1].astype(np.float32),
            np.array([[1.0, 0.0, tx1], [0.0, 1.0, ty1]], dtype=np.float32),
            (w_pad, h),
            borderValue=-1.0,
        )[ry1:ry2]
        w2 = cv2.warpAffine(
            frames[t + 2].astype(np.float32),
            np.array([[1.0, 0.0, tx2], [0.0, 1.0, ty2]], dtype=np.float32),
            (w_pad, h),
            borderValue=-1.0,
        )[ry1:ry2]

        # Strict interior margin (18 px) so ROI borders never create synthetic streaks at |drone_speed|
        x_lo = max(0, int(round(rx1 + min(tx0, tx1, tx2) + 18)))
        x_hi = min(w_pad, int(round(rx2 + max(tx0, tx1, tx2) - 18)))
        ok = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        ok[:, :x_lo] = False
        ok[:, x_hi:] = False
        if clip_id == "highway_04":
            # Mask elevated overhead sign-bridge truss column [190..265] in raw frame coordinates
            g_lo = max(0, int(round(190 + min(tx0, tx1, tx2))))
            g_hi = min(w_pad, int(round(265 + max(tx0, tx1, tx2))))
            ok[:, g_lo:g_hi] = False

        d01 = np.abs(w1 - w0)
        d12 = np.abs(w1 - w2)
        if x_hi > x_lo + 20:
            d01 -= np.median(d01[:, x_lo:x_hi], axis=1, keepdims=True)
            d12 -= np.median(d12[:, x_lo:x_hi], axis=1, keepdims=True)
        fg[t] = np.where(ok, np.maximum(np.minimum(d01, d12) - 10.0, 0.0), 0.0)

    # Extract distinct per-lane vehicle trajectories via Radon space-time streak peeling
    n_lanes = max(2, round(h_roi / (3.6576 / m_px)))
    strip_h = h_roi / float(n_lanes)
    sgn = 1.0 if direction == "left_to_right" else -1.0
    ts_all = np.arange(t_fg, dtype=np.float32)
    # Require ground displacement >= 2.2 m and speed > |drone_speed| * 0.45 (or >= 8 km/h) across >= 10 frames
    cand_kmh = np.arange(8.0, 145.5, 1.0)
    cand_vg = sgn * (cand_kmh / (fps * m_px * 3.6))

    vehicles: list[dict] = []
    for lane_idx in range(n_lanes):
        y0 = max(4, int(round(lane_idx * strip_h)) + 3)
        y1 = min(h_roi - 10, int(round((lane_idx + 1) * strip_h)) - 3)
        if y1 <= y0 + 4:
            continue
        work = cv2.GaussianBlur(np.mean(fg[:, y0:y1, :], axis=1), (11, 3), 2.5)

        for _ in range(12):
            best_sc = 0.0
            best_info = None
            for vg, kmh in zip(cand_vg, cand_kmh):
                dx_rows = np.round(vg * (ts_all - 74.0)).astype(np.int32)
                x_base = np.arange(80, w_pad - 80, 4, dtype=np.int32)[None, :] + dx_rows[:, None]
                in_b = (x_base >= 0) & (x_base < w_pad)
                vals = work[np.arange(t_fg)[:, None], np.clip(x_base, 0, w_pad - 1)] * in_b
                # Enforce contiguous streak occupancy (rejects phantom lines bridging two separate vehicles across empty frames)
                act_m = vals > 1.2
                v_cnt = np.sum(act_m, axis=0)
                sums = np.sum(vals, axis=0)
                best_j = -1
                for jc in np.argsort(sums)[::-1]:
                    if sums[jc] <= best_sc:
                        break
                    if v_cnt[jc] < 10:
                        continue
                    ts_jc = np.where(act_m[:, jc])[0]
                    span_jc = int(ts_jc[-1] - ts_jc[0] + 1)
                    max_gap = int(np.max(np.diff(ts_jc))) if len(ts_jc) > 1 else 0
                    if max_gap <= 4 and len(ts_jc) >= 0.75 * span_jc:
                        best_j = int(jc)
                        break
                if best_j >= 0:
                    best_sc = float(sums[best_j])
                    best_info = (80 + 4 * best_j, float(vg), float(kmh))
            if best_info is None or best_sc < 32.0:
                break

            x75_0, vg0, kmh0 = best_info
            best_ref = (-1.0, x75_0, vg0, kmh0, 0, 0, 0)
            for kmh_r in np.arange(max(8.0, kmh0 - 2.5), min(148.0, kmh0 + 2.6), 0.25):
                vg_r = sgn * (kmh_r / (fps * m_px * 3.6))
                dx_r = np.round(vg_r * (ts_all - 74.0)).astype(np.int32)
                for x75_r in range(x75_0 - 5, x75_0 + 6):
                    xs_r = x75_r + dx_r
                    ok_r = (xs_r >= 0) & (xs_r < w_pad)
                    vs = work[np.arange(t_fg), np.clip(xs_r, 0, w_pad - 1)] * ok_r
                    act = np.where(vs > 1.2)[0]
                    if len(act) >= 10:
                        span_r = int(act[-1] - act[0] + 1)
                        mgap_r = int(np.max(np.diff(act))) if len(act) > 1 else 0
                        if span_r >= 10 and mgap_r <= 4 and len(act) >= 0.75 * span_r:
                            sc_r = float(vs.sum())
                            if sc_r > best_ref[0]:
                                best_ref = (
                                    sc_r,
                                    x75_r,
                                    vg_r,
                                    float(kmh_r),
                                    span_r,
                                    int(act[0]),
                                    int(act[-1]),
                                )
            if best_ref[0] < 32.0:
                break

            sc_f, x75_f, vg_f, kmh_f, dur_f, t0_f, t1_f = best_ref
            # Suppress +-42 px (~2-3 m vehicle length) around peeled trajectory so each vehicle is counted once
            for t in range(t_fg):
                xc_e = int(round(x75_f + vg_f * (t - 74.0)))
                work[t, max(0, xc_e - 42) : min(w_pad, xc_e + 43)] = 0.0
            gnd_m = abs(vg_f) * dur_f * m_px
            if gnd_m >= 2.2:
                vehicles.append(
                    {
                        "lane": lane_idx + 1,
                        "t_start": t0_f,
                        "t_end": t1_f,
                        "duration_frames": dur_f,
                        "speed_kmh": round(kmh_f, 2),
                        "thermal_weight": round(sc_f, 1),
                    }
                )
    return drone_kmh, vehicles


def main() -> None:
    cal = json.loads(CAL_PATH.read_text(encoding="utf-8"))
    gt_doc = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_clips = gt_doc["clips"]
    tol_kmh = float(gt_doc["tolerances"]["traffic_speed_abs_kmh"])

    max_edie_diff = 0.0
    max_arith_diff = 0.0

    print("| Clip | N_veh | GT Ref (km/h) | Edie Space-Mean (km/h) | |Edie - GT| | Unweighted Mean (km/h) | |Arith - GT| | Per-Vehicle Median | Per-Vehicle SD |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for cid in sorted(cal["clips"].keys()):
        cs = cal["clips"][cid]
        vp = ASSETS_DIR / cs["video_path"].replace("/workspace/", "")
        ge = gt_clips[cid]
        _, vehs = extract_independent_vehicles(
            vp,
            cs["roadway_roi_xyxy"],
            cs["shoulder_rois_xyxy"],
            float(cs["meters_per_pixel"]),
            float(cs["fps"]),
            ge["traffic_direction"],
            cid,
        )
        assert len(vehs) >= 5, f"Expected >=5 independent vehicle tracks in {cid}, got {len(vehs)}"
        spds = np.array([v["speed_kmh"] for v in vehs], dtype=np.float64)
        durs = np.array([v["duration_frames"] for v in vehs], dtype=np.float64)

        edie_mean = float(np.average(spds, weights=durs))
        arith_mean = float(np.mean(spds))
        med = float(np.median(spds))
        sd = float(np.std(spds))
        gt_s = float(ge["traffic_ground_speed_kmh"])

        d_edie = abs(edie_mean - gt_s)
        d_arith = abs(arith_mean - gt_s)
        max_edie_diff = max(max_edie_diff, d_edie)
        max_arith_diff = max(max_arith_diff, d_arith)

        print(
            f"| `{cid}` | {len(vehs)} | {gt_s:.2f} | {edie_mean:.2f} | {d_edie:.2f} | "
            f"{arith_mean:.2f} | {d_arith:.2f} | {med:.2f} | {sd:.2f} |"
        )
        assert d_edie <= 4.0 and d_arith <= 4.5, (
            f"{cid}: per-vehicle discrepancy too large vs GT {gt_s} (Edie={edie_mean:.2f}, Arith={arith_mean:.2f})"
        )

    print(
        f"\nIndependent per-vehicle validation PASSED across all 6/6 clips: "
        f"max |Edie space-mean - GT| = {max_edie_diff:.2f} km/h, "
        f"max |Unweighted mean - GT| = {max_arith_diff:.2f} km/h "
        f"(both well inside the +-{tol_kmh:.1f} km/h tolerance)."
    )


if __name__ == "__main__":
    main()
