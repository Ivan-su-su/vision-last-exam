#!/usr/bin/env bash
set -euo pipefail

workspace="${VLE_WORKSPACE_DIR:-/workspace}"
py_bin="${VLE_PYTHON:-python3}"

"$py_bin" - "$workspace" <<'PYEOF'
import json
import sys
from pathlib import Path
import cv2
import numpy as np

workspace = Path(sys.argv[1])
cal = json.loads((workspace / "roadway_calibration.json").read_text(encoding="utf-8"))


def resolve_path(declared: str) -> Path:
    rel = declared[len("/workspace/"):] if declared.startswith("/workspace/") else declared
    return workspace / rel


def analyze_clip(vp: Path, road_roi, shoulder_rois, m_px: float, fps_decl: float):
    cap = cv2.VideoCapture(str(vp))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or fps_decl
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(frames) < 10:
        raise RuntimeError(f"Failed to decode frames from {vp}")

    t_len, h, w = len(frames), frames[0].shape[0], frames[0].shape[1]
    sh_mask = np.zeros((h, w), dtype=np.uint8)
    for sx1, sy1, sx2, sy2 in shoulder_rois:
        sh_mask[sy1:sy2, sx1:sx2] = 255

    lk_params = dict(
        winSize=(25, 25),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02),
    )
    dxs, dys = [], []
    for t in range(t_len - 1):
        p0 = cv2.goodFeaturesToTrack(
            frames[t], maxCorners=160, qualityLevel=0.02, minDistance=10, mask=sh_mask
        )
        if p0 is None or len(p0) < 12:
            dxs.append(0.0)
            dys.append(0.0)
            continue
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(frames[t], frames[t + 1], p0, None, **lk_params)
        p0b, st2, _ = cv2.calcOpticalFlowPyrLK(frames[t + 1], frames[t], p1, None, **lk_params)
        fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.5)
        if int(good.sum()) < 8:
            dxs.append(0.0)
            dys.append(0.0)
            continue
        disp = (p1[good] - p0[good]).reshape(-1, 2)
        dxs.append(float(np.median(disp[:, 0])))
        dys.append(float(np.median(disp[:, 1])))

    dxs_arr = np.array(dxs, dtype=np.float64)
    dys_arr = np.array(dys, dtype=np.float64)
    med_dx_bg = float(np.median(dxs_arr))
    drone_speed_kmh = -med_dx_bg * fps * m_px * 3.6

    rx1, ry1, rx2, ry2 = road_roi
    rw = rx2 - rx1
    mov_frames = []
    for t in range(t_len - 4):
        sdx = float(np.sum(dxs_arr[t : t + 4]))
        sdy = float(np.sum(dys_arr[t : t + 4]))
        M_back = np.array([[1.0, 0.0, -sdx], [0.0, 1.0, -sdy]], dtype=np.float32)
        aligned = cv2.warpAffine(
            frames[t + 4], M_back, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        diff = np.abs(frames[t].astype(np.float32) - aligned.astype(np.float32))
        mov_frames.append(np.maximum(diff[ry1:ry2, rx1:rx2] - 18.0, 0.0))
    mov = np.stack(mov_frames, axis=0)

    vg_estimates = []
    fft_n = 1 << (2 * rw - 1).bit_length()
    max_s = min(100, rw // 2)
    shifts = np.concatenate([np.arange(-max_s, 0), np.arange(0, max_s + 1)])
    for lag in (1, 2, 3):
        A = np.fft.rfft(mov[:-lag], n=fft_n, axis=2)
        B = np.fft.rfft(mov[lag:], n=fft_n, axis=2)
        xc = np.fft.irfft(np.sum(np.conj(A) * B, axis=(0, 1)), n=fft_n)
        denom = float(np.sqrt(np.sum(mov[:-lag] ** 2) * np.sum(mov[lag:] ** 2)) + 1e-6)
        xc = xc / denom
        vals = np.concatenate([xc[fft_n - max_s : fft_n], xc[0 : max_s + 1]])
        bi = int(np.argmax(vals))
        sub = 0.0
        if 0 < bi < len(vals) - 1:
            d2 = vals[bi - 1] - 2.0 * vals[bi] + vals[bi + 1]
            if abs(d2) > 1e-9:
                sub = 0.5 * (vals[bi - 1] - vals[bi + 1]) / d2
        v_img = float(shifts[bi] + sub) / float(lag)
        vg_estimates.append(v_img - med_dx_bg)

    med_vg = float(np.median(vg_estimates))
    traffic_kmh = abs(med_vg) * fps * m_px * 3.6
    direction = "left_to_right" if med_vg > 0 else "right_to_left"
    if traffic_kmh < 26.0:
        regime = "queued_jam"
    elif traffic_kmh < 75.0:
        regime = "moderate_flow"
    else:
        regime = "free_flow"
    return {
        "drone_speed_kmh": round(drone_speed_kmh, 2),
        "traffic_ground_speed_kmh": round(traffic_kmh, 2),
        "traffic_direction": direction,
        "regime": regime,
    }


clips_out = {}
for cid in sorted(cal["clips"].keys()):
    cs = cal["clips"][cid]
    clips_out[cid] = analyze_clip(
        resolve_path(cs["video_path"]),
        cs["roadway_roi_xyxy"],
        cs["shoulder_rois_xyxy"],
        float(cs["meters_per_pixel"]),
        float(cs["fps"]),
    )

order = [cid for cid, _ in sorted(clips_out.items(), key=lambda kv: kv[1]["traffic_ground_speed_kmh"])]
answer = {"clips": clips_out, "ascending_speed_order": order}
(workspace / "answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")
PYEOF
