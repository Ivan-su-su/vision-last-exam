#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path
import cv2
import numpy as np

WORKSPACE = Path("/workspace")
MANIFEST_PATH = WORKSPACE / "formations.json"
OUT_PATH = WORKSPACE / "answer.json"

FW, FH = 48, 64
HANN = np.outer(np.hanning(FH), np.hanning(FW)).astype(np.float32)
_yy, _xx = np.mgrid[0:FH, 0:FW]
_dy = np.minimum(_yy, FH - _yy)
_dx = np.minimum(_xx, FW - _xx)
Y_GAUSS = np.exp(-0.5 * ((_dx / 2.0) ** 2 + (_dy / 2.4) ** 2)).astype(np.float32)
YF = np.fft.rfft2(Y_GAUSS)


def read_video_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if len(frames) < 2:
        raise RuntimeError(f"Video too short: {path}")
    return frames


def extract_dcf_feat(
    lab: np.ndarray,
    fgs: np.ndarray,
    cx: float,
    cy: float,
    rw: float,
    rh: float,
) -> np.ndarray:
    sx = rw / float(FW)
    sy = rh / float(FH)
    M = np.array(
        [[1.0 / sx, 0.0, -(cx - 0.5 * rw) / sx], [0.0, 1.0 / sy, -(cy - 0.5 * rh) / sy]],
        dtype=np.float32,
    )
    lp = cv2.warpAffine(lab, M, (FW, FH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    fp = cv2.warpAffine(fgs, M, (FW, FH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    L = lp[:, :, 0] / 255.0
    a = (lp[:, :, 1] - 128.0) / 128.0
    b = (lp[:, :, 2] - 128.0) / 128.0
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    feat = np.stack([L, a, b, gx, gy, 1.3 * fp], axis=0)
    feat -= feat.mean(axis=(1, 2), keepdims=True)
    feat *= HANN[None, :, :]
    return feat


def run_bidirectional_dcf(
    frames: list[np.ndarray],
    boxes0: list[list[float]],
    boxes1: list[list[float]],
) -> tuple[int, ...]:
    n = len(frames)
    H, W = frames[0].shape[:2]
    k = len(boxes0)
    labs = [cv2.cvtColor(f, cv2.COLOR_BGR2LAB) for f in frames]

    # Build clean background using frame 0 outside initial boxes and late-clip median inside initial boxes
    late = np.stack(frames[max(1, n // 5) :: 5], axis=0)
    lmed = np.median(late, axis=0).astype(np.float32)
    bg = frames[0].astype(np.float32).copy()
    for x, y, w, h in boxes0:
        x0, y0 = max(0, int(x - 8)), max(0, int(y - 8))
        x1, y1 = min(W, int(x + w + 8)), min(H, int(y + h + 8))
        bg[y0:y1, x0:x1] = lmed[y0:y1, x0:x1]
    fg_soft = [
        np.clip((np.max(np.abs(f.astype(np.float32) - bg), axis=2) - 12.0) / 40.0, 0.0, 1.0).astype(np.float32)
        for f in frames
    ]

    yy_f, xx_f = np.mgrid[0:FH, 0:FW]

    def one_pass(init_boxes: list[list[float]], reverse: bool) -> np.ndarray:
        seq_idx = list(range(n - 1, -1, -1)) if reverse else list(range(n))
        tracks = []
        for x, y, w, h in init_boxes:
            cx, cy = x + 0.5 * w, y + 0.5 * h
            rw, rh = max(60.0, 2.3 * w), max(90.0, 1.7 * h)
            fm = extract_dcf_feat(labs[seq_idx[0]], fg_soft[seq_idx[0]], cx, cy, rw, rh)
            XF = np.fft.rfft2(fm, axes=(1, 2))
            A0 = np.conj(XF) * YF[None, :, :]
            B0 = np.sum(np.real(XF * np.conj(XF)), axis=0)
            tracks.append(
                {
                    "cx": cx,
                    "cy": cy,
                    "w": w,
                    "h": h,
                    "rw": rw,
                    "rh": rh,
                    "vx": 0.0,
                    "vy": 0.0,
                    "A": A0.copy(),
                    "B": B0.copy(),
                    "occ": 0,
                }
            )
        traj = np.zeros((n, k, 2), dtype=np.float32)
        for i, tr in enumerate(tracks):
            traj[seq_idx[0], i] = (tr["cx"], tr["cy"])

        for step in range(1, n):
            t = seq_idx[step]
            lab, fgs = labs[t], fg_soft[t]
            pred_x = [tr["cx"] + tr["vx"] for tr in tracks]
            pred_y = [tr["cy"] + tr["vy"] for tr in tracks]

            resps = []
            psrs0 = []
            for i, tr in enumerate(tracks):
                fm = extract_dcf_feat(lab, fgs, pred_x[i], pred_y[i], tr["rw"], tr["rh"])
                ZF = np.fft.rfft2(fm, axes=(1, 2))
                rs = np.fft.fftshift(np.fft.irfft2(np.sum(tr["A"] * ZF, axis=0) / (tr["B"] + 0.015), s=(FH, FW)))
                py, px = divmod(int(np.argmax(rs)), FW)
                pk = float(rs[py, px])
                m = np.ones((FH, FW), dtype=bool)
                m[max(0, py - 3) : min(FH, py + 4), max(0, px - 3) : min(FW, px + 4)] = False
                psr = (pk - float(rs[m].mean())) / (float(rs[m].std()) + 1e-6)
                resps.append(rs)
                psrs0.append(psr)

            # Front-to-back & confidence-ordered exclusion placement
            order = sorted(range(k), key=lambda i: -(pred_y[i] + 0.5 * tracks[i]["h"] + 12.0 * min(psrs0[i], 15.0)))
            nx = [0.0] * k
            ny = [0.0] * k
            placed: list[int] = []

            for i in order:
                tr = tracks[i]
                rs = resps[i].copy()
                cand_x = pred_x[i] + (xx_f - FW // 2) * (tr["rw"] / FW)
                cand_y = pred_y[i] + (yy_f - FH // 2) * (tr["rh"] / FH)
                for j in placed:
                    excl = (np.abs(cand_x - nx[j]) < 0.40 * (tr["w"] + tracks[j]["w"])) & (
                        np.abs(cand_y - ny[j]) < 0.40 * (tr["h"] + tracks[j]["h"])
                    )
                    rs[excl] = -1e9
                py, px = divmod(int(np.argmax(rs)), FW)
                pk = float(resps[i][py, px])
                m = np.ones((FH, FW), dtype=bool)
                m[max(0, py - 3) : min(FH, py + 4), max(0, px - 3) : min(FW, px + 4)] = False
                psr = (pk - float(resps[i][m].mean())) / (float(resps[i][m].std()) + 1e-6)
                cx_c = pred_x[i] + (px - FW // 2) * (tr["rw"] / FW)
                cy_c = pred_y[i] + (py - FH // 2) * (tr["rh"] / FH)
                if psr < 5.2:
                    nx[i], ny[i] = pred_x[i], pred_y[i]
                    tr["occ"] += 1
                else:
                    dd = math.hypot(cx_c - pred_x[i], cy_c - pred_y[i])
                    if dd > 28.0:
                        cx_c = pred_x[i] + (cx_c - pred_x[i]) * (28.0 / dd)
                        cy_c = pred_y[i] + (cy_c - pred_y[i]) * (28.0 / dd)
                    nx[i], ny[i] = cx_c, cy_c
                    tr["occ"] = 0
                nx[i] = float(np.clip(nx[i], 10.0, W - 10.0))
                ny[i] = float(np.clip(ny[i], 10.0, H - 10.0))
                placed.append(i)

            for i, tr in enumerate(tracks):
                sx, sy = nx[i] - tr["cx"], ny[i] - tr["cy"]
                tr["cx"], tr["cy"] = nx[i], ny[i]
                traj[t, i] = (nx[i], ny[i])
                iso = all(
                    (i == j)
                    or (
                        abs(nx[i] - nx[j]) > 0.65 * (tr["w"] + tracks[j]["w"])
                        or abs(ny[i] - ny[j]) > 0.65 * (tr["h"] + tracks[j]["h"])
                    )
                    for j in range(k)
                )
                if iso and tr["occ"] == 0:
                    tr["vx"] = 0.55 * tr["vx"] + 0.45 * sx
                    tr["vy"] = 0.55 * tr["vy"] + 0.45 * sy
                    fn = extract_dcf_feat(lab, fgs, nx[i], ny[i], tr["rw"], tr["rh"])
                    XF = np.fft.rfft2(fn, axes=(1, 2))
                    tr["A"] = 0.88 * tr["A"] + 0.12 * (np.conj(XF) * YF[None, :, :])
                    tr["B"] = 0.88 * tr["B"] + 0.12 * np.sum(np.real(XF * np.conj(XF)), axis=0)
                elif tr["occ"] > 15:
                    tr["vx"] *= 0.92
                    tr["vy"] *= 0.92
        return traj

    F = one_pass(boxes0, reverse=False)
    B = one_pass(boxes1, reverse=True)
    vF = F[2:] - F[:-2]
    vB = B[2:] - B[:-2]
    ts = np.linspace(0.0, 1.0, n - 2)
    w_t = 0.5 + 1.0 * np.sin(np.pi * ts)
    S = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            d = np.linalg.norm(F[1:-1, i, :] - B[1:-1, j, :], axis=1)
            dv = np.linalg.norm(vF[:, i, :] - vB[:, j, :], axis=1)
            d_end = float(np.linalg.norm(F[-1, i] - B[-1, j]))
            d_st = float(np.linalg.norm(F[0, i] - B[0, j]))
            S[i, j] = (
                float(np.mean(w_t * np.exp(-0.5 * (d / 26.0) ** 2) * np.exp(-0.5 * (dv / 12.0) ** 2)))
                + 0.25 * math.exp(-0.5 * (d_end / 32.0) ** 2)
                + 0.25 * math.exp(-0.5 * (d_st / 32.0) ** 2)
            )

    best_perm = max(
        itertools.permutations(range(k)),
        key=lambda p: sum(S[i, p[i]] for i in range(k)),
    )
    return best_perm


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out = {"clips": {}}
    for clip in manifest["clips"]:
        cid = clip["clip_id"]
        frames = read_video_frames(WORKSPACE / clip["clip_path"])
        a_keys = sorted(clip["start_athletes"].keys(), key=lambda s: int(s[1:]))
        b_keys = sorted(clip["end_boxes"].keys(), key=lambda s: int(s[1:]))
        boxes0 = [clip["start_athletes"][k] for k in a_keys]
        boxes1 = [clip["end_boxes"][k] for k in b_keys]

        perm = run_bidirectional_dcf(frames, boxes0, boxes1)
        id_map = {a_keys[i]: b_keys[perm[i]] for i in range(len(a_keys))}
        # Compute left-to-right ordering of A1..Ak at the final frame from their matched end box x-centers
        end_order = sorted(
            a_keys,
            key=lambda a: clip["end_boxes"][id_map[a]][0] + 0.5 * clip["end_boxes"][id_map[a]][2],
        )
        out["clips"][cid] = {
            "identity_mapping": id_map,
            "end_left_to_right_order": end_order,
        }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PY
