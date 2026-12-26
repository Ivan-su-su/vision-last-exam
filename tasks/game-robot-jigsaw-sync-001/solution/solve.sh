#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
from __future__ import annotations

import itertools
import json
from pathlib import Path
import cv2
import numpy as np

WORKSPACE = Path("/workspace")
MANIFEST_PATH = WORKSPACE / "sync_manifest.json"
OUT_PATH = WORKSPACE / "answer.json"


def extract_kinematics(mp4_path: Path, is_head: bool) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {mp4_path}")
    grays: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        g = cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
            (160, 120),
            interpolation=cv2.INTER_AREA,
        ).astype(np.float32)
        if is_head:
            # Focus on the left-arm and tabletop puzzle manipulation zone
            g = g[22:112, 8:108]
        grays.append(g)
    cap.release()
    T = len(grays) - 1
    if T < 5:
        raise RuntimeError(f"Video too short: {mp4_path}")
    e_diff = np.zeros(T, dtype=np.float64)
    e_flow = np.zeros(T, dtype=np.float64)
    for i in range(T):
        e_diff[i] = float(np.percentile(np.abs(grays[i + 1] - grays[i]), 92))
        fl = cv2.calcOpticalFlowFarneback(
            grays[i], grays[i + 1], None, 0.5, 2, 11, 2, 5, 1.1, 0
        )
        e_flow[i] = float(np.percentile(np.hypot(fl[:, :, 0], fl[:, :, 1]), 90))

    ker = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    s1 = np.log1p(np.convolve(e_diff, ker, mode="same"))
    s2 = np.log1p(np.convolve(e_flow, ker, mode="same") * 4.0)
    a1 = np.gradient(s1)
    a2 = np.gradient(s2)
    return np.stack([s1, s2, a1, a2], axis=0)


def multi_channel_zncc(h_sig: np.ndarray, w_sig: np.ndarray) -> tuple[float, int]:
    _, th = h_sig.shape
    lw = w_sig.shape[1]
    wn = (w_sig - w_sig.mean(axis=1, keepdims=True)) / (w_sig.std(axis=1, keepdims=True) + 1e-6)
    wts = np.array([0.30, 0.35, 0.175, 0.175], dtype=np.float64)
    best_r = -1e9
    best_s = 0
    for s in range(0, th - lw + 1):
        hs = h_sig[:, s : s + lw]
        hn = (hs - hs.mean(axis=1, keepdims=True)) / (hs.std(axis=1, keepdims=True) + 1e-6)
        r = float(np.sum(wts * np.mean(hn * wn, axis=1)))
        if r > best_r:
            best_r = r
            best_s = s
    return best_r, best_s


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    heads = manifest["head_clips"]
    wrists = manifest["wrist_clips"]
    n = len(heads)

    h_sigs = [extract_kinematics(WORKSPACE / h["path"], is_head=True) for h in heads]
    w_sigs = [extract_kinematics(WORKSPACE / w["path"], is_head=False) for w in wrists]

    score_mat = np.zeros((n, n), dtype=np.float64)
    lag_mat = np.zeros((n, n), dtype=int)
    for wi in range(n):
        for hi in range(n):
            r, s = multi_channel_zncc(h_sigs[hi], w_sigs[wi])
            score_mat[wi, hi] = r
            lag_mat[wi, hi] = s

    # Exact n! global maximum-weight bijection
    best_perm = max(
        itertools.permutations(range(n)),
        key=lambda p: sum(score_mat[wi, p[wi]] for wi in range(n)),
    )

    matches = {}
    for wi in range(n):
        hi = best_perm[wi]
        matches[wrists[wi]["wrist_id"]] = {
            "matched_head_id": heads[hi]["head_id"],
            "start_frame": int(lag_mat[wi, hi]),
        }
    OUT_PATH.write_text(json.dumps({"matches": matches}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PY
