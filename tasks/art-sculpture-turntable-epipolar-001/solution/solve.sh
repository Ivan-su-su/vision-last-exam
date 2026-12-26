#!/usr/bin/env bash
set -euo pipefail

python3 - << 'PYEOF'
"""Reference multi-view epipolar geometry solver for art-sculpture-turntable-epipolar-001.

Extracts SIFT keypoints across all 10 views, estimates pairwise Essential matrices
and 3D relative camera rotations R via RANSAC + recoverPose using the calibrated
pinhole intrinsics K in manifest.json, solves the exact 8! Hamiltonian path from
anchor_start to anchor_end maximizing pairwise log-inlier epipolar support, and
integrates consecutive 3D geodesic rotation angles into normalized progress s_i.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

WS = Path("/workspace")
MANIFEST = json.loads((WS / "manifest.json").read_text(encoding="utf-8"))


def main() -> None:
    intr = MANIFEST["camera_intrinsics"]
    K = np.array(
        [
            [float(intr["fx"]), 0.0, float(intr["cx"])],
            [0.0, float(intr["fy"]), float(intr["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    view_rel_paths = MANIFEST["views"]
    view_ids = [Path(p).stem for p in view_rel_paths]
    all_paths = [WS / MANIFEST["anchor_start"]] + [WS / p for p in view_rel_paths] + [WS / MANIFEST["anchor_end"]]
    n = len(all_paths)

    sift = cv2.SIFT_create(nfeatures=3000)
    kps = []
    dess = []
    for p in all_paths:
        rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kp, des = sift.detectAndCompute(gray, None)
        kps.append(kp)
        dess.append(des)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    inl_mat = np.zeros((n, n), dtype=np.int32)
    ang_mat = np.full((n, n), 180.0, dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            if dess[i] is None or dess[j] is None:
                continue
            matches = bf.knnMatch(dess[i], dess[j], k=2)
            good = [m for m, nb in matches if m.distance < 0.75 * nb.distance]
            if len(good) < 10:
                continue
            p1 = np.float32([kps[i][m.queryIdx].pt for m in good])
            p2 = np.float32([kps[j][m.trainIdx].pt for m in good])
            try:
                cv2.setRNGSeed(0)
                E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=2.0)
            except cv2.error:
                continue
            if E is None or mask is None or E.shape != (3, 3):
                continue
            inl = mask.ravel().astype(bool)
            ni = int(inl.sum())
            if ni < 8:
                continue
            _, R, _, _ = cv2.recoverPose(E, p1[inl], p2[inl], K)
            tr = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
            ang_deg = math.degrees(math.acos(tr))
            inl_mat[i, j] = inl_mat[j, i] = ni
            ang_mat[i, j] = ang_mat[j, i] = ang_deg

    # Exact (n-2)! = 8! = 40,320 Hamiltonian path maximizing consecutive log(1 + inliers)
    log_inl = np.log1p(inl_mat.astype(np.float64))
    best_perm = None
    best_score = -1e18
    for perm in itertools.permutations(range(1, n - 1)):
        path = (0,) + perm + (n - 1,)
        score = sum(float(log_inl[path[k], path[k + 1]]) for k in range(n - 1))
        if score > best_score:
            best_score = score
            best_perm = perm

    assert best_perm is not None
    full_path = (0,) + best_perm + (n - 1,)
    step_angles = [float(ang_mat[full_path[k], full_path[k + 1]]) for k in range(n - 1)]
    cum = np.cumsum([0.0] + step_angles)
    total = float(cum[-1])

    ordered_views = [view_ids[idx - 1] for idx in best_perm]
    normalized_progress = {
        ordered_views[k]: round(float(cum[k + 1] / total), 4)
        for k in range(len(ordered_views))
    }

    answer = {
        "ordered_views": ordered_views,
        "normalized_progress": normalized_progress,
    }
    (WS / "answer.json").write_text(json.dumps(answer, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PYEOF
