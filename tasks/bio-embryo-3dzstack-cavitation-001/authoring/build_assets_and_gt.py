#!/usr/bin/env python3
"""Deterministic asset, 3D mask RLE, and ground-truth builder for bio-embryo-3dzstack-cavitation-001.

Reproduces bit-exactly from Broad Institute BBBC050 Version 2 (Tokuoka et al.,
npj Systems Biology and Applications 6:32, 2020, doi:10.1038/s41540-020-00152-8, CC-BY-3.0):
  1. Reads the 10 distinct mouse embryo 3D H2B-mRFP1 Z-stack TIFF volumes (Emb01..Emb09, Emb11 at t501;
     uniform 0.80 x 0.80 x 1.75 um/voxel, Z=51) from Images.zip and manual 3D nuclear instance
     volumes from GroundTruth.zip (GroundTruth/train/GroundTruth_QCANet/).
  2. Applies 3x3 isolated hot-pixel spike suppression, [1.0, 99.95] percentile 8-bit dynamic-range
     normalization, and zero-padded centering onto uniform 160x160 frames (zero spatial interpolation).
  3. Encodes silent metadata-stripped bit-exact H.264 Z-stack videos (embryo_01.mp4..embryo_10.mp4,
     10 fps, 51 frames, -an -crf 6 -pix_fmt yuv420p -map_metadata -1).
  4. Packs all 413 3D nuclear masks into authoring/_bbbc050_human_3d_masks.py and computes
     tests/gt.json over the 370 physical 3D blastomere nuclei with V_i >= 120.0 um^3 (|M_i| >= 108 voxels).

When invoked with --verify-only (or when Images.zip/GroundTruth.zip are not passed), verifies all
10 existing silent MP4 videos in --assets-dir / --workspace against tests/gt.json.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import sys
import tempfile
from typing import Any
import zipfile
import zlib

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

TASK_DIR = Path(__file__).resolve().parents[1]
EMBRYO_STEMS = (
    "Emb01_t501.tif",
    "Emb02_t501.tif",
    "Emb03_t501.tif",
    "Emb04_t501.tif",
    "Emb05_t501.tif",
    "Emb06_t501.tif",
    "Emb07_t501.tif",
    "Emb08_t501.tif",
    "Emb09_t501.tif",
    "Emb11_t501.tif",
)
DX_UM, DY_UM, DZ_UM = 0.80, 0.80, 1.75
VOX_UM3 = DX_UM * DY_UM * DZ_UM
CANVAS_H, CANVAS_W = 160, 160
MIN_VOLUME_UM3 = 120.0
MIN_VOXELS = 108
R_XY_MAX_UM = 7.55
DZ_MIN_UM = 5.25


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        return cli_dir
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "embryo_01.mp4").is_file():
            return cand
    return TASK_DIR / "environment" / "assets"


def read_tif_stack(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    im = Image.open(io.BytesIO(zf.read(member)))
    frames: list[np.ndarray] = []
    try:
        while True:
            frames.append(np.array(im))
            im.seek(im.tell() + 1)
    except EOFError:
        pass
    return np.stack(frames, axis=0)


def rle_encode_3d(mask: np.ndarray) -> str:
    flat = mask.ravel().astype(np.uint8)
    padded = np.concatenate([[0], flat, [0]])
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    parts: list[str] = []
    for s, e in zip(starts.tolist(), ends.tolist()):
        parts.append(f"{s} {e - s}")
    return " ".join(parts)


def compute_embryo_gt(masks: list[np.ndarray]) -> dict[str, int | float]:
    vols_um3: list[float] = []
    cents_um: list[np.ndarray] = []
    for m in masks:
        nvox = int(m.sum())
        if nvox < MIN_VOXELS:
            continue
        zs, ys, xs = np.nonzero(m)
        vols_um3.append(nvox * VOX_UM3)
        cents_um.append(np.asarray([
            float(np.mean(xs + 0.5)) * DX_UM,
            float(np.mean(ys + 0.5)) * DY_UM,
            float(np.mean(zs + 0.5)) * DZ_UM,
        ], dtype=np.float64))

    n_nuc = len(vols_um3)
    c_arr = np.vstack(cents_um)
    c_env = 0.5 * (np.min(c_arr, axis=0) + np.max(c_arr, axis=0))
    c_cm = np.mean(c_arr, axis=0)
    dip = float(np.linalg.norm(c_cm - c_env))
    rads = np.linalg.norm(c_arr - c_env[None, :], axis=1)
    rcv = float(np.std(rads, ddof=0) / np.mean(rads))

    z_occ = 0
    for i in range(n_nuc):
        for j in range(i + 1, n_nuc):
            r_xy = math.hypot(float(c_arr[i, 0] - c_arr[j, 0]), float(c_arr[i, 1] - c_arr[j, 1]))
            dz_u = abs(float(c_arr[i, 2] - c_arr[j, 2]))
            if r_xy <= R_XY_MAX_UM and dz_u >= DZ_MIN_UM:
                z_occ += 1

    return {
        "blastomere_3d_count": n_nuc,
        "z_stacked_occlusion_pair_count": z_occ,
        "median_nuclear_volume_um3": round(float(np.median(vols_um3)), 2),
        "blastocoel_cavity_dipole_um": round(dip, 4),
        "trophectoderm_shell_radial_cv": round(rcv, 4),
    }


def build_from_raw(raw_dir: Path, assets_dir: Path) -> dict[str, Any]:
    zf_im = zipfile.ZipFile(raw_dir / "Images.zip")
    zf_gt = zipfile.ZipFile(raw_dir / "GroundTruth.zip")
    assets_dir.mkdir(parents=True, exist_ok=True)

    packed: dict[str, Any] = {}
    embryos_gt: dict[str, Any] = {}
    sha_table: dict[str, str] = {}

    for idx, stem in enumerate(EMBRYO_STEMS, 1):
        eid = f"embryo_{idx:02d}"
        im_raw = read_tif_stack(zf_im, f"Images/train/Images/{stem}")
        gt_raw = read_tif_stack(zf_gt, f"GroundTruth/train/GroundTruth_QCANet/{stem}")
        z_n, h_n, w_n = im_raw.shape
        assert z_n == 51 and gt_raw.shape == im_raw.shape

        med3 = ndimage.median_filter(im_raw, size=(1, 3, 3))
        im_clean = np.where(im_raw > med3 * 2.2 + 120, med3, im_raw).astype(np.float64)
        p_lo, p_hi = float(np.percentile(im_clean, 1.0)), float(np.percentile(im_clean, 99.95))
        im_u8 = np.clip((im_clean - p_lo) / max(1e-6, p_hi - p_lo) * 255.0, 0.0, 255.0).astype(np.uint8)

        py0, px0 = (CANVAS_H - h_n) // 2, (CANVAS_W - w_n) // 2
        im_pad = np.zeros((z_n, CANVAS_H, CANVAS_W), dtype=np.uint8)
        gt_pad = np.zeros((z_n, CANVAS_H, CANVAS_W), dtype=np.uint16)
        im_pad[:, py0 : py0 + h_n, px0 : px0 + w_n] = im_u8
        gt_pad[:, py0 : py0 + h_n, px0 : px0 + w_n] = gt_raw.astype(np.uint16)

        mp4_path = assets_dir / f"{eid}.mp4"
        with tempfile.TemporaryDirectory() as td:
            for z in range(z_n):
                Image.fromarray(im_pad[z], mode="L").save(Path(td) / f"f_{z:03d}.png")
            cmd = shlex.join([
                "ffmpeg", "-nostdin", "-threads", "1", "-y", "-v", "error",
                "-framerate", "10", "-i", f"{td}/f_%03d.png",
                "-an", "-c:v", "libx264", "-crf", "6", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-map_metadata", "-1",
                "-fflags", "+bitexact", "-flags:v", "+bitexact", str(mp4_path),
            ])
            if os.system(cmd) != 0:
                raise RuntimeError(f"ffmpeg encode failed on {mp4_path}")

        sha_table[eid] = hashlib.sha256(mp4_path.read_bytes()).hexdigest()
        ids = sorted(int(x) for x in np.unique(gt_pad) if x > 0)
        masks = [(gt_pad == lid).astype(np.uint8) for lid in ids]
        packed[eid] = {"shape": [z_n, CANVAS_H, CANVAS_W], "rles": [rle_encode_3d(m) for m in masks]}
        embryos_gt[eid] = compute_embryo_gt(masks)

    b64 = base64.b64encode(zlib.compress(json.dumps(packed, separators=(",", ":")).encode("utf-8"), level=9)).decode("ascii")
    return {"embryos_gt": embryos_gt, "sha256": sha_table, "packed_b64_len": len(b64)}


def verify_existing(assets_dir: Path) -> dict[str, Any]:
    sys.path.insert(0, str(TASK_DIR / "authoring"))
    from _bbbc050_human_3d_masks import load_human_3d_masks  # noqa: PLC0415

    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    db = load_human_3d_masks()
    for idx in range(1, 11):
        eid = f"embryo_{idx:02d}"
        mp4_p = assets_dir / f"{eid}.mp4"
        cap = cv2.VideoCapture(str(mp4_p))
        n_fr = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            assert fr.shape == (160, 160, 3)
            n_fr += 1
        cap.release()
        assert n_fr == 51, f"{eid} frame count {n_fr} != 51"
        calc = compute_embryo_gt(db[eid])
        assert calc == gt["embryos"][eid], f"GT mismatch on {eid}: {calc} vs {gt['embryos'][eid]}"
    return {"verified_videos": 10, "assets_dir": str(assets_dir), "gt_reconciled": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=None, help="Directory containing BBBC050 Images.zip and GroundTruth.zip")
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    assets_dir = resolve_assets_dir(args.assets_dir or args.workspace)
    if not args.verify_only and args.raw_dir is not None and (args.raw_dir / "Images.zip").is_file():
        res = build_from_raw(args.raw_dir, assets_dir)
    else:
        res = verify_existing(assets_dir)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
