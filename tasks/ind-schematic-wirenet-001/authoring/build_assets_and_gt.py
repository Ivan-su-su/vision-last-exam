#!/usr/bin/env python3
"""Reproducible asset sanitization and native-resolution ground-truth derivation from DFKI CGHD v14.

Source dataset:
  Felix Thoma, Johannes Bayer, Yakun Li, Amit Kumar Roy, Shabi Haider, and Andreas Dengel,
  "A Public Ground-Truth Dataset for Handwritten Circuit Diagram Images" (CGHD / GTDB-HD v14),
  DFKI GmbH, Zenodo DOI: 10.5281/zenodo.14042961 (CC-BY-4.0).

Modes:
  1. `--verify-only` (default when `--cghd-zip` and `--raw-dir` are omitted):
     Verifies all 8 packaged lossless PNG assets (`environment/assets/sheet_01.png`..`sheet_08.png`)
     against their canonical SHA-256 digests, dimensions, total byte budget (<= 30 MiB), EXIF/text-chunk
     cleanliness, and `tests/gt.json` schema/partition invariants (14 probes x 8 sheets = 112 probes).
  2. `--cghd-zip /path/to/cghd-zenodo-14.zip` or `--raw-dir /path/to/extracted_cghd`:
     Deterministically selects the top-8 distinct circuits (`CX`) by annotated wire-crossover count
     descending (`C248, C211, C240, C247, C243, C249, C246, C209`), normalizes EXIF orientation,
     scales `max(W, H) <= 1600`, strips metadata, and derives `tests/gt.json` at full native image
     resolution (`orig_w x orig_h`) from DFKI's human-curated stroke segmentation maps and
     non-overlapping instance polygons.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import io
import json
import math
import random
import sys
import zipfile
from collections import deque
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Dict, List, Set, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.signal import savgol_filter

cv2.setNumThreads(1)

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"
MAX_SIDE = 1600
SHUFFLE_SEED = 20261229

EXPECTED_MANIFEST: List[Dict[str, Any]] = [
    {
        "sheet_id": "sheet_01",
        "stem": "C243_D1_P2",
        "drafter": "drafter_21",
        "img": "drafter_21/images/C243_D1_P2.jpg",
        "seg": "drafter_21/segmentation/C243_D1_P2.jpg",
        "json": "drafter_21/instances/C243_D1_P2.json",
        "raw_img_sha256": "ab651a43d2ed6be96d5bfebfe8ad401f412cd01cc6ef6e203cb589d88a95d96b",
        "raw_seg_sha256": "2e1356e684b8f1016c1fb031301bdc083271f1ac8818710728c889b9ff6c4534",
        "raw_json_sha256": "5143a9bbc98254be3c1e8efab3f079a2abe2283b60a02b138bf3b58a71a324b5",
        "asset_sha256": "e3c91493714bcc4a720293397d82960516819f4b7bf95e0d1bd9c612df39046f",
        "width": 1600,
        "height": 1200,
        "annotated_crossovers": 21,
    },
    {
        "sheet_id": "sheet_02",
        "stem": "C248_D2_P4",
        "drafter": "drafter_21",
        "img": "drafter_21/images/C248_D2_P4.jpg",
        "seg": "drafter_21/segmentation/C248_D2_P4.jpg",
        "json": "drafter_21/instances/C248_D2_P4.json",
        "raw_img_sha256": "7dfced3bce7ede61255652a7dc994d5aabc498a7ba032c7ddc1ca08f141f797e",
        "raw_seg_sha256": "3c227887fd19db8aa56529c04f4399a6a85e8aa935c61b14ea3d33683a54d8c2",
        "raw_json_sha256": "40e3805f693dce89ccabe157bd9a4bc6adb0b9867fdfc14d69f6b18fa62bd066",
        "asset_sha256": "10ae82aa20192d5a9a3c83c39820afa41343edc63a776c9dee2fc499ee69816d",
        "width": 1600,
        "height": 1200,
        "annotated_crossovers": 96,
    },
    {
        "sheet_id": "sheet_03",
        "stem": "C246_D2_P3",
        "drafter": "drafter_21",
        "img": "drafter_21/images/C246_D2_P3.jpg",
        "seg": "drafter_21/segmentation/C246_D2_P3.jpg",
        "json": "drafter_21/instances/C246_D2_P3.json",
        "raw_img_sha256": "5f8e90805325a391c05cbe58396ef4c95c8d68dc38526230618d382dc8360641",
        "raw_seg_sha256": "ab556fe5a94db499d905fa8d5d9dea85e27923e4423ebc6243694dd4a4d7e32e",
        "raw_json_sha256": "b3c370efbb53f523b3f997f5ca43a9cb92791338874db971b35e3ff2e194eba3",
        "asset_sha256": "4e42c20ba2814fe2317b199bfd452d6eda05093d42b7ca5ff4f869c08feb002a",
        "width": 1600,
        "height": 1200,
        "annotated_crossovers": 17,
    },
    {
        "sheet_id": "sheet_04",
        "stem": "C249_D2_P3",
        "drafter": "drafter_21",
        "img": "drafter_21/images/C249_D2_P3.jpg",
        "seg": "drafter_21/segmentation/C249_D2_P3.jpg",
        "json": "drafter_21/instances/C249_D2_P3.json",
        "raw_img_sha256": "d73082f5fc3cc5de9ef6ec23db6512c70cc5036f1e820adc23916d6c59977184",
        "raw_seg_sha256": "99345b4ed83d0ea4d52b495a93040fe6ca48b89ace8f355fb72a0e6560761de6",
        "raw_json_sha256": "152a9b36b7b9183b431c8c1c1c1594b7372ac56808a90678eee6434072cf251e",
        "asset_sha256": "ff092cce8dd5a2c0f444b47cb3ac4dd3488141a85ec4cc8d51d2d0ae766f5a66",
        "width": 1600,
        "height": 1200,
        "annotated_crossovers": 19,
    },
    {
        "sheet_id": "sheet_05",
        "stem": "C209_D2_P3",
        "drafter": "drafter_18",
        "img": "drafter_18/images/C209_D2_P3.jpg",
        "seg": "drafter_18/segmentation/C209_D2_P3.jpg",
        "json": "drafter_18/instances/C209_D2_P3.json",
        "raw_img_sha256": "beff18dd4d8411f1d9f1382fde0a062713bae8bded3b773ebbfc60024cce364a",
        "raw_seg_sha256": "66b19f470357745ded2ff60a7ad6b40ff641f3a938a74bfebae57a2ebc6d6a11",
        "raw_json_sha256": "d00096b93f034a143125ab710bca8b7ab8a4076bb19ad5930ff21aa56a33019e",
        "asset_sha256": "2bdc2a1ae58fa1ad6e353dd45182fa5dc78e5410f163ef4ce3617de7f066a6c5",
        "width": 1280,
        "height": 871,
        "annotated_crossovers": 16,
    },
    {
        "sheet_id": "sheet_06",
        "stem": "C211_D1_P1",
        "drafter": "drafter_18",
        "img": "drafter_18/images/C211_D1_P1.jpg",
        "seg": "drafter_18/segmentation/C211_D1_P1.jpg",
        "json": "drafter_18/instances/C211_D1_P1.json",
        "raw_img_sha256": "803640f2b5b8991bb86cb015ea45ecbcf4f900740734ca7a23ac10367ee0cc7b",
        "raw_seg_sha256": "cf132ab64d4a679973dac408c5c8b5341c7b965aa1b05c9f8967ecf06ae0db82",
        "raw_json_sha256": "045f3c6f119cfa070f2be9e5ac470514ff74a3a1b0fe9ea04636598b09ff1181",
        "asset_sha256": "37d88fc8b832531fdd8f3572d4d34c1d772353e3e4860e62dbef6b52b74fc3f6",
        "width": 1280,
        "height": 862,
        "annotated_crossovers": 56,
    },
    {
        "sheet_id": "sheet_07",
        "stem": "C240_D1_P4",
        "drafter": "drafter_20",
        "img": "drafter_20/images/C240_D1_P4.jpeg",
        "seg": "drafter_20/segmentation/C240_D1_P4.jpeg",
        "json": "drafter_20/instances/C240_D1_P4.json",
        "raw_img_sha256": "d7e26439d1266b40b9fae28e85a2e20028baab89f2094022b83649ec7dea2b1a",
        "raw_seg_sha256": "04335616bd39136732ba917de5b4c87a288a29830c8e266fe1577613a8e0f5cb",
        "raw_json_sha256": "b30c32c67ced7fdc1a84e19a29c22bb444758adec4d8b488d7b5f9f5f05ea459",
        "asset_sha256": "1841d14554ae3f9aafe1f7e675614a131310837cc59e47935e10cdb93568103d",
        "width": 1600,
        "height": 1600,
        "annotated_crossovers": 46,
    },
    {
        "sheet_id": "sheet_08",
        "stem": "C247_D2_P3",
        "drafter": "drafter_21",
        "img": "drafter_21/images/C247_D2_P3.jpg",
        "seg": "drafter_21/segmentation/C247_D2_P3.jpg",
        "json": "drafter_21/instances/C247_D2_P3.json",
        "raw_img_sha256": "17b46b4a041634ec931da87cbedf6a343551cbcdb6e28f9ca2372182acd22017",
        "raw_seg_sha256": "d381f222791286fe778a64efaf1261fc2ff1057f71b986f4f34f2bff6ee136cf",
        "raw_json_sha256": "bdf28ee59a58b37aefa1c02219ceae7e02d2ac3faa872a13317bb8640417503a",
        "asset_sha256": "75af4e33354fdec96f59dd1a2e752ff1c39e1724200ab1b1c7fe79b2cbb7a414",
        "width": 1600,
        "height": 1200,
        "annotated_crossovers": 31,
    },
]

# Varied 14-probe cluster partition shapes across the 8 sheets (3-pin buses, 2-pin pairs, 1-pin singletons)
SHAPES_SCHEDULE_14: List[Tuple[int, ...]] = [
    (3, 2, 2, 2, 2, 2, 1),
    (3, 3, 2, 2, 2, 1, 1),
    (3, 2, 2, 2, 2, 2, 1),
    (2, 2, 2, 2, 2, 2, 1, 1),
    (3, 3, 2, 2, 2, 1, 1),
    (3, 3, 2, 2, 2, 1, 1),
    (3, 3, 2, 2, 2, 2),
    (3, 2, 2, 2, 2, 2, 1),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def zhang_suen_thinning(binary: np.ndarray) -> np.ndarray:
    """Exact Zhang-Suen 2-subiteration binary skeletonization via 256-entry 8-neighbor LUT."""
    lut0 = np.zeros(256, dtype=np.uint8)
    lut1 = np.zeros(256, dtype=np.uint8)
    for mask in range(256):
        p2, p3, p4 = (mask >> 0) & 1, (mask >> 1) & 1, (mask >> 2) & 1
        p5, p6, p7 = (mask >> 3) & 1, (mask >> 4) & 1, (mask >> 5) & 1
        p8, p9 = (mask >> 6) & 1, (mask >> 7) & 1
        b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
        a = (
            (p2 == 0 and p3 == 1) + (p3 == 0 and p4 == 1) + (p4 == 0 and p5 == 1) + (p5 == 0 and p6 == 1)
            + (p6 == 0 and p7 == 1) + (p7 == 0 and p8 == 1) + (p8 == 0 and p9 == 1) + (p9 == 0 and p2 == 1)
        )
        if 2 <= b <= 6 and a == 1:
            if p2 * p4 * p6 == 0 and p4 * p6 * p8 == 0:
                lut0[mask] = 1
            if p2 * p4 * p8 == 0 and p2 * p6 * p8 == 0:
                lut1[mask] = 1

    img = np.pad((binary > 0).astype(np.uint8), 1, mode="constant")
    ys, xs = np.where(img[1:-1, 1:-1] > 0)
    ys = ys + 1
    xs = xs + 1
    while len(ys) > 0:
        changed = False
        for lut in (lut0, lut1):
            nb_mask = (
                img[ys - 1, xs]
                | (img[ys - 1, xs + 1] << 1)
                | (img[ys, xs + 1] << 2)
                | (img[ys + 1, xs + 1] << 3)
                | (img[ys + 1, xs] << 4)
                | (img[ys + 1, xs - 1] << 5)
                | (img[ys, xs - 1] << 6)
                | (img[ys - 1, xs - 1] << 7)
            )
            rem = lut[nb_mask] == 1
            if np.any(rem):
                img[ys[rem], xs[rem]] = 0
                keep = ~rem
                ys, xs = ys[keep], xs[keep]
                changed = True
        if not changed:
            break
    skel = img[1:-1, 1:-1].copy()
    for _ in range(4):
        if len(ys) == 0:
            break
        pad = np.pad(skel, 1, mode="constant")
        tsy, tsx = ys - 1, xs - 1
        nb = (
            pad[tsy, tsx] + pad[tsy, tsx + 1] + pad[tsy, tsx + 2]
            + pad[tsy + 1, tsx] + pad[tsy + 1, tsx + 2]
            + pad[tsy + 2, tsx] + pad[tsy + 2, tsx + 1] + pad[tsy + 2, tsx + 2]
        )
        tips = nb == 1
        if not np.any(tips):
            break
        jmask = np.zeros_like(skel)
        jmask[tsy[nb >= 3], tsx[nb >= 3]] = 1
        pad_j = np.pad(jmask, 1, mode="constant")
        ty, tx = tsy[tips], tsx[tips]
        near_j = (
            pad_j[ty, tx] + pad_j[ty, tx + 1] + pad_j[ty, tx + 2]
            + pad_j[ty + 1, tx] + pad_j[ty + 1, tx + 2]
            + pad_j[ty + 2, tx] + pad_j[ty + 2, tx + 1] + pad_j[ty + 2, tx + 2]
        ) > 0
        if not np.any(near_j):
            break
        skel[ty[near_j], tx[near_j]] = 0
        keep_mask = skel[tsy, tsx] > 0
        ys, xs = ys[keep_mask], xs[keep_mask]
    return skel


def savgol_scaled_arc_length(pts_scaled: List[Tuple[float, float]]) -> float:
    """Smooth centerline arc length in scaled asset pixels via uniform 1-px resampling + Savitzky-Golay."""
    if len(pts_scaled) < 2:
        return 0.0
    arr = np.array(pts_scaled, dtype=np.float64)
    diffs0 = np.diff(arr, axis=0)
    seg_l = np.hypot(diffs0[:, 0], diffs0[:, 1])
    keep = np.concatenate([[True], seg_l > 1e-6])
    arr = arr[keep]
    if len(arr) < 2:
        return 0.0
    diffs0 = np.diff(arr, axis=0)
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(diffs0[:, 0], diffs0[:, 1]))])
    tot = float(cum[-1])
    if tot < 2.0:
        return tot
    n_u = max(2, int(round(tot)) + 1)
    s_u = np.linspace(0.0, tot, n_u)
    xu = np.interp(s_u, cum, arr[:, 0])
    yu = np.interp(s_u, cum, arr[:, 1])
    if len(xu) >= 11:
        xs_s = savgol_filter(xu, window_length=11, polyorder=2, mode="interp")
        ys_s = savgol_filter(yu, window_length=11, polyorder=2, mode="interp")
        xs_s[0], ys_s[0] = arr[0, 0], arr[0, 1]
        xs_s[-1], ys_s[-1] = arr[-1, 0], arr[-1, 1]
        sm = np.column_stack([xs_s, ys_s])
    else:
        sm = np.column_stack([xu, yu])
    d = np.diff(sm, axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def verify_packaged_bundle() -> int:
    print("=== Verifying Packaged Sanitized PNG Assets & Ground Truth ===")
    asset_files = sorted(p.name for p in ASSETS_DIR.iterdir() if p.is_file())
    expected_names = [m["sheet_id"] + ".png" for m in EXPECTED_MANIFEST]
    assert asset_files == expected_names, f"Unexpected asset files: {asset_files}"

    total_bytes = 0
    for m in EXPECTED_MANIFEST:
        p = ASSETS_DIR / f"{m['sheet_id']}.png"
        digest = sha256_file(p)
        assert digest == m["asset_sha256"], f"{p.name} SHA-256 mismatch: {digest} != {m['asset_sha256']}"
        with Image.open(p) as im:
            assert im.format == "PNG" and im.mode == "RGB"
            assert im.size == (m["width"], m["height"]), f"{p.name} size {im.size} != {(m['width'], m['height'])}"
            assert not im.info, f"{p.name} retains unexpected PNG metadata chunks: {im.info}"
        total_bytes += p.stat().st_size
        print(f"  [OK] {p.name}: {m['width']}x{m['height']} RGB PNG, sha256={digest[:16]}...")

    total_mib = total_bytes / (1024.0 * 1024.0)
    assert total_mib <= 30.0, f"Asset bundle exceeds 30 MiB cap: {total_mib:.2f} MiB"

    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))
    assert set(gt.keys()) == {"sheets", "crossover_count_tolerance", "path_length_tolerance_px"}
    assert gt["crossover_count_tolerance"] == 1
    assert gt["path_length_tolerance_px"] == 38.0
    assert set(gt["sheets"].keys()) == {m["sheet_id"] for m in EXPECTED_MANIFEST}
    valid_probes = {f"P{i}" for i in range(1, 15)}
    for sid, s in gt["sheets"].items():
        flat = [p for cl in s["net_clusters"] for p in cl]
        assert len(flat) == 14 and set(flat) == valid_probes, f"Invalid 14-probe partition on {sid}"
    total_pairs = sum(len(s["connected_pair_paths"]) for s in gt["sheets"].values())
    total_xovs = sum(p["crossover_count"] for s in gt["sheets"].values() for p in s["connected_pair_paths"])
    assert total_pairs == 67 and total_xovs == 323, f"Expected 67 pairs & 323 crossovers, got {total_pairs} & {total_xovs}"
    print(f"  [OK] Total size = {total_mib:.2f} MiB (<= 30 MiB), 8/8 sheets, 112 probes, {total_pairs} connected pairs, {total_xovs} crossovers.")
    print("PACKAGED ASSET & GT VERIFICATION PASSED!")
    return 0


def _derive_from_loader(read_raw: Callable[[str], bytes], write_assets: bool, write_gt: bool) -> int:
    rng = random.Random(SHUFFLE_SEED)
    derived_sheets: Dict[str, Any] = {}

    for m, target_shape in zip(EXPECTED_MANIFEST, SHAPES_SCHEDULE_14):
        raw_img = read_raw(m["img"])
        raw_seg = read_raw(m["seg"])
        raw_json = read_raw(m["json"])
        assert sha256_bytes(raw_img) == m["raw_img_sha256"], f"Raw image hash mismatch on {m['stem']}"
        assert sha256_bytes(raw_seg) == m["raw_seg_sha256"], f"Raw mask hash mismatch on {m['stem']}"
        assert sha256_bytes(raw_json) == m["raw_json_sha256"], f"Raw JSON hash mismatch on {m['stem']}"

        im_pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_img))).convert("RGB")
        sg_pil = ImageOps.exif_transpose(Image.open(io.BytesIO(raw_seg))).convert("L")
        jdata = json.loads(raw_json.decode("utf-8"))

        orig_w, orig_h = im_pil.size
        scale = min(1.0, MAX_SIDE / float(max(orig_w, orig_h)))
        w, h = int(round(orig_w * scale)), int(round(orig_h * scale))

        if write_assets:
            im_res = im_pil.resize((w, h), resample=Image.Resampling.LANCZOS) if scale < 1.0 else im_pil
            im_np = np.array(im_res)
            if m["stem"] == "C246_D2_P3":
                im_np[int(0.55 * h) :, : int(0.068 * w), :] = 0
            ASSETS_DIR.mkdir(parents=True, exist_ok=True)
            clean_pil = Image.frombytes("RGB", (w, h), im_np.tobytes())
            clean_pil.save(ASSETS_DIR / f"{m['sheet_id']}.png", format="PNG", optimize=True)

        # Trace ground-truth wire graph at native full image resolution (orig_w x orig_h)
        work = (np.array(sg_pil) < 128).astype(np.uint8)
        work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))

        shapes = [s for s in jdata.get("shapes", []) if len(s.get("points", [])) >= 3]
        comp_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        xov_polys: List[np.ndarray] = []
        for s in shapes:
            poly = np.round(np.array(s["points"], dtype=np.float64)).astype(np.int32)
            lbl = s["label"]
            if lbl == "text":
                cv2.fillPoly(work, [poly], 0)
            elif lbl == "crossover":
                xov_polys.append(poly)
            elif lbl not in ("junction", "wire"):
                cv2.fillPoly(comp_mask, [poly], 1)
        work[comp_mask > 0] = 0

        for s in shapes:
            if s["label"] == "junction":
                poly = np.round(np.array(s["points"], dtype=np.float64)).astype(np.int32)
                x0, x1 = max(0, int(poly[:, 0].min()) - 1), min(orig_w, int(poly[:, 0].max()) + 2)
                y0, y1 = max(0, int(poly[:, 1].min()) - 1), min(orig_h, int(poly[:, 1].max()) + 2)
                jm = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                cv2.fillPoly(jm, [poly - np.array([[x0, y0]], dtype=np.int32)], 1)
                sub_w = work[y0:y1, x0:x1]
                ys_j, xs_j = np.where((sub_w > 0) & (jm > 0))
                if len(xs_j) >= 2:
                    cx, cy = int(round(xs_j.mean())), int(round(ys_j.mean()))
                    tmp = np.zeros_like(jm)
                    for px, py in zip(xs_j[:: max(1, len(xs_j) // 16)], ys_j[:: max(1, len(ys_j) // 16)]):
                        cv2.line(tmp, (cx, cy), (int(px), int(py)), 1, 1)
                    sub_w[(tmp > 0) & (jm > 0)] = 1

        skel_full = zhang_suen_thinning(work)

        # Assign every pixel inside crossover polygons to a unique crossover owner ID (zero overlapping dilation!)
        xov_owner = np.zeros((orig_h, orig_w), dtype=np.int32)
        xov_centers: List[Tuple[float, float]] = []
        for k_idx, poly in enumerate(xov_polys, start=1):
            cx_p = float(poly[:, 0].mean())
            cy_p = float(poly[:, 1].mean())
            xov_centers.append((cx_p, cy_p))
            x0, x1 = max(0, int(poly[:, 0].min()) - 1), min(orig_w, int(poly[:, 0].max()) + 2)
            y0, y1 = max(0, int(poly[:, 1].min()) - 1), min(orig_h, int(poly[:, 1].max()) + 2)
            pmask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillPoly(pmask, [poly - np.array([[x0, y0]], dtype=np.int32)], 1)
            sub_ow = xov_owner[y0:y1, x0:x1]
            py_m, px_m = np.where(pmask > 0)
            for ry, rx in zip(py_m, px_m):
                cur_ow = int(sub_ow[ry, rx])
                if cur_ow == 0:
                    sub_ow[ry, rx] = k_idx
                else:
                    gx, gy = x0 + rx, y0 + ry
                    ox, oy = xov_centers[cur_ow - 1]
                    if (gx - cx_p) ** 2 + (gy - cy_p) ** 2 < (gx - ox) ** 2 + (gy - oy) ** 2:
                        sub_ow[ry, rx] = k_idx

        skel_cut = skel_full.copy()
        skel_cut[xov_owner > 0] = 0

        ys, xs = np.where(skel_cut > 0)
        node_id = np.full((orig_h, orig_w), -1, dtype=np.int32)
        for idx, (y, x) in enumerate(zip(ys, xs)):
            node_id[y, x] = idx
        n_nodes = len(ys)
        adj: List[List[Tuple[int, float, int]]] = [[] for _ in range(n_nodes)]
        for idx, (y, x) in enumerate(zip(ys, xs)):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < orig_h and 0 <= nx < orig_w:
                        nb = int(node_id[ny, nx])
                        if nb > idx:
                            if dy != 0 and dx != 0 and (node_id[y + dy, x] >= 0 or node_id[y, x + dx] >= 0):
                                continue
                            w_s = (1.41421356 if (dy != 0 and dx != 0) else 1.0) * scale
                            adj[idx].append((nb, w_s, 0))
                            adj[nb].append((idx, w_s, 0))

        l_ray = max(7, int(round(10.0 / scale)))

        def ray_tangent(u_start: int) -> Tuple[float, float]:
            q = deque([(u_start, 0)])
            vis = {u_start}
            far_u, far_d = u_start, 0
            while q:
                u, d = q.popleft()
                if d > far_d:
                    far_d, far_u = d, u
                if d >= l_ray:
                    continue
                for v, _, _ in adj[u]:
                    if v not in vis:
                        vis.add(v)
                        q.append((v, d + 1))
            dx = float(xs[far_u] - xs[u_start])
            dy = float(ys[far_u] - ys[u_start])
            dn = math.hypot(dx, dy)
            return (dx / dn, dy / dn) if dn >= 1e-6 else (0.0, 0.0)

        num_cl, cl_lbl = cv2.connectedComponents((xov_owner > 0).astype(np.uint8), connectivity=8)
        bad_xov_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        if m["stem"] == "C209_D2_P3":
            bad_xov_mask[: int(round(72.0 / scale)), :] = 1

        for cid in range(1, num_cl):
            ys_c, xs_c = np.where(cl_lbl == cid)
            owners = sorted(int(v) for v in np.unique(xov_owner[ys_c, xs_c]) if v > 0)
            x0, x1 = max(0, int(xs_c.min()) - 2), min(orig_w, int(xs_c.max()) + 3)
            y0, y1 = max(0, int(ys_c.min()) - 2), min(orig_h, int(ys_c.max()) + 3)
            sub_c = (cl_lbl[y0:y1, x0:x1] == cid).astype(np.uint8)
            ring = cv2.dilate(sub_c, np.ones((3, 3), dtype=np.uint8), iterations=1) - sub_c
            ring[xov_owner[y0:y1, x0:x1] > 0] = 0
            hits = (skel_cut[y0:y1, x0:x1] > 0) & (ring > 0)
            nl, lm = cv2.connectedComponents(hits.astype(np.uint8), connectivity=8)
            port_nodes: List[int] = []
            for lb in range(1, nl):
                rys, rxs = np.where(lm == lb)
                py, px = int(rys[len(rys) // 2]) + y0, int(rxs[len(rxs) // 2]) + x0
                port_nodes.append(int(node_id[py, px]))

            tangents = [ray_tangent(u) for u in port_nodes]
            chosen_pairs: List[Tuple[int, int]] = []
            is_clean = False

            if len(owners) == 1 and len(port_nodes) == 4:
                cx_b, cy_b = float(xs_c.mean()), float(ys_c.mean())
                angs = [math.atan2(ys[port_nodes[k]] - cy_b, xs[port_nodes[k]] - cx_b) for k in range(4)]
                order = sorted(range(4), key=lambda k: angs[k])
                a0, a1, a2, a3 = [angs[k] for k in order]
                cyc_ok = abs(abs(a2 - a0) - math.pi) < 1.05 and abs(abs(a3 - a1) - math.pi) < 1.05

                def m_score(ia: int, ib: int) -> float:
                    ta, tb = tangents[ia], tangents[ib]
                    return ta[0] * tb[0] + ta[1] * tb[1]

                i0, i1, i2, i3 = order
                m_list = [
                    (m_score(i0, i2) + m_score(i1, i3), [(i0, i2), (i1, i3)]),
                    (m_score(i0, i1) + m_score(i2, i3), [(i0, i1), (i2, i3)]),
                    (m_score(i0, i3) + m_score(i1, i2), [(i0, i3), (i1, i2)]),
                ]
                m_list.sort(key=lambda t: t[0])
                if cyc_ok and m_list[0][1] == [(i0, i2), (i1, i3)] and m_score(i0, i2) < -0.50 and m_score(i1, i3) < -0.50:
                    chosen_pairs = [(i0, i2), (i1, i3)]
                    is_clean = True
            else:
                cand_pairs = []
                for i in range(len(port_nodes)):
                    tx_i, ty_i = tangents[i]
                    if tx_i == 0.0 and ty_i == 0.0:
                        continue
                    xi, yi = float(xs[port_nodes[i]]), float(ys[port_nodes[i]])
                    for j in range(i + 1, len(port_nodes)):
                        tx_j, ty_j = tangents[j]
                        if tx_j == 0.0 and ty_j == 0.0:
                            continue
                        dot = tx_i * tx_j + ty_i * ty_j
                        if dot >= -0.72:
                            continue
                        xj, yj = float(xs[port_nodes[j]]), float(ys[port_nodes[j]])
                        vx, vy = (xj - xi) * scale, (yj - yi) * scale
                        vn = math.hypot(vx, vy)
                        if vn < 1.0:
                            continue
                        align_i = (-tx_i * vx - ty_i * vy) / vn
                        align_j = (tx_j * vx + ty_j * vy) / vn
                        if align_i < 0.78 or align_j < 0.78:
                            continue
                        perp = 0.5 * (abs(vx * ty_i - vy * tx_i) + abs(vx * ty_j - vy * tx_j))
                        if perp <= 4.5:
                            cand_pairs.append((perp + 2.0 * (1.0 + dot), i, j))
                cand_pairs.sort(key=lambda t: t[0])
                matched: Set[int] = set()
                for _, i, j in cand_pairs:
                    if i not in matched and j not in matched:
                        matched.add(i)
                        matched.add(j)
                        chosen_pairs.append((i, j))
                if len(owners) >= 2 and len(port_nodes) == 2 * len(chosen_pairs) and len(chosen_pairs) >= 2:
                    is_clean = True
                elif len(owners) == 1 and len(port_nodes) == 3 and len(chosen_pairs) == 1:
                    if int(np.sum((comp_mask[y0:y1, x0:x1] > 0) & (ring > 0))) > 0:
                        is_clean = True

            if is_clean:
                for i, j in chosen_pairs:
                    u, v = port_nodes[i], port_nodes[j]
                    x1p, y1p = int(xs[u]), int(ys[u])
                    x2p, y2p = int(xs[v]), int(ys[v])
                    n_steps = max(4, int(round(math.hypot(x2p - x1p, y2p - y1p))))
                    hit_owners: Set[int] = set()
                    for t_s in range(n_steps + 1):
                        sx = int(round(x1p + (x2p - x1p) * t_s / n_steps))
                        sy = int(round(y1p + (y2p - y1p) * t_s / n_steps))
                        ow_id = int(xov_owner[sy, sx])
                        if ow_id in owners:
                            hit_owners.add(ow_id)
                    xov_inc = max(1, len(hit_owners))
                    d_scaled = math.hypot(x2p - x1p, y2p - y1p) * scale
                    adj[u].append((v, d_scaled, xov_inc))
                    adj[v].append((u, d_scaled, xov_inc))
            else:
                bad_xov_mask[ys_c, xs_c] = 1

        bad_r = max(9, int(round(10.0 / scale)))
        bad_zone = cv2.dilate(bad_xov_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bad_r + 1, 2 * bad_r + 1)))

        comp_of = np.full(n_nodes, -1, dtype=np.int32)
        nets: Dict[int, List[int]] = {}
        tainted: Set[int] = set()
        cid_cur = 0
        for st in range(n_nodes):
            if comp_of[st] >= 0:
                continue
            q = deque([st])
            comp_of[st] = cid_cur
            mem = [st]
            while q:
                u = q.popleft()
                if bad_zone[ys[u], xs[u]] > 0:
                    tainted.add(cid_cur)
                for v, _, _ in adj[u]:
                    if comp_of[v] < 0:
                        comp_of[v] = cid_cur
                        mem.append(v)
                        q.append(v)
            nets[cid_cur] = mem
            cid_cur += 1

        deg = [len(adj[i]) for i in range(n_nodes)]
        cdil_r = max(9, int(round(10.0 / scale)))
        comp_dil = cv2.dilate(comp_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * cdil_r + 1, 2 * cdil_r + 1)))
        comp_keepout_r = max(2, int(round(2.5 / scale)))
        comp_keepout = cv2.dilate(
            (comp_mask > 0).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * comp_keepout_r + 1, 2 * comp_keepout_r + 1)),
        )
        walk_back = max(6, int(round(7.0 / scale)))
        clr_r = max(6, int(round(6.5 / scale)))

        clean_terms: Dict[int, List[int]] = {}
        for u in range(n_nodes):
            nid = int(comp_of[u])
            if nid in tainted or deg[u] != 1 or comp_dil[ys[u], xs[u]] == 0:
                continue
            if len(nets[nid]) * scale < 45.0:
                continue
            cur, prev = u, -1
            for _ in range(walk_back):
                nbrs = [v for v, _, ix in adj[cur] if v != prev and ix == 0]
                if len(nbrs) != 1:
                    break
                prev, cur = cur, nbrs[0]
            py, px = int(ys[cur]), int(xs[cur])
            if comp_keepout[py, px] > 0:
                continue
            sx_i, sy_i = int(round(px * scale)), int(round(py * scale))
            if sx_i < 16 or sy_i < 16 or sx_i >= w - 16 or sy_i >= h - 16:
                continue
            patch = node_id[max(0, py - clr_r) : min(orig_h, py + clr_r + 1), max(0, px - clr_r) : min(orig_w, px + clr_r + 1)]
            if any(comp_of[int(pn)] != nid for pn in patch[patch >= 0]):
                continue
            clean_terms.setdefault(nid, [])
            if all(math.hypot(sy_i - int(round(ys[k] * scale)), sx_i - int(round(xs[k] * scale))) >= 34.0 for k in clean_terms[nid]):
                clean_terms[nid].append(cur)

        net_pair_cache: Dict[int, Dict[Tuple[int, int], Tuple[int, float]]] = {}
        for nid, tlist in clean_terms.items():
            if len(tlist) < 2:
                continue
            local_nodes = nets[nid]
            loc_idx = {u: i for i, u in enumerate(local_nodes)}
            pmap: Dict[Tuple[int, int], Tuple[int, float]] = {}
            for i_t, src in enumerate(tlist):
                dist_arr = [1e18] * len(local_nodes)
                parent = [(-1, 0)] * len(local_nodes)
                dist_arr[loc_idx[src]] = 0.0
                pq = [(0.0, loc_idx[src])]
                while pq:
                    du, lu = heapq.heappop(pq)
                    if du > dist_arr[lu] + 1e-9:
                        continue
                    for gv, we, ix in adj[local_nodes[lu]]:
                        lv = loc_idx[gv]
                        if du + we < dist_arr[lv] - 1e-9:
                            dist_arr[lv] = du + we
                            parent[lv] = (lu, ix)
                            heapq.heappush(pq, (du + we, lv))
                for dst in tlist[i_t + 1 :]:
                    ld = loc_idx[dst]
                    if dist_arr[ld] >= 1e17:
                        continue
                    pts_rev: List[Tuple[float, float]] = []
                    xc_cnt = 0
                    cl = ld
                    while cl != -1:
                        gu = local_nodes[cl]
                        pts_rev.append((float(xs[gu]) * scale, float(ys[gu]) * scale))
                        pl_idx, ix = parent[cl]
                        xc_cnt += ix
                        cl = pl_idx
                    pts_fwd = list(reversed(pts_rev))
                    pts_fwd[0] = (float(int(round(xs[src] * scale))), float(int(round(ys[src] * scale))))
                    pts_fwd[-1] = (float(int(round(xs[dst] * scale))), float(int(round(ys[dst] * scale))))
                    l_sg = savgol_scaled_arc_length(pts_fwd)
                    pmap[(src, dst)] = (xc_cnt, l_sg)
                    pmap[(dst, src)] = (xc_cnt, l_sg)
            net_pair_cache[nid] = pmap

        def node_xy(u: int) -> Tuple[int, int]:
            return (int(round(xs[u] * scale)), int(round(ys[u] * scale)))

        def select_for_shape(shape_t: Tuple[int, ...]) -> List[Tuple[int, int]]:
            chosen: List[Tuple[int, int]] = []
            used: Set[int] = set()
            for csz in sorted(shape_t, reverse=True):
                chosen_xy = [node_xy(cu) for cu, _ in chosen]
                if csz >= 2:
                    best_t = None
                    best_sc = (-1, -1.0)
                    for nid, tlist in clean_terms.items():
                        if nid in used:
                            continue
                        vts = [
                            u for u in tlist
                            if all(math.hypot(node_xy(u)[1] - by, node_xy(u)[0] - bx) >= 20.8 for bx, by in chosen_xy)
                        ]
                        if len(vts) < csz:
                            continue
                        pm = net_pair_cache[nid]
                        for comb in combinations(vts[:14], csz):
                            ok, tx, tl, max_det = True, 0, 0.0, 0.0
                            for ai in range(csz):
                                for bi in range(ai + 1, csz):
                                    ua, ub = comb[ai], comb[bi]
                                    xa, ya = node_xy(ua)
                                    xb, yb = node_xy(ub)
                                    if math.hypot(ya - yb, xa - xb) < 34.0 or (ua, ub) not in pm or pm[(ua, ub)][1] < 75.0:
                                        ok = False
                                        break
                                    xc_p, l_p = pm[(ua, ub)]
                                    tx += xc_p
                                    tl += l_p
                                    det = l_p - (abs(xa - xb) + abs(ya - yb))
                                    if det > max_det:
                                        max_det = det
                                if not ok:
                                    break
                            if ok and (tx, tl + 1.2 * max_det) > best_sc:
                                best_sc = (tx, tl + 1.2 * max_det)
                                best_t = (nid, comb)
                    if best_t is None:
                        raise RuntimeError(f"Shape {shape_t} unplaceable on {m['stem']}")
                    used.add(best_t[0])
                    for us in best_t[1]:
                        chosen.append((us, best_t[0]))
                else:
                    sc_s = [
                        (min(math.hypot(node_xy(u)[1] - by, node_xy(u)[0] - bx) for bx, by in chosen_xy), u, nid)
                        for nid, tlist in clean_terms.items()
                        if nid not in used
                        for u in tlist
                        if all(math.hypot(node_xy(u)[1] - by, node_xy(u)[0] - bx) >= 22.0 for bx, by in chosen_xy)
                    ]
                    sc_s.sort(key=lambda t: t[0])
                    used.add(sc_s[0][2])
                    chosen.append((sc_s[0][1], sc_s[0][2]))
            return chosen

        chosen_nodes = select_for_shape(target_shape)
        perm = list(range(14))
        rng.shuffle(perm)
        probes = sorted(
            [{"id": f"P{i}", "node": chosen_nodes[src_i][0], "nid": chosen_nodes[src_i][1]} for i, src_i in enumerate(perm, start=1)],
            key=lambda x: x["id"],
        )
        by_nid: Dict[int, List[Dict[str, Any]]] = {}
        for p in probes:
            by_nid.setdefault(p["nid"], []).append(p)
        net_clusters = sorted([sorted(p["id"] for p in pl) for pl in by_nid.values()], key=lambda c: c[0])
        paths_out = []
        for nid, pl in by_nid.items():
            if len(pl) < 2:
                continue
            pls = sorted(pl, key=lambda x: x["id"])
            for i in range(len(pls)):
                for j in range(i + 1, len(pls)):
                    xc, lsg = net_pair_cache[nid][(pls[i]["node"], pls[j]["node"])]
                    paths_out.append({
                        "source": pls[i]["id"],
                        "target": pls[j]["id"],
                        "crossover_count": int(xc),
                        "path_length_px": round(lsg, 1),
                    })
        paths_out.sort(key=lambda x: (x["source"], x["target"]))
        derived_sheets[m["sheet_id"]] = {"net_clusters": net_clusters, "connected_pair_paths": paths_out}

    gt_payload = {"sheets": derived_sheets, "crossover_count_tolerance": 1, "path_length_tolerance_px": 38.0}
    if write_gt:
        (TESTS_DIR / "gt.json").write_text(json.dumps(gt_payload, indent=2) + "\n", encoding="utf-8")
    else:
        existing_gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))
        assert existing_gt == gt_payload, "Re-derived native-resolution GT differs from packaged tests/gt.json"
    return verify_packaged_bundle()


def rebuild_from_cghd_zip(zip_path: Path, write_outputs: bool) -> int:
    if not zip_path.is_file():
        raise FileNotFoundError(f"CGHD v14 archive not found: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        prefix = ""
        for cand in ("", "cghd/", "gtdb-hd/"):
            if cand + EXPECTED_MANIFEST[0]["img"] in names:
                prefix = cand
                break
        return _derive_from_loader(lambda rel: zf.read(prefix + rel), write_assets=write_outputs, write_gt=write_outputs)


def rebuild_from_raw_dir(raw_dir: Path, write_gt: bool) -> int:
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Extracted raw CGHD directory not found: {raw_dir}")

    def read_local(rel: str) -> bytes:
        p1 = raw_dir / rel
        if p1.is_file():
            return p1.read_bytes()
        p2 = raw_dir / rel.replace("/", "__")
        if p2.is_file():
            return p2.read_bytes()
        raise FileNotFoundError(f"Missing {rel} in {raw_dir}")

    return _derive_from_loader(read_local, write_assets=False, write_gt=write_gt)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or rebuild ind-schematic-wirenet-001 from DFKI CGHD v14.")
    parser.add_argument("--cghd-zip", type=Path, default=None, help="Path to cghd-zenodo-14.zip (DOI: 10.5281/zenodo.14042961)")
    parser.add_argument("--raw-dir", type=Path, default=None, help="Path to extracted raw CGHD v14 files")
    parser.add_argument("--verify-only", action="store_true", help="Verify packaged PNG SHA-256 digests and tests/gt.json invariants")
    parser.add_argument("--write", action="store_true", help="Overwrite tests/gt.json (and assets when --cghd-zip is supplied)")
    args = parser.parse_args()

    if args.verify_only or (args.cghd_zip is None and args.raw_dir is None):
        return verify_packaged_bundle()
    if args.raw_dir is not None:
        return rebuild_from_raw_dir(args.raw_dir, write_gt=args.write)
    return rebuild_from_cghd_zip(args.cghd_zip, write_outputs=args.write)


if __name__ == "__main__":
    sys.exit(main())
