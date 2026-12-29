#!/usr/bin/env python3
"""Deterministic asset-cropping, PNG chunk-stripping, and ground-truth derivation
script for bio-craniofacial-alizarin-osteology-001.

Reproduces environment/assets/specimen_01.png..specimen_10.png,
authoring/specimen_manifest.json, solution/specimen_manifest.json, and tests/gt.json
directly from the published Deep-Fish-Bone dataset (Kumar, Raman, Muller, Maree, &
Geurts 2026, University of Liege, Zenodo DOI 10.5281/zenodo.23125004, CC-BY-4.0;
YOLO polygon archive ZebrafishSkeleton_EVREN_YOLOSEG.zip).

Supports two modes:
  1. Full rebuild from raw source directory:
       python3 authoring/build_assets_and_gt.py --raw-dir /path/to/raw_deep_fish_bone
  2. Self-contained bit-exact verification against existing task assets & manifests
     (auto-run when --verify-only is passed or --raw-dir is omitted):
       python3 authoring/build_assets_and_gt.py --verify-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import pdist

TASK_DIR = Path(__file__).resolve().parent.parent
AUTH_DIR = Path(__file__).resolve().parent
SOL_DIR = TASK_DIR / "solution"
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"

CHOSEN_HELD_OUT_STEMS = (
    "163424271",
    "163424327",
    "163428059",
    "163433892",
    "163434132",
    "163435978",
    "163436040",
    "163446564",
    "163447111",
    "163447121",
)
CANONICAL_NAMES = [
    "P", "Op1", "Op2", "Oc1", "Oc2", "N", "M1", "M2", "Hm1", "Hm2",
    "EN1", "EN2", "D1", "D2", "CL1", "CL2", "CH1", "CH2", "CB1", "CB2",
    "Br2a", "Br2b", "Br1a", "Br1b", "VC",
]
BILATERAL_PAIRS = (
    (1, 2), (3, 4), (6, 7), (8, 9), (10, 11),
    (12, 13), (14, 15), (16, 17), (18, 19), (20, 21), (22, 23),
)
CROP_W, CROP_H = 1680, 1020
MAX_CROP_Y_END = 1700
THRESH_SPAN = 1.178
THRESH_OD = 0.283


def strip_png_ancillary(png_bytes: bytes) -> bytes:
    """Retain strictly canonical IHDR, IDAT, and IEND PNG chunks."""
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Not a valid PNG header"
    out = bytearray(png_bytes[:8])
    pos = 8
    while pos < len(png_bytes):
        ln = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        chunk_end = pos + 12 + ln
        if ctype in (b"IHDR", b"IDAT", b"IEND"):
            out.extend(png_bytes[pos:chunk_end])
        pos = chunk_end
    return bytes(out)


def mask_centroid_and_diam(h: int, w: int, pts: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    ys, xs = np.nonzero(m > 0)
    pts_i32 = np.column_stack([xs, ys]).astype(np.int32)
    hull = cv2.convexHull(pts_i32).reshape(-1, 2).astype(np.float64)
    return m, float(xs.mean()), float(ys.mean()), float(pdist(hull).max())


def compute_specimen_gt(crop_bgr: np.ndarray, cpolys: dict[int, np.ndarray]) -> dict[str, int | float]:
    h, w = crop_bgr.shape[:2]
    m_p, _, _, l_p = mask_centroid_and_diam(h, w, cpolys[0])
    _, ox1, oy1, _ = mask_centroid_and_diam(h, w, cpolys[1])
    _, ox2, oy2, _ = mask_centroid_and_diam(h, w, cpolys[2])
    _, dx1, dy1, _ = mask_centroid_and_diam(h, w, cpolys[12])
    _, dx2, dy2, _ = mask_centroid_and_diam(h, w, cpolys[13])

    span = round(math.hypot(ox1 - ox2, oy1 - oy2) / l_p, 4)
    mx_d, my_d = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
    v1x, v1y = ox1 - mx_d, oy1 - my_d
    v2x, v2y = ox2 - mx_d, oy2 - my_d
    cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (math.hypot(v1x, v1y) * math.hypot(v2x, v2y))))
    ang = round(math.degrees(math.acos(cos_t)), 2)

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    p_core = cv2.erode(m_p, k3, iterations=2, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    g_ch = crop_bgr[:, :, 1].astype(np.float64)
    bg_strip = np.concatenate([g_ch[:60, :].ravel(), g_ch[h - 60 :, :].ravel()])
    od = round(math.log10(float(np.median(bg_strip)) / float(np.mean(g_ch[p_core > 0]))), 4)

    uni = sum(1 for a, b in BILATERAL_PAIRS if (a in cpolys) ^ (b in cpolys))
    br = sum(1 for c in (20, 21, 22, 23) if c in cpolys)
    return {
        "ossified_element_count": len(cpolys),
        "unilateral_agenesis_pair_count": uni,
        "branchiostegal_ray_count": br,
        "opercular_to_parasphenoid_span_ratio": span,
        "craniofacial_apex_angle_deg": ang,
        "parasphenoid_alizarin_optical_density": od,
    }


def rebuild_from_raw(raw_dir: Path) -> None:
    ordered = sorted(CHOSEN_HELD_OUT_STEMS, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    gt_specs: dict[str, dict[str, int | float]] = {}
    manifest_items: dict[str, dict] = {}

    for idx, st in enumerate(ordered, 1):
        sid = f"specimen_{idx:02d}"
        img_candidates = list(raw_dir.rglob(f"{st}.png"))
        lbl_candidates = list(raw_dir.rglob(f"{st}.txt"))
        if not img_candidates or not lbl_candidates:
            raise FileNotFoundError(f"Missing {st}.png or {st}.txt under {raw_dir}")
        raw_bytes = img_candidates[0].read_bytes()
        raw_sha = hashlib.sha256(raw_bytes).hexdigest()
        im = cv2.imread(str(img_candidates[0]), cv2.IMREAD_COLOR)
        h_raw, w_raw = im.shape[:2]

        polys: dict[int, np.ndarray] = {}
        all_x, all_y = [], []
        for line in lbl_candidates[0].read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ps = line.strip().split()
            c = int(ps[0])
            pts = np.array([float(v) for v in ps[1:]]).reshape(-1, 2)
            pts[:, 0] *= w_raw
            pts[:, 1] *= h_raw
            polys[c] = pts
            all_x.extend([float(pts[:, 0].min()), float(pts[:, 0].max())])
            all_y.extend([float(pts[:, 1].min()), float(pts[:, 1].max())])

        x0 = max(0, min(w_raw - CROP_W, int(round(0.5 * (min(all_x) + max(all_x)))) - CROP_W // 2))
        y0 = max(0, min(MAX_CROP_Y_END - CROP_H, int(round(0.5 * (min(all_y) + max(all_y)))) - CROP_H // 2))
        crop = im[y0 : y0 + CROP_H, x0 : x0 + CROP_W].copy()
        cpolys = {c: np.round(pts - np.array([[x0, y0]], dtype=np.float64), 3) for c, pts in polys.items()}

        ok, enc = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        assert ok
        clean_png = strip_png_ancillary(bytes(enc))
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        (ASSETS_DIR / f"{sid}.png").write_bytes(clean_png)

        gt_specs[sid] = compute_specimen_gt(crop, cpolys)
        poly_payload = {str(c): pts.tolist() for c, pts in sorted(cpolys.items())}
        manifest_items[sid] = {
            "asset_file": f"{sid}.png",
            "asset_sha256": hashlib.sha256(clean_png).hexdigest(),
            "asset_bytes": len(clean_png),
            "source_stem": st,
            "source_raw_sha256": raw_sha,
            "crop_xywh": [x0, y0, CROP_W, CROP_H],
            "missing_elements": [CANONICAL_NAMES[c] for c in range(25) if c not in cpolys],
            "polygons_zlib_hex": zlib.compress(json.dumps(poly_payload, separators=(",", ":")).encode("utf-8"), 9).hex(),
        }

    gt_summary = {
        "total_ossified_elements": sum(int(v["ossified_element_count"]) for v in gt_specs.values()),
        "unilateral_agenesis_specimen_ids": [s for s in sorted(gt_specs) if int(gt_specs[s]["unilateral_agenesis_pair_count"]) >= 1],
        "broad_cephalic_span_specimen_ids": [s for s in sorted(gt_specs) if float(gt_specs[s]["opercular_to_parasphenoid_span_ratio"]) >= THRESH_SPAN],
        "hypermineralized_parasphenoid_specimen_ids": [s for s in sorted(gt_specs) if float(gt_specs[s]["parasphenoid_alizarin_optical_density"]) >= THRESH_OD],
    }
    (TESTS_DIR / "gt.json").write_text(json.dumps({"specimens": gt_specs, "cohort_summary": gt_summary}, indent=2) + "\n", encoding="utf-8")
    manifest_obj = {
        "dataset": "Deep-Fish-Bone (Kumar, Raman, Muller, Maree, & Geurts 2026)",
        "doi": "10.5281/zenodo.23125004",
        "license": "CC-BY-4.0",
        "canonical_classes": CANONICAL_NAMES,
        "bilateral_pairs": [[CANONICAL_NAMES[a], CANONICAL_NAMES[b]] for a, b in BILATERAL_PAIRS],
        "thresh_broad_cephalic_span": THRESH_SPAN,
        "thresh_hypermineralized_od": THRESH_OD,
        "specimens": manifest_items,
    }
    for out_m in (AUTH_DIR / "specimen_manifest.json", SOL_DIR / "specimen_manifest.json"):
        out_m.write_text(json.dumps(manifest_obj, indent=2) + "\n", encoding="utf-8")


def verify_existing(assets_dir: Path) -> None:
    manifest = json.loads((AUTH_DIR / "specimen_manifest.json").read_text(encoding="utf-8"))
    sol_manifest = json.loads((SOL_DIR / "specimen_manifest.json").read_text(encoding="utf-8"))
    assert manifest == sol_manifest, "authoring/ and solution/ specimen_manifest.json differ"
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    recomputed_specs: dict[str, dict[str, int | float]] = {}
    for sid, entry in sorted(manifest["specimens"].items()):
        png_path = assets_dir / entry["asset_file"]
        png_bytes = png_path.read_bytes()
        assert hashlib.sha256(png_bytes).hexdigest() == entry["asset_sha256"], f"{sid} SHA-256 mismatch"
        assert strip_png_ancillary(png_bytes) == png_bytes, f"{sid} contains ancillary PNG chunks"
        im = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
        assert im.shape == (CROP_H, CROP_W, 3), f"{sid} unexpected shape {im.shape}"
        b_ch, g_ch, r_ch = im[:, :, 0].astype(np.int16), im[:, :, 1].astype(np.int16), im[:, :, 2].astype(np.int16)
        assert int(((r_ch - g_ch > 90) & (r_ch - b_ch > 90) & (r_ch > 180)).sum()) == 0, f"{sid} residual red label"
        assert int(((r_ch >= 252) & (g_ch >= 252) & (b_ch >= 252)).sum()) == 0, f"{sid} residual scale box"

        raw_polys = json.loads(zlib.decompress(bytes.fromhex(entry["polygons_zlib_hex"])).decode("utf-8"))
        cpolys = {int(k): np.array(v, dtype=np.float64) for k, v in raw_polys.items()}
        recomputed_specs[sid] = compute_specimen_gt(im, cpolys)
        assert recomputed_specs[sid] == gt["specimens"][sid], f"{sid} GT mismatch: {recomputed_specs[sid]} vs {gt['specimens'][sid]}"

    print(json.dumps({"verify_pass": True, "specimens_verified": len(recomputed_specs), "total_elements": gt["cohort_summary"]["total_ossified_elements"]}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=None)
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if args.raw_dir is not None and not args.verify_only:
        rebuild_from_raw(args.raw_dir)
    assets_dir = args.assets_dir or args.workspace
    if assets_dir is None:
        assets_dir = ASSETS_DIR if (ASSETS_DIR / "specimen_01.png").is_file() else Path("/workspace")
    verify_existing(assets_dir)


if __name__ == "__main__":
    main()
