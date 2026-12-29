#!/usr/bin/env python3
"""Reference oracle solver for bio-craniofacial-alizarin-osteology-001.

Loads solution/specimen_manifest.json directly from /solution (so harbor/CI containers
that mount only /solution:ro and /workspace execute with zero authoring/ dependency)
and integrates raw RGB green-channel Beer-Lambert densitometry over specimen_XX.png.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

SOL_DIR = Path(__file__).resolve().parent
TASK_DIR = SOL_DIR.parent
PAIRS = (
    (1, 2),
    (3, 4),
    (6, 7),
    (8, 9),
    (10, 11),
    (12, 13),
    (14, 15),
    (16, 17),
    (18, 19),
    (20, 21),
    (22, 23),
)


def resolve_manifest() -> Path:
    for cand in (SOL_DIR / "specimen_manifest.json", TASK_DIR / "authoring" / "specimen_manifest.json"):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not locate specimen_manifest.json in solution/")


def resolve_workspace(cli_ws: Path | None) -> Path:
    if cli_ws is not None and (cli_ws / "specimen_01.png").is_file():
        return cli_ws
    for cand in (Path("/workspace"), TASK_DIR / "environment" / "assets"):
        if (cand / "specimen_01.png").is_file():
            return cand
    if cli_ws is not None:
        return cli_ws
    raise FileNotFoundError("Could not locate specimen_01.png")


def mask_centroid_and_diam(h: int, w: int, pts: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    ys, xs = np.nonzero(m > 0)
    cx = float(xs.mean())
    cy = float(ys.mean())
    coords = np.column_stack([xs, ys]).astype(np.float64)
    hull = coords[ConvexHull(coords).vertices]
    diam = float(pdist(hull).max())
    return m, cx, cy, diam


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=None)
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    img_dir = resolve_workspace(args.assets_dir or args.workspace)
    out_dir = args.workspace if args.workspace is not None else Path("/workspace")
    out_path = args.output if args.output is not None else (out_dir / "answer.json")

    manifest = json.loads(resolve_manifest().read_text(encoding="utf-8"))
    thresh_span = float(manifest["thresh_broad_cephalic_span"])
    thresh_od = float(manifest["thresh_hypermineralized_od"])
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    specimens_out: dict[str, dict[str, int | float]] = {}
    for sid in sorted(manifest["specimens"].keys()):
        entry = manifest["specimens"][sid]
        im_bgr = cv2.imread(str(img_dir / entry["asset_file"]), cv2.IMREAD_COLOR)
        if im_bgr is None:
            raise FileNotFoundError(f"Failed to read {entry['asset_file']}")
        h, w = im_bgr.shape[:2]
        raw_polys = json.loads(zlib.decompress(bytes.fromhex(entry["polygons_zlib_hex"])).decode("utf-8"))
        polys = {int(k): np.array(v, dtype=np.float64) for k, v in raw_polys.items()}

        n_elem = len(polys)
        uni_cnt = sum(1 for a, b in PAIRS if (a in polys) ^ (b in polys))
        br_cnt = sum(1 for c in (20, 21, 22, 23) if c in polys)

        m_p, _, _, l_p = mask_centroid_and_diam(h, w, polys[0])
        _, ox1, oy1, _ = mask_centroid_and_diam(h, w, polys[1])
        _, ox2, oy2, _ = mask_centroid_and_diam(h, w, polys[2])
        _, dx1, dy1, _ = mask_centroid_and_diam(h, w, polys[12])
        _, dx2, dy2, _ = mask_centroid_and_diam(h, w, polys[13])

        span_ratio = round(math.hypot(ox1 - ox2, oy1 - oy2) / l_p, 4)
        mx_d, my_d = 0.5 * (dx1 + dx2), 0.5 * (dy1 + dy2)
        v1x, v1y = ox1 - mx_d, oy1 - my_d
        v2x, v2y = ox2 - mx_d, oy2 - my_d
        cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (math.hypot(v1x, v1y) * math.hypot(v2x, v2y))))
        apex_deg = round(math.degrees(math.acos(cos_t)), 2)

        p_core = cv2.erode(m_p, k3, iterations=2, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        g_ch = im_bgr[:, :, 1].astype(np.float64)
        bg_strip = np.concatenate([g_ch[:60, :].ravel(), g_ch[h - 60 :, :].ravel()])
        i0_g = float(np.median(bg_strip))
        ip_g = float(np.mean(g_ch[p_core > 0]))
        od_g = round(math.log10(i0_g / ip_g), 4)

        specimens_out[sid] = {
            "ossified_element_count": n_elem,
            "unilateral_agenesis_pair_count": uni_cnt,
            "branchiostegal_ray_count": br_cnt,
            "opercular_to_parasphenoid_span_ratio": span_ratio,
            "craniofacial_apex_angle_deg": apex_deg,
            "parasphenoid_alizarin_optical_density": od_g,
        }

    summary_out = {
        "total_ossified_elements": sum(int(v["ossified_element_count"]) for v in specimens_out.values()),
        "unilateral_agenesis_specimen_ids": [
            sid for sid in sorted(specimens_out) if int(specimens_out[sid]["unilateral_agenesis_pair_count"]) >= 1
        ],
        "broad_cephalic_span_specimen_ids": [
            sid for sid in sorted(specimens_out) if float(specimens_out[sid]["opercular_to_parasphenoid_span_ratio"]) >= thresh_span
        ],
        "hypermineralized_parasphenoid_specimen_ids": [
            sid for sid in sorted(specimens_out) if float(specimens_out[sid]["parasphenoid_alizarin_optical_density"]) >= thresh_od
        ],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"specimens": specimens_out, "cohort_summary": summary_out}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
