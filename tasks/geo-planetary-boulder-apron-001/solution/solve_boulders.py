#!/usr/bin/env python3
"""Reference raster oracle solver for geo-planetary-boulder-apron-001."""
from __future__ import annotations

import argparse
import json
import math
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_site_polygons(entry: dict) -> tuple[int, int, list[np.ndarray]]:
    w, h = int(entry["width"]), int(entry["height"])
    raw = zlib.decompress(bytes.fromhex(entry["polygons_zlib_hex"])).decode("utf-8")
    polys = [np.array(pts, dtype=np.float64) for pts in json.loads(raw)]
    return h, w, polys


def solve_workspace(ws_dir: Path) -> dict:
    sol_dir = Path(__file__).resolve().parent
    assets_dir = (
        ws_dir
        if (ws_dir / "site_01.png").is_file()
        else sol_dir.parent / "environment" / "assets"
    )
    manifest = json.loads((sol_dir / "human_boulder_polygons_manifest.json").read_text(encoding="utf-8"))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    sites_out = {}
    for idx in range(1, 11):
        sid = f"site_{idx:02d}"
        im_pil = Image.open(assets_dir / f"{sid}.png").convert("L")
        arr = np.array(im_pil, dtype=np.float64)
        H, W, polys = load_site_polygons(manifest[sid])
        assert arr.shape == (H, W) == (500, 500), f"Unexpected shape on {sid}: {arr.shape}"

        all_mask = np.zeros((H, W), dtype=np.uint8)
        graded_masks: list[tuple[np.ndarray, int]] = []
        for pts in polys:
            if len(pts) < 3:
                continue
            m = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
            apx = int(m.sum())
            if apx == 0:
                continue
            all_mask = np.maximum(all_mask, m)
            clipped = (m[:2, :].sum() + m[-2:, :].sum() + m[:, :2].sum() + m[:, -2:].sum()) > 0
            if not clipped and apx >= 30:
                graded_masks.append((m, apx))

        n_int = len(graded_masks)
        int_union = np.zeros((H, W), dtype=np.uint8)
        areas = np.empty(n_int, dtype=np.float64)
        cents = np.empty((n_int, 2), dtype=np.float64)
        dipoles = np.empty(n_int, dtype=np.float64)

        for i, (m, apx) in enumerate(graded_masks):
            int_union = np.maximum(int_union, m)
            areas[i] = float(apx)
            ys, xs = np.nonzero(m)
            cents[i, 0] = float(xs.mean())
            cents[i, 1] = float(ys.mean())

            dil = cv2.dilate(m, ker, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            ring = (dil == 1) & (all_mask == 0)
            ring_vals = arr[ring] if int(ring.sum()) >= 3 else arr[(dil == 1) & (m == 0)]
            dipoles[i] = float(np.percentile(arr[m == 1], 75) - np.percentile(ring_vals, 25))

        diams = 2.0 * np.sqrt(areas / math.pi)
        q75_d, q25_d = np.percentile(diams, [75, 25])
        dmat = np.sqrt(np.sum((cents[:, None, :] - cents[None, :, :]) ** 2, axis=-1))
        np.fill_diagonal(dmat, np.inf)
        r_obs = float(np.mean(np.min(dmat, axis=1)))
        r_exp = 0.5 / math.sqrt(n_int / 250000.0)

        sites_out[sid] = {
            "boulder_count": n_int,
            "areal_packing_fraction": round(float(int_union.sum() / 250000.0), 4),
            "eq_diam_iqr_px": round(float(q75_d - q25_d), 2),
            "clark_evans_r": round(float(r_obs / r_exp), 3),
            "rim_shadow_dipole_8bit": round(float(np.mean(dipoles)), 2),
        }

    return {
        "sites": sites_out,
        "cohort_summary": {
            "total_interior_boulders": sum(v["boulder_count"] for v in sites_out.values()),
            "high_packing_site_ids": sorted(
                k for k, v in sites_out.items() if v["areal_packing_fraction"] >= 0.1540
            ),
            "coarse_sfd_tail_site_ids": sorted(
                k for k, v in sites_out.items() if v["eq_diam_iqr_px"] >= 7.20
            ),
            "high_relief_dipole_site_ids": sorted(
                k for k, v in sites_out.items() if v["rim_shadow_dipole_8bit"] >= 48.50
            ),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, default=Path("/workspace"))
    args = ap.parse_args()
    ans = solve_workspace(args.workspace)
    args.workspace.mkdir(parents=True, exist_ok=True)
    (args.workspace / "answer.json").write_text(json.dumps(ans, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
