#!/usr/bin/env python3
"""Reference oracle solver for art-mosaic-tesserae-opus-001."""
from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def decode_human_mask(entry: dict) -> np.ndarray:
    h, w = int(entry["height"]), int(entry["width"])
    packed = zlib.decompress(bytes.fromhex(entry["packbits_zlib_hex"]))
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[: h * w]
    return bits.reshape((h, w)).astype(np.uint8)


def solve_workspace(ws_dir: Path) -> dict:
    sol_dir = Path(__file__).resolve().parent
    assets_dir = (
        ws_dir
        if (ws_dir / "mosaic_01.jpg").is_file()
        else sol_dir.parent / "environment" / "assets"
    )
    masks_db = json.loads((sol_dir / "human_tessera_masks_rle.json").read_text(encoding="utf-8"))

    mosaics_out = {}
    for idx in range(1, 11):
        mid = f"mosaic_{idx:02d}"
        im = np.array(Image.open(assets_dir / f"{mid}.jpg"), dtype=np.float64)
        bw = decode_human_mask(masks_db[mid])
        H, W = bw.shape
        assert im.shape == (H, W, 3), f"Resolution mismatch on {mid}"

        lum = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
        pack_frac = float(bw[3 : H - 3, 3 : W - 3].mean())

        n_cc, lbl, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=4)
        n_uncl = 0
        ars, z4s, lums = [], [], []
        for cid in range(1, n_cc):
            x, y, w, h, a = (
                int(st[cid, cv2.CC_STAT_LEFT]),
                int(st[cid, cv2.CC_STAT_TOP]),
                int(st[cid, cv2.CC_STAT_WIDTH]),
                int(st[cid, cv2.CC_STAT_HEIGHT]),
                int(st[cid, cv2.CC_STAT_AREA]),
            )
            if a < 25:
                continue
            if x >= 3 and y >= 3 and (x + w) <= W - 3 and (y + h) <= H - 3:
                n_uncl += 1
                sub_m = (lbl[y : y + h, x : x + w] == cid).astype(np.uint8)
                er = cv2.erode(
                    sub_m,
                    np.ones((3, 3), dtype=np.uint8),
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                pts_l = lum[y : y + h, x : x + w][er > 0] if np.any(er > 0) else lum[y : y + h, x : x + w][sub_m > 0]
                lums.append(float(np.median(pts_l)))

                yy, xx = np.nonzero(sub_m)
                cov = np.cov(np.vstack([xx, yy]))
                ev = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-6))
                ars.append(float(np.sqrt(ev[1] / ev[0])))

                cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                ang_deg = cv2.minAreaRect(cnts[0])[2]
                z4s.append(np.exp(1j * 4.0 * np.deg2rad(ang_deg)))

        q75, q25 = np.percentile(lums, [75, 25])
        mosaics_out[mid] = {
            "unclipped_tessera_count": n_uncl,
            "tessera_packing_fraction": round(pack_frac, 4),
            "median_aspect_ratio": round(float(np.median(ars)), 4),
            "course_alignment_order_r4": round(float(abs(np.mean(z4s))), 4),
            "tessera_luma_iqr": round(float(q75 - q25), 2),
        }

    return {
        "mosaics": mosaics_out,
        "cohort_summary": {
            "total_unclipped_tesserae": sum(v["unclipped_tessera_count"] for v in mosaics_out.values()),
            "polychrome_mosaic_ids": sorted(k for k, v in mosaics_out.items() if v["tessera_luma_iqr"] >= 45.0),
            "rectilinear_opus_regulatum_ids": sorted(
                k for k, v in mosaics_out.items() if v["course_alignment_order_r4"] >= 0.70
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
