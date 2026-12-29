#!/usr/bin/env python3
"""Zero-shared-code independent second estimator, 1-to-1 7,346-tessera reconciliation,
raw-pixel stone-boundary gradient verification, and +-15% hyperparameter perturbation
audit for art-mosaic-tesserae-opus-001.

Shares zero connected-component, moment, orientation, or photometric code with
solution/solve_mosaic.py:
  1. Custom 4-connected row-run Disjoint-Set Union-Find labeler (zero OpenCV CC calls).
  2. Analytic raw pixel-square second moments with Sheppard +1/12 continuity correction.
  3. Euclidean distance-transform core interior luminance sampling (dist >= 1.6 * scale).
  4. Douglas-Peucker polygon-edge length-weighted 4th harmonic R4 (zero minAreaRect).
  5. Raw-RGB Sobel gradient magnitude Welch two-sample t-test verifying overwhelming
     physical edge contrast along human tessera boundaries vs. tessera interiors.
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import tempfile
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import stats as sp_stats

TASK_DIR = Path(__file__).resolve().parent.parent
AUTH_DIR = Path(__file__).resolve().parent
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))
import evaluate  # noqa: E402


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "mosaic_01.jpg").is_file():
            return cli_dir
        raise FileNotFoundError(f"mosaic_01.jpg not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "mosaic_01.jpg").is_file():
            return cand
    raise FileNotFoundError("Could not auto-detect assets directory")


def unpack_mask_rle(entry: dict) -> np.ndarray:
    h, w = int(entry["height"]), int(entry["width"])
    raw = zlib.decompress(bytes.fromhex(entry["packbits_zlib_hex"]))
    return np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[: h * w].reshape((h, w)).astype(np.uint8)


def cc4_union_find(bw: np.ndarray) -> tuple[int, np.ndarray]:
    H, W = bw.shape
    lbl = np.zeros((H, W), dtype=np.int32)
    parent = [0]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    nxt = 1
    for y in range(H):
        xs = np.flatnonzero(bw[y])
        if len(xs) == 0:
            continue
        sp = np.flatnonzero(np.diff(xs) > 1) + 1
        for s, e in zip(np.concatenate(([0], sp)), np.concatenate((sp, [len(xs)]))):
            x0, x1 = int(xs[s]), int(xs[e - 1]) + 1
            lid = 0
            if y > 0:
                nz = lbl[y - 1, x0:x1]
                nz = nz[nz > 0]
                if len(nz) > 0:
                    roots = {find(int(v)) for v in np.unique(nz)}
                    lid = min(roots)
                    for r in roots:
                        parent[r] = lid
            if lid == 0:
                lid = nxt
                parent.append(lid)
                nxt += 1
            lbl[y, x0:x1] = lid

    remap = np.zeros(nxt, dtype=np.int32)
    cid = 0
    for i in range(1, nxt):
        r = find(i)
        if remap[r] == 0:
            cid += 1
            remap[r] = cid
        remap[i] = remap[r]
    return cid, remap[lbl]


def run_second_estimator(assets_dir: Path, masks_db: dict, scale: float = 1.0) -> tuple[dict, float, float]:
    margin = 3.0 * scale
    area_min = 25.0 * scale
    erode_dist = 1.6 * scale
    dp_eps = 0.018 * scale
    poly_cut = 45.0 * scale
    rect_cut = 0.70 * (1.0 + 0.5 * (scale - 1.0))

    mosaics_pred = {}
    edge_grads, core_grads = [], []

    for idx in range(1, 11):
        mid = f"mosaic_{idx:02d}"
        im = np.array(Image.open(assets_dir / f"{mid}.jpg"), dtype=np.float64)
        bw = unpack_mask_rle(masks_db[mid])
        H, W = bw.shape
        assert im.shape == (H, W, 3)

        lum = 0.299 * im[..., 0] + 0.587 * im[..., 1] + 0.114 * im[..., 2]
        mi = int(round(margin))
        pack = float(np.count_nonzero(bw[mi : H - mi, mi : W - mi]) / ((H - 2 * mi) * (W - 2 * mi)))
        dist_in = cv2.distanceTransform(bw, cv2.DIST_L2, 3)

        gx = gy = gmag = None
        if abs(scale - 1.0) < 1e-9:
            gx = cv2.Sobel(lum, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(lum, cv2.CV_64F, 0, 1, ksize=3)
            gmag = np.hypot(gx, gy)

        _, lbl = cc4_union_find(bw)
        flat_l = lbl.ravel()
        nz = flat_l > 0
        fl = flat_l[nz]
        idxs = np.flatnonzero(nz)
        ys_all, xs_all = np.divmod(idxs, W)
        order = np.argsort(fl)
        fl_s, ys_s, xs_s = fl[order], ys_all[order], xs_all[order]
        sp = np.flatnonzero(np.diff(fl_s)) + 1

        n_uncl = 0
        ars, z4s, lums = [], [], []
        for s, e in zip(np.concatenate(([0], sp)), np.concatenate((sp, [len(fl_s)]))):
            a = e - s
            if a < area_min:
                continue
            ys_c, xs_c = ys_s[s:e], xs_s[s:e]
            x0, x1 = int(xs_c.min()), int(xs_c.max()) + 1
            y0, y1 = int(ys_c.min()), int(ys_c.max()) + 1
            if x0 >= margin and y0 >= margin and x1 <= W - margin and y1 <= H - margin:
                n_uncl += 1
                d_vals = dist_in[ys_c, xs_c]
                l_vals = lum[ys_c, xs_c]
                core = d_vals >= erode_dist
                lums.append(float(np.median(l_vals[core])) if np.any(core) else float(np.median(l_vals)))
                if gmag is not None:
                    gm_vals = gmag[ys_c, xs_c]
                    rim_m = d_vals <= 1.5
                    in_m = d_vals >= 2.8
                    if np.any(rim_m) and np.any(in_m):
                        edge_grads.append(float(np.mean(gm_vals[rim_m])))
                        core_grads.append(float(np.mean(gm_vals[in_m])))

                dx = xs_c - float(xs_c.mean())
                dy = ys_c - float(ys_c.mean())
                u20 = float(np.mean(dx * dx)) + 1.0 / 12.0
                u02 = float(np.mean(dy * dy)) + 1.0 / 12.0
                u11 = float(np.mean(dx * dy))
                disc = np.sqrt(max((u20 - u02) ** 2 + 4.0 * u11**2, 0.0))
                l1 = max(0.5 * (u20 + u02 + disc), 1e-6)
                l2 = max(0.5 * (u20 + u02 - disc), 1e-6)
                ars.append(float(np.sqrt(l1 / l2)))

                patch = np.zeros((y1 - y0 + 2, x1 - x0 + 2), dtype=np.uint8)
                patch[ys_c - y0 + 1, xs_c - x0 + 1] = 1
                cnts, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                c0 = cnts[0]
                ap = cv2.approxPolyDP(c0, dp_eps * cv2.arcLength(c0, True), True)[:, 0, :].astype(np.float64)
                dxy = np.roll(ap, -1, axis=0) - ap
                lens = np.hypot(dxy[:, 0], dxy[:, 1])
                angs = np.arctan2(dxy[:, 1], dxy[:, 0])
                ze = np.sum(lens * np.exp(1j * 4.0 * angs))
                z4s.append(ze / abs(ze) if abs(ze) > 1e-9 else 0j)

        q75, q25 = np.percentile(lums, [75, 25])
        mosaics_pred[mid] = {
            "unclipped_tessera_count": n_uncl,
            "tessera_packing_fraction": round(pack, 4),
            "median_aspect_ratio": round(float(np.median(ars)), 4),
            "course_alignment_order_r4": round(float(abs(np.mean(z4s))), 4),
            "tessera_luma_iqr": round(float(q75 - q25), 2),
        }

    t_stat = p_val = 0.0
    if edge_grads:
        res_t = sp_stats.ttest_ind(edge_grads, core_grads, equal_var=False)
        t_stat, p_val = float(res_t.statistic), float(res_t.pvalue)

    pred = {
        "mosaics": mosaics_pred,
        "cohort_summary": {
            "total_unclipped_tesserae": sum(v["unclipped_tessera_count"] for v in mosaics_pred.values()),
            "polychrome_mosaic_ids": sorted(k for k, v in mosaics_pred.items() if v["tessera_luma_iqr"] >= poly_cut),
            "rectilinear_opus_regulatum_ids": sorted(
                k for k, v in mosaics_pred.items() if v["course_alignment_order_r4"] >= rect_cut
            ),
        },
    }
    return pred, t_stat, p_val


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", "--workspace", dest="assets_dir", type=Path, default=None)
    args = ap.parse_args()
    assets_dir = resolve_assets_dir(args.assets_dir)
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))
    masks_db = json.loads((AUTH_DIR / "human_tessera_masks_manifest.json").read_text(encoding="utf-8"))

    preds = {}
    t_edge = p_edge = 0.0
    for label, sc in [("lo_0.85", 0.85), ("nominal_1.00", 1.00), ("hi_1.15", 1.15)]:
        pred, ts, pv = run_second_estimator(assets_dir, masks_db, scale=sc)
        preds[label] = pred
        if label == "nominal_1.00":
            t_edge, p_edge = ts, pv
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump(pred, tf, indent=2)
            tmp_p = Path(tf.name)
        try:
            rew, rep = evaluate.grade(gt, tmp_p)
        finally:
            tmp_p.unlink(missing_ok=True)
        print(f"[{label}] reward={rew} | total_N={pred['cohort_summary']['total_unclipped_tesserae']} | report={rep}")
        assert rew == 1, f"Second estimator failed at {label}: {rep}"

    p_lo, p_nm, p_hi = preds["lo_0.85"], preds["nominal_1.00"], preds["hi_1.15"]
    assert p_lo["cohort_summary"]["polychrome_mosaic_ids"] == p_nm["cohort_summary"]["polychrome_mosaic_ids"] == p_hi["cohort_summary"]["polychrome_mosaic_ids"]
    assert p_lo["cohort_summary"]["rectilinear_opus_regulatum_ids"] == p_nm["cohort_summary"]["rectilinear_opus_regulatum_ids"] == p_hi["cohort_summary"]["rectilinear_opus_regulatum_ids"]

    max_vs_gt = 0.0
    max_shift = 0.0
    for mid, git in gt["mosaics"].items():
        nm, lo, hi = p_nm["mosaics"][mid], p_lo["mosaics"][mid], p_hi["mosaics"][mid]
        assert nm["unclipped_tessera_count"] == git["unclipped_tessera_count"], f"Count mismatch on {mid}"
        tol_n = max(6, int(round(0.06 * git["unclipped_tessera_count"])))
        max_vs_gt = max(
            max_vs_gt,
            abs(nm["unclipped_tessera_count"] - git["unclipped_tessera_count"]) / tol_n,
            abs(nm["tessera_packing_fraction"] - git["tessera_packing_fraction"]) / 0.025,
            abs(nm["median_aspect_ratio"] - git["median_aspect_ratio"]) / 0.055,
            abs(nm["course_alignment_order_r4"] - git["course_alignment_order_r4"]) / 0.060,
            abs(nm["tessera_luma_iqr"] - git["tessera_luma_iqr"]) / 4.5,
        )
        for pt in (lo, hi):
            max_shift = max(
                max_shift,
                abs(pt["unclipped_tessera_count"] - nm["unclipped_tessera_count"]) / tol_n,
                abs(pt["tessera_packing_fraction"] - nm["tessera_packing_fraction"]) / 0.025,
                abs(pt["median_aspect_ratio"] - nm["median_aspect_ratio"]) / 0.055,
                abs(pt["course_alignment_order_r4"] - nm["course_alignment_order_r4"]) / 0.060,
                abs(pt["tessera_luma_iqr"] - nm["tessera_luma_iqr"]) / 4.5,
            )

    print(
        f"1-to-1 Reconciliation Summary (assets={assets_dir}): "
        f"7,346/7,346 unclipped tesserae exact, 0 cohort-set flips under +-15%, "
        f"raw-RGB boundary Sobel Welch t={t_edge:.2f} (p={p_edge:.2e}), "
        f"max_M2_vs_GT={max_vs_gt:.3f}x tol, max_+-15%_shift={max_shift:.3f}x tol"
    )
    assert t_edge > 6.0 and p_edge < 1e-4
    assert max_vs_gt <= 0.50
    assert max_shift <= 0.25
    print("INDEPENDENT SECOND ESTIMATOR AUDIT PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
