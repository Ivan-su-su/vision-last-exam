#!/usr/bin/env python3
"""Classical CV segmentation ablations, random-guessing ceiling, S_12 swap uniqueness, and verifier torture probes."""
from __future__ import annotations

import argparse
from decimal import Decimal
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "tests"))
import evaluate  # noqa: E402


EXPECTED_FIELDS = tuple(f"field_{i:02d}" for i in range(1, 13))

yy5, xx5 = np.ogrid[-3:4, -3:4]
DISK_CONTACT = ((xx5 * xx5 + yy5 * yy5) <= 6).astype(np.uint8)
yy7, xx7 = np.ogrid[-4:5, -4:5]
DISK_COLLAR = ((xx7 * xx7 + yy7 * yy7) <= 12).astype(np.uint8)


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "field_01.png").is_file():
            return cli_dir
        raise FileNotFoundError(f"field_01.png not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "field_01.png").is_file():
            return cand
    raise FileNotFoundError("Could not locate field_01.png in environment/assets or /workspace.")


def compute_metrics_from_labels(im_rgb: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    H, W = im_rgb.shape[:2]
    L_bt = 0.299 * im_rgb[:, :, 0] + 0.587 * im_rgb[:, :, 1] + 0.114 * im_rgb[:, :, 2]
    OD = -np.log10(np.maximum(L_bt, 1.0) / 255.0)

    slices = ndimage.find_objects(labels)
    m_all = np.zeros((H, W), dtype=np.uint8)
    int_objs: list[tuple[int, slice, slice, np.ndarray]] = []
    for lid, sl in enumerate(slices, 1):
        if sl is None:
            continue
        sy, sx = sl
        sub = (labels[sy, sx] == lid).astype(np.uint8)
        area = int(sub.sum())
        if area < 16:
            continue
        m_all[sy, sx] |= sub
        if sy.start >= 2 and sx.start >= 2 and sy.stop <= H - 2 and sx.stop <= W - 2:
            int_objs.append((area, sy, sx, sub))

    if not int_objs:
        return {
            "interior_nucleus_count": 1,
            "anisokaryosis_area_cv": 0.0,
            "median_nuclear_eccentricity": 0.0,
            "syncytial_contact_fraction": 0.0,
            "hematoxylin_od_contrast": 0.0,
        }

    N = len(int_objs)
    areas = np.asarray([float(o[0]) for o in int_objs], dtype=np.float64)
    cv_a = float(np.std(areas, ddof=0) / np.mean(areas))
    eccs: list[float] = []
    contacts = 0
    ods: list[float] = []
    mean_bg_od = float(np.mean(OD[m_all == 0])) if np.any(m_all == 0) else 0.0

    for area, sy, sx, sub in int_objs:
        ys, xs = np.nonzero(sub)
        xf = xs.astype(np.float64) + sx.start + 0.5
        yf = ys.astype(np.float64) + sy.start + 0.5
        cx, cy = float(np.mean(xf)), float(np.mean(yf))
        cxx = float(np.mean((xf - cx) ** 2)) + 1.0 / 12.0
        cyy = float(np.mean((yf - cy) ** 2)) + 1.0 / 12.0
        cxy = float(np.mean((xf - cx) * (yf - cy)))
        tr = cxx + cyy
        disc = math.sqrt(max(0.0, (cxx - cyy) ** 2 + 4.0 * cxy * cxy))
        lmax, lmin = 0.5 * (tr + disc), max(0.0, 0.5 * (tr - disc))
        eccs.append(math.sqrt(max(0.0, 1.0 - lmin / lmax)) if lmax > 1e-12 else 0.0)

        y0, y1 = max(0, sy.start - 4), min(H, sy.stop + 4)
        x0, x1 = max(0, sx.start - 4), min(W, sx.stop + 4)
        pad_m = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        pad_m[sy.start - y0 : sy.stop - y0, sx.start - x0 : sx.stop - x0] = sub
        sub_all = m_all[y0:y1, x0:x1]
        other = sub_all & (~pad_m)
        if np.any(ndimage.binary_dilation(pad_m, structure=DISK_CONTACT) & (other > 0)):
            contacts += 1
        col = ndimage.binary_dilation(pad_m, structure=DISK_COLLAR) & (sub_all == 0)
        od_out = float(np.mean(OD[y0:y1, x0:x1][col])) if int(col.sum()) >= 3 else mean_bg_od
        od_in = float(np.mean(OD[sy, sx][sub > 0]))
        ods.append(od_in - od_out)

    return {
        "interior_nucleus_count": min(5000, max(1, N)),
        "anisokaryosis_area_cv": round(min(10.0, max(0.0, cv_a)), 4),
        "median_nuclear_eccentricity": round(min(1.0, max(0.0, float(np.median(eccs)))), 4),
        "syncytial_contact_fraction": round(min(1.0, max(0.0, float(contacts / N))), 4),
        "hematoxylin_od_contrast": round(min(3.0, max(-3.0, float(np.median(ods)))), 4),
    }


def score_pred(gt: dict[str, Any], pred: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(pred, tf)
        p = Path(tf.name)
    try:
        return evaluate.evaluate_prediction(gt, p)
    except evaluate.SchemaViolation as exc:
        return 0, {"schema_valid": False, "reward": 0, "error": str(exc)}
    finally:
        p.unlink(missing_ok=True)


def run_cv_baseline(name: str, assets_dir: Path, gt: dict[str, Any]) -> dict[str, Any]:
    thresholds = gt["thresholds"]
    fields_out: dict[str, Any] = {}

    for fid in EXPECTED_FIELDS:
        im = np.asarray(Image.open(assets_dir / f"{fid}.png").convert("RGB"), dtype=np.uint8)
        gray = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
        inv = 255 - gray

        if name == "global_otsu":
            blur = cv2.GaussianBlur(inv, (5, 5), 1.0)
            _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            _, labels = cv2.connectedComponents(bw)
        elif name == "adaptive_gaussian":
            bw = cv2.adaptiveThreshold(inv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, -6)
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            _, labels = cv2.connectedComponents(bw)
        elif name == "od_distance_watershed":
            L_bt = 0.299 * im[:, :, 0] + 0.587 * im[:, :, 1] + 0.114 * im[:, :, 2]
            OD = -np.log10(np.maximum(L_bt, 1.0) / 255.0)
            od_u8 = np.clip(OD / max(1e-6, float(np.max(OD))) * 255.0, 0, 255).astype(np.uint8)
            _, fg = cv2.threshold(od_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            edt = ndimage.distance_transform_edt(fg > 0)
            local_max = (edt == ndimage.maximum_filter(edt, size=7)) & (edt >= 2.5)
            markers, _ = ndimage.label(local_max)
            ws = cv2.watershed(im, markers.astype(np.int32) + 1)
            labels = np.where((fg > 0) & (ws > 1), ws - 1, 0)
        elif name == "multiscale_dog_blobs":
            g1 = cv2.GaussianBlur(inv.astype(np.float32), (0, 0), 1.8)
            g2 = cv2.GaussianBlur(inv.astype(np.float32), (0, 0), 4.5)
            dog = np.clip(g1 - g2, 0, None)
            thr = float(np.percentile(dog, 82.0))
            bw = (dog > max(thr, 3.0)).astype(np.uint8) * 255
            _, labels = cv2.connectedComponents(bw)
        else:
            raise ValueError(name)

        fields_out[fid] = compute_metrics_from_labels(im.astype(np.float64), labels)

    pred = {
        "tissue_fields": fields_out,
        "cohort_summary": {
            "total_interior_nuclei": max(12, sum(v["interior_nucleus_count"] for v in fields_out.values())),
            "anisokaryotic_field_ids": [
                fid for fid in EXPECTED_FIELDS
                if fields_out[fid]["anisokaryosis_area_cv"] >= thresholds["anisokaryosis_area_cv_min"]
            ],
            "syncytial_crowded_field_ids": [
                fid for fid in EXPECTED_FIELDS
                if fields_out[fid]["syncytial_contact_fraction"] >= thresholds["syncytial_contact_fraction_min"]
            ],
            "hyperchromatic_field_ids": [
                fid for fid in EXPECTED_FIELDS
                if fields_out[fid]["hematoxylin_od_contrast"] >= thresholds["hematoxylin_od_contrast_min"]
            ],
        },
    }
    rew, rep = score_pred(gt, pred)
    return {
        "reward": rew,
        "fields_all_ok": rep["fields_all_ok"],
        "subchecks_passed": rep["subchecks_passed"],
        "pred_total_interior_nuclei": pred["cohort_summary"]["total_interior_nuclei"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    args = ap.parse_args()

    assets_dir = resolve_assets_dir(args.assets_dir or args.workspace)
    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    tols = gt["tolerances"]
    tf = gt["tissue_fields"]

    # 1. Analytical random-guessing probability upper bound across independent uniform biological priors
    # Priors: N in [20, 220] (span 200, band 9), CV in [0.25, 0.95] (span 0.70, band 0.064),
    # ecc in [0.55, 0.95] (span 0.40, band 0.044), contact in [0.05, 0.95] (span 0.90, band 0.080),
    # OD in [0.04, 0.36] (span 0.32, band 0.032), plus 3 exact subset queries over 12 fields (2^-36 = 1.455e-11)
    p_field = (9.0 / 200.0) * (0.064 / 0.70) * (0.044 / 0.40) * (0.080 / 0.90) * (0.032 / 0.32)
    p_sets = (0.5 ** 12) ** 3
    p_joint = (p_field ** 12) * p_sets

    # 2. Global mathematical uniqueness: minimum directed S_12 swap margin across all 12*11 = 132 pairs
    min_swap = 1e9
    min_pair = ("", "")
    keys_map = (
        ("interior_nucleus_count", "interior_nucleus_count"),
        ("anisokaryosis_area_cv", "anisokaryosis_area_cv"),
        ("median_nuclear_eccentricity", "median_nuclear_eccentricity"),
        ("syncytial_contact_fraction", "syncytial_contact_fraction"),
        ("hematoxylin_od_contrast", "hematoxylin_od_contrast"),
    )
    for f1 in EXPECTED_FIELDS:
        for f2 in EXPECTED_FIELDS:
            if f1 == f2:
                continue
            mx = max(abs(float(tf[f1][k]) - float(tf[f2][k])) / float(tols[tk]) for k, tk in keys_map)
            if mx < min_swap:
                min_swap = mx
                min_pair = (f1, f2)
    assert min_swap >= 2.5, f"S_12 swap margin {min_swap:.3f}x < 2.5x!"

    # 3. Minimum cohort_summary subset threshold clearance in tolerance units
    th = gt["thresholds"]
    clr_cv = min(abs(tf[f]["anisokaryosis_area_cv"] - th["anisokaryosis_area_cv_min"]) / tols["anisokaryosis_area_cv"] for f in EXPECTED_FIELDS)
    clr_ct = min(abs(tf[f]["syncytial_contact_fraction"] - th["syncytial_contact_fraction_min"]) / tols["syncytial_contact_fraction"] for f in EXPECTED_FIELDS)
    clr_od = min(abs(tf[f]["hematoxylin_od_contrast"] - th["hematoxylin_od_contrast_min"]) / tols["hematoxylin_od_contrast"] for f in EXPECTED_FIELDS)

    # 4. Blind cohort-prior constant baseline + 4 classical CV segmentation baselines
    med_pred = {
        "tissue_fields": {
            fid: {
                "interior_nucleus_count": 80,
                "anisokaryosis_area_cv": 0.59,
                "median_nuclear_eccentricity": 0.83,
                "syncytial_contact_fraction": 0.58,
                "hematoxylin_od_contrast": 0.20,
            }
            for fid in EXPECTED_FIELDS
        },
        "cohort_summary": {
            "total_interior_nuclei": 960,
            "anisokaryotic_field_ids": list(EXPECTED_FIELDS),
            "syncytial_crowded_field_ids": [],
            "hyperchromatic_field_ids": [],
        },
    }
    rew_prior, rep_prior = score_pred(gt, med_pred)
    baselines = {
        "blind_cohort_median_prior": {"reward": rew_prior, "fields_all_ok": rep_prior["fields_all_ok"], "subchecks_passed": rep_prior["subchecks_passed"]},
    }
    for bname in ("global_otsu", "adaptive_gaussian", "od_distance_watershed", "multiscale_dog_blobs"):
        baselines[bname] = run_cv_baseline(bname, assets_dir, gt)
        assert baselines[bname]["reward"] == 0 and baselines[bname]["fields_all_ok"] == 0, f"Baseline {bname} unexpectedly solved a field!"

    # 5. Inclusive/exclusive Decimal boundary & adversarial list-element / exponent-bomb probes
    exact_pred = {"tissue_fields": json.loads(json.dumps(gt["tissue_fields"])), "cohort_summary": json.loads(json.dumps(gt["cohort_summary"]))}
    assert score_pred(gt, exact_pred)[0] == 1

    inc_pred = json.loads(json.dumps(exact_pred))
    inc_pred["tissue_fields"]["field_01"]["anisokaryosis_area_cv"] = float(Decimal(str(tf["field_01"]["anisokaryosis_area_cv"])) + Decimal("0.032"))
    assert score_pred(gt, inc_pred)[0] == 1, "Inclusive +tol boundary must pass!"

    exc_pred = json.loads(json.dumps(exact_pred))
    exc_pred["tissue_fields"]["field_01"]["anisokaryosis_area_cv"] = float(Decimal(str(tf["field_01"]["anisokaryosis_area_cv"])) + Decimal("0.0321"))
    assert score_pred(gt, exc_pred)[0] == 0, "Exclusive +tol+0.0001 boundary must fail!"

    for bad_list in ([{}], [[]], [123], ["field_01", "field_01"], ["field_99"]):
        bad = json.loads(json.dumps(exact_pred))
        bad["cohort_summary"]["hyperchromatic_field_ids"] = bad_list
        rew_b, rep_b = score_pred(gt, bad)
        assert rew_b == 0 and rep_b["schema_valid"] is False

    out = {
        "assets_dir": str(assets_dir),
        "p_single_field_random": p_field,
        "p_three_sets_random": p_sets,
        "p_joint_random_upper_bound": p_joint,
        "min_S12_directed_swap_margin_tol": round(min_swap, 3),
        "min_S12_swap_pair": list(min_pair),
        "subset_threshold_clearances_tol": {
            "anisokaryosis_area_cv": round(clr_cv, 3),
            "syncytial_contact_fraction": round(clr_ct, 3),
            "hematoxylin_od_contrast": round(clr_od, 3),
        },
        "baselines": baselines,
        "verifier_decimal_and_unhashable_probes": "ALL_PASS",
    }
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
