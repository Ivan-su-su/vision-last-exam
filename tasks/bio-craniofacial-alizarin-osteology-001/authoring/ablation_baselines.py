#!/usr/bin/env python3
"""Classical CV, exhaustive 90-pair S_10 uniqueness, & adversarial ablation suite for bio-craniofacial-alizarin-osteology-001."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist

TASK_DIR = Path(__file__).resolve().parent.parent
TESTS_DIR = TASK_DIR / "tests"
SOLVE_SH = TASK_DIR / "solution" / "solve.sh"
sys.path.insert(0, str(TESTS_DIR))
import evaluate  # noqa: E402


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "specimen_01.png").is_file():
            return cli_dir
        raise FileNotFoundError(f"specimen_01.png not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "specimen_01.png").is_file():
            return cand
    raise FileNotFoundError("Could not auto-detect assets directory")


def grade_raw_text(gt: dict, raw_text: str) -> tuple[int, dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        tf.write(raw_text)
        p = Path(tf.name)
    try:
        return evaluate.grade(gt, p)
    finally:
        p.unlink(missing_ok=True)


def grade_dict(gt: dict, obj: dict) -> tuple[int, dict]:
    return grade_raw_text(gt, json.dumps(obj))


def summarize_from_specimens(specs: dict[str, dict]) -> dict:
    return {
        "total_ossified_elements": sum(int(v["ossified_element_count"]) for v in specs.values()),
        "unilateral_agenesis_specimen_ids": [
            s for s in sorted(specs) if int(specs[s]["unilateral_agenesis_pair_count"]) >= 1
        ],
        "broad_cephalic_span_specimen_ids": [
            s for s in sorted(specs) if float(specs[s]["opercular_to_parasphenoid_span_ratio"]) >= 1.178
        ],
        "hypermineralized_parasphenoid_specimen_ids": [
            s for s in sorted(specs) if float(specs[s]["parasphenoid_alizarin_optical_density"]) >= 0.283
        ],
    }


def analyze_binary_blobs(im_bgr: np.ndarray, bw: np.ndarray) -> dict[str, int | float]:
    h, w = im_bgr.shape[:2]
    g_ch = im_bgr[:, :, 1].astype(np.float64)
    bg_med = float(np.median(np.concatenate([g_ch[:60, :].ravel(), g_ch[h - 60 :, :].ravel()])))

    num_lbl, lbl, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    blobs = []
    for idx in range(1, num_lbl):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if 80 <= area <= 120000:
            blobs.append((area, idx, float(centroids[idx, 0]), float(centroids[idx, 1])))
    blobs.sort(reverse=True, key=lambda x: x[0])

    n_est = min(25, max(1, len(blobs)))
    mid_y = 0.5 * h
    upper = [b for b in blobs if b[3] < mid_y - 25.0]
    lower = [b for b in blobs if b[3] > mid_y + 25.0]
    uni_est = min(11, abs(len(upper) - len(lower)))
    br_est = min(4, sum(1 for b in blobs if 0.32 * w <= b[2] <= 0.56 * w and 35.0 <= abs(b[3] - mid_y) <= 210.0))

    mid_cands = [b for b in blobs if abs(b[3] - mid_y) < 130.0 and b[2] < 0.65 * w]
    p_blob = mid_cands[0] if mid_cands else (blobs[0] if blobs else None)
    if p_blob is not None:
        pm = (lbl == p_blob[1]).astype(np.uint8)
        ys, xs = np.nonzero(pm > 0)
        if len(xs) >= 4:
            pts = np.column_stack([xs, ys]).astype(np.float64)
            try:
                hull = pts[ConvexHull(pts).vertices]
                l_p = max(float(pdist(hull).max()), 50.0)
            except Exception:
                l_p = max(float(xs.max() - xs.min()), 50.0)
        else:
            l_p = 350.0
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        pc = cv2.erode(pm, k3, iterations=2)
        ip_g = float(np.mean(g_ch[pc > 0])) if pc.sum() > 5 else float(np.mean(g_ch[pm > 0]))
        od = round(max(0.01, min(4.5, math.log10(max(bg_med, 1.0) / max(ip_g, 1.0)))), 4)
    else:
        l_p = 380.0
        od = 0.25

    op_up = [b for b in upper if 0.35 * w <= b[2] <= 0.72 * w]
    op_lo = [b for b in lower if 0.35 * w <= b[2] <= 0.72 * w]
    c_op1 = (min(op_up, key=lambda b: b[3])[2], min(op_up, key=lambda b: b[3])[3]) if op_up else (820.0, 290.0)
    c_op2 = (max(op_lo, key=lambda b: b[3])[2], max(op_lo, key=lambda b: b[3])[3]) if op_lo else (820.0, 730.0)

    d_up = [b for b in upper if b[2] < 0.35 * w]
    d_lo = [b for b in lower if b[2] < 0.35 * w]
    c_d1 = (min(d_up, key=lambda b: b[2])[2], min(d_up, key=lambda b: b[2])[3]) if d_up else (250.0, 430.0)
    c_d2 = (min(d_lo, key=lambda b: b[2])[2], min(d_lo, key=lambda b: b[2])[3]) if d_lo else (250.0, 590.0)

    span = round(max(0.05, min(9.5, math.hypot(c_op1[0] - c_op2[0], c_op1[1] - c_op2[1]) / l_p)), 4)
    mx_d, my_d = 0.5 * (c_d1[0] + c_d2[0]), 0.5 * (c_d1[1] + c_d2[1])
    v1 = (c_op1[0] - mx_d, c_op1[1] - my_d)
    v2 = (c_op2[0] - mx_d, c_op2[1] - my_d)
    denom = max(1e-6, math.hypot(*v1) * math.hypot(*v2))
    ang = round(max(1.0, min(179.0, math.degrees(math.acos(max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / denom)))))), 2)
    return {
        "ossified_element_count": n_est,
        "unilateral_agenesis_pair_count": uni_est,
        "branchiostegal_ray_count": br_est,
        "opercular_to_parasphenoid_span_ratio": span,
        "craniofacial_apex_angle_deg": ang,
        "parasphenoid_alizarin_optical_density": od,
    }


def run_cv_baseline(assets_dir: Path, mode: str) -> dict:
    specs: dict[str, dict] = {}
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for sid in evaluate.EXPECTED_SPECIMENS:
        im = cv2.imread(str(assets_dir / f"{sid}.png"), cv2.IMREAD_COLOR)
        b, g, r = im[:, :, 0].astype(np.float32), im[:, :, 1].astype(np.float32), im[:, :, 2].astype(np.float32)
        if mode == "green_otsu":
            inv_g = np.clip(255.0 - g, 0, 255).astype(np.uint8)
            _, bw = cv2.threshold(cv2.GaussianBlur(inv_g, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k5)
        elif mode == "alizarin_rg_watershed":
            chrom = np.clip((r - g) * 2.4, 0, 255).astype(np.uint8)
            _, bw = cv2.threshold(chrom, 32, 255, cv2.THRESH_BINARY)
            dist = cv2.distanceTransform(bw, cv2.DIST_L2, 5)
            _, fg = cv2.threshold(dist, 0.28 * float(dist.max() + 1e-6), 255, 0)
            fg_u8 = fg.astype(np.uint8)
            _, markers = cv2.connectedComponents(fg_u8)
            markers = markers + 1
            unknown = cv2.subtract(cv2.dilate(bw, k5, iterations=2), fg_u8)
            markers[unknown == 255] = 0
            ws = cv2.watershed(im, markers)
            bw = ((ws > 1) & (bw > 0)).astype(np.uint8) * 255
        elif mode == "blackhat_morph":
            k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
            bh = cv2.morphologyEx(g.astype(np.uint8), cv2.MORPH_BLACKHAT, k31)
            _, bw = cv2.threshold(bh, 14, 255, cv2.THRESH_BINARY)
        elif mode == "adaptive_chrom":
            chrom = np.clip((0.6 * r + 0.4 * b - g) * 2.2, 0, 255).astype(np.uint8)
            bw = cv2.adaptiveThreshold(255 - chrom, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 61, 10)
            bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k5)
        else:
            raise ValueError(mode)
        specs[sid] = analyze_binary_blobs(im, bw)
    return {"specimens": specs, "cohort_summary": summarize_from_specimens(specs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    args = ap.parse_args()

    assets_dir = resolve_assets_dir(args.assets_dir or args.workspace)
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    # 1. Verify reference oracle solve.sh in isolated copy of solution/ ONLY (no authoring/ visible!)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ws_p = td_p / "ws"
        sol_p = td_p / "sol"
        ws_p.mkdir()
        sol_p.mkdir()
        for sid in evaluate.EXPECTED_SPECIMENS:
            (ws_p / f"{sid}.png").symlink_to((assets_dir / f"{sid}.png").resolve())
        for fn in ("solve.sh", "solve_osteology.py", "specimen_manifest.json"):
            (sol_p / fn).write_bytes((TASK_DIR / "solution" / fn).read_bytes())
        subprocess.run(
            ["bash", str(sol_p / "solve.sh")],
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "VLE_WORKSPACE_DIR": str(ws_p)},
            check=True,
        )
        rew_oracle, rep_oracle = evaluate.grade(gt, ws_p / "answer.json")
        oracle_pred = json.loads((ws_p / "answer.json").read_text(encoding="utf-8"))
    assert rew_oracle == 1, f"Isolated /solution oracle failed: {rep_oracle}"

    # 2. Exhaustive 90-pair directed S_10 pairwise swap uniqueness check
    min_same_discrete_tol = 1e9
    for sa, sb in itertools.permutations(evaluate.EXPECTED_SPECIMENS, 2):
        swapped = json.loads(json.dumps(oracle_pred))
        swapped["specimens"][sa], swapped["specimens"][sb] = swapped["specimens"][sb], swapped["specimens"][sa]
        r_sw, _ = grade_dict(gt, swapped)
        assert r_sw == 0, f"S_10 swap ({sa}, {sb}) erroneously passed!"
        ga, gb = gt["specimens"][sa], gt["specimens"][sb]
        if (
            ga["ossified_element_count"],
            ga["unilateral_agenesis_pair_count"],
            ga["branchiostegal_ray_count"],
        ) == (
            gb["ossified_element_count"],
            gb["unilateral_agenesis_pair_count"],
            gb["branchiostegal_ray_count"],
        ):
            cdiff = max(
                abs(float(ga["opercular_to_parasphenoid_span_ratio"]) - float(gb["opercular_to_parasphenoid_span_ratio"]))
                / float(evaluate.TOL_SPAN),
                abs(float(ga["craniofacial_apex_angle_deg"]) - float(gb["craniofacial_apex_angle_deg"]))
                / float(evaluate.TOL_ANGLE),
                abs(float(ga["parasphenoid_alizarin_optical_density"]) - float(gb["parasphenoid_alizarin_optical_density"]))
                / float(evaluate.TOL_OD),
            )
            min_same_discrete_tol = min(min_same_discrete_tol, cdiff)
    assert min_same_discrete_tol >= 2.5, f"S_10 same-discrete continuous margin < 2.5x: {min_same_discrete_tol}"

    # 3. Verify all 5 non-oracle baselines score reward = 0 with wide Astra-headroom
    results = {
        "isolated_solution_oracle": {"reward": rew_oracle, "specimens_all_ok": rep_oracle["specimens_all_ok"]},
        "s10_directed_swaps_rejected": "90/90",
        "min_s10_same_discrete_swap_tol": round(min_same_discrete_tol, 3),
    }
    for mode in ("green_otsu", "alizarin_rg_watershed", "blackhat_morph", "adaptive_chrom"):
        pred_b = run_cv_baseline(assets_dir, mode)
        rew_b, rep_b = grade_dict(gt, pred_b)
        ok_cnt = int(rep_b["specimens_all_ok"].split("/")[0])
        assert rew_b == 0 and ok_cnt <= 3, f"Baseline {mode} passed too many specimens: {rep_b}"
        results[mode] = {"reward": rew_b, "specimens_all_ok": rep_b["specimens_all_ok"]}

    prior_specs = {
        sid: {
            "ossified_element_count": 23,
            "unilateral_agenesis_pair_count": 0,
            "branchiostegal_ray_count": 4,
            "opercular_to_parasphenoid_span_ratio": 1.18,
            "craniofacial_apex_angle_deg": 43.2,
            "parasphenoid_alizarin_optical_density": 0.295,
        }
        for sid in evaluate.EXPECTED_SPECIMENS
    }
    rew_prior, rep_prior = grade_dict(gt, {"specimens": prior_specs, "cohort_summary": summarize_from_specimens(prior_specs)})
    assert rew_prior == 0
    results["anatomical_prior"] = {"reward": rew_prior, "specimens_all_ok": rep_prior["specimens_all_ok"]}

    # 4. Torture / adversarial payloads
    tot_str = str(oracle_pred["cohort_summary"]["total_ossified_elements"])
    bad_payloads: list[tuple[str, str]] = [
        ("empty", ""),
        ("exponent_bomb", json.dumps(oracle_pred).replace(tot_str, "1e1000000", 1)),
        ("nan_constant", json.dumps(oracle_pred).replace("1.178", "NaN") if "1.178" in json.dumps(oracle_pred) else '{"specimens": NaN}'),
        ("inf_constant", '{"specimens": Infinity, "cohort_summary": {}}'),
        ("duplicate_key", '{"specimens": {}, "specimens": {}, "cohort_summary": {}}'),
        ("padded_key", json.dumps(oracle_pred).replace('"specimen_01"', '" specimen_01"')),
        ("surrogate_utf16", '{"specimens": "\\ud800", "cohort_summary": {}}'),
    ]
    for label, raw in bad_payloads:
        r_bad, _ = grade_raw_text(gt, raw)
        assert r_bad == 0, f"Adversarial payload {label} did not return 0"

    for bad_list in ([{}], [[]], [123], ["specimen_01", "specimen_01"], ["specimen_99"]):
        mut = json.loads(json.dumps(oracle_pred))
        mut["cohort_summary"]["unilateral_agenesis_specimen_ids"] = bad_list
        r_bad, _ = grade_dict(gt, mut)
        assert r_bad == 0, f"Unhashable/bad list {bad_list} did not return 0"

    for mut_fn in (
        lambda m: m["specimens"]["specimen_01"].__setitem__("ossified_element_count", True),
        lambda m: m["specimens"]["specimen_01"].__setitem__("ossified_element_count", 23.0),
        lambda m: m["specimens"]["specimen_01"].__setitem__("branchiostegal_ray_count", 5),
        lambda m: m["specimens"]["specimen_01"].__setitem__("craniofacial_apex_angle_deg", 180.0),
        lambda m: m["specimens"]["specimen_01"].__setitem__("extra_field", 1),
    ):
        mut = json.loads(json.dumps(oracle_pred))
        mut_fn(mut)
        r_bad, _ = grade_dict(gt, mut)
        assert r_bad == 0

    results["adversarial_torture_checks_passed"] = 17
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
