#!/usr/bin/env python3
"""3D volumetric CV ablations, random-guessing ceiling, pairwise swap uniqueness, and verifier torture probes."""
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
from scipy import ndimage

TASK_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_DIR / "tests"))
import evaluate  # noqa: E402

EXPECTED_EMBRYOS = tuple(f"embryo_{i:02d}" for i in range(1, 11))
DX_UM, DY_UM, DZ_UM = 0.80, 0.80, 1.75
VOX_UM3 = DX_UM * DY_UM * DZ_UM


def resolve_assets_dir(cli_dir: Path | None) -> Path:
    if cli_dir is not None:
        if (cli_dir / "embryo_01.mp4").is_file():
            return cli_dir
        raise FileNotFoundError(f"embryo_01.mp4 not found in {cli_dir}")
    for cand in (TASK_DIR / "environment" / "assets", Path("/workspace")):
        if (cand / "embryo_01.mp4").is_file():
            return cand
    raise FileNotFoundError("Could not locate embryo_01.mp4 in environment/assets or /workspace.")


def read_mp4_gray(mp4_path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(mp4_path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    vol = np.stack(frames, axis=0)
    assert vol.shape == (51, 160, 160)
    return vol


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


def compute_3d_metrics(labels_3d: np.ndarray, r_xy_max: float, dz_min: float) -> dict[str, Any]:
    slices = ndimage.find_objects(labels_3d)
    vols_um3: list[float] = []
    cents_um: list[tuple[float, float, float]] = []
    for lid, sl in enumerate(slices, 1):
        if sl is None:
            continue
        sz, sy, sx = sl
        sub = labels_3d[sz, sy, sx] == lid
        vox = int(sub.sum())
        if vox < 108:
            continue
        vols_um3.append(vox * VOX_UM3)
        zs, ys, xs = np.nonzero(sub)
        cx = float(np.mean(xs + sx.start + 0.5)) * DX_UM
        cy = float(np.mean(ys + sy.start + 0.5)) * DY_UM
        cz = float(np.mean(zs + sz.start + 0.5)) * DZ_UM
        cents_um.append((cx, cy, cz))

    if len(vols_um3) < 2:
        return {
            "blastomere_3d_count": 2,
            "z_stacked_occlusion_pair_count": 0,
            "median_nuclear_volume_um3": 100.0,
            "blastocoel_cavity_dipole_um": 0.0,
            "trophectoderm_shell_radial_cv": 0.1,
        }

    n_nuc = min(500, len(vols_um3))
    c_arr = np.asarray(cents_um, dtype=np.float64)
    c_env = 0.5 * (np.min(c_arr, axis=0) + np.max(c_arr, axis=0))
    c_cm = np.mean(c_arr, axis=0)
    dip = float(np.linalg.norm(c_cm - c_env))
    rads = np.linalg.norm(c_arr - c_env[None, :], axis=1)
    rcv = float(np.std(rads, ddof=0) / max(1e-9, float(np.mean(rads))))

    z_occ = 0
    for i in range(len(cents_um)):
        for j in range(i + 1, len(cents_um)):
            if math.hypot(cents_um[i][0] - cents_um[j][0], cents_um[i][1] - cents_um[j][1]) <= r_xy_max and abs(cents_um[i][2] - cents_um[j][2]) >= dz_min:
                z_occ += 1

    return {
        "blastomere_3d_count": n_nuc,
        "z_stacked_occlusion_pair_count": min(125000, z_occ),
        "median_nuclear_volume_um3": round(min(50000.0, max(20.0, float(np.median(vols_um3)))), 2),
        "blastocoel_cavity_dipole_um": round(min(200.0, max(0.0, dip)), 4),
        "trophectoderm_shell_radial_cv": round(min(5.0, max(0.0, rcv)), 4),
    }


def ws3d_voronoi(markers: np.ndarray, fg: np.ndarray) -> np.ndarray:
    if int(markers.max()) == 0:
        return np.zeros_like(markers)
    _, inds = ndimage.distance_transform_edt(~(markers > 0), sampling=(DZ_UM, DY_UM, DX_UM), return_indices=True)
    return np.where(fg, markers[inds[0], inds[1], inds[2]], 0)


def run_3d_baseline(name: str, vols: dict[str, np.ndarray], gt: dict[str, Any]) -> dict[str, Any]:
    cal = gt["calibration"]
    r_xy, dz_m = float(cal["z_occlusion_r_xy_max_um"]), float(cal["z_occlusion_dz_min_um"])
    em_out: dict[str, Any] = {}

    for eid in EXPECTED_EMBRYOS:
        u8 = vols[eid]
        vf = u8.astype(np.float32)

        if name == "global_3d_otsu_edt_ws":
            sm = ndimage.gaussian_filter(vf, sigma=(1.0, 2.0, 2.0))
            thr, _ = cv2.threshold(sm.ravel().astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            fg = sm > max(float(thr), 20.0)
            edt = ndimage.distance_transform_edt(fg, sampling=(DZ_UM, DY_UM, DX_UM))
            lmax = (edt == ndimage.maximum_filter(edt, size=(5, 9, 9))) & (edt >= 2.2)
            mk, _ = ndimage.label(lmax)
            lbl = ws3d_voronoi(mk, fg)
        elif name == "znorm_3d_anisotropic_dog_ws":
            p99 = np.percentile(vf, 99.5, axis=(1, 2), keepdims=True)
            vn = vf / np.maximum(p99, 12.0)
            sm = ndimage.gaussian_filter(vn, sigma=(1.2, 2.4, 2.4))
            bg = ndimage.gaussian_filter(vn, sigma=(4.0, 9.0, 9.0))
            dog = np.clip(sm - bg, 0, None)
            fg = dog > max(0.06, float(np.percentile(dog, 91.5)))
            lmax = (sm == ndimage.maximum_filter(sm, size=(5, 9, 9))) & fg & (sm > 0.28)
            mk, _ = ndimage.label(lmax)
            lbl = ws3d_voronoi(mk, fg)
        elif name == "slice2d_otsu_ziou_tracker":
            lbl = np.zeros_like(u8, dtype=np.int32)
            next_id = 1
            prev_objs: list[tuple[int, np.ndarray]] = []
            for z in range(u8.shape[0]):
                sl = cv2.GaussianBlur(u8[z], (5, 5), 1.2)
                if int(sl.max()) < 30:
                    prev_objs = []
                    continue
                _, bw = cv2.threshold(sl, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                n2, l2 = cv2.connectedComponents(bw)
                cur_objs: list[tuple[int, np.ndarray]] = []
                for k in range(1, n2):
                    m2 = l2 == k
                    if int(m2.sum()) < 10 or int(m2.sum()) > 1500:
                        continue
                    best_iou, best_tid = 0.0, None
                    for ptid, pm2 in prev_objs:
                        iou = float(np.sum(m2 & pm2)) / float(np.sum(m2 | pm2))
                        if iou > best_iou:
                            best_iou, best_tid = iou, ptid
                    tid = best_tid if best_iou >= 0.30 else next_id
                    if best_iou < 0.30:
                        next_id += 1
                    lbl[z][m2] = tid
                    cur_objs.append((tid, m2))
                prev_objs = cur_objs
        elif name == "local_3d_adaptive_cc":
            loc = ndimage.gaussian_filter(vf, sigma=(2.5, 8.0, 8.0))
            fg = (vf > loc + 16.0) & (vf > 28.0)
            fg = ndimage.binary_opening(fg, structure=np.ones((2, 3, 3), dtype=bool))
            lbl, _ = ndimage.label(fg)
        else:
            raise ValueError(name)

        em_out[eid] = compute_3d_metrics(lbl, r_xy, dz_m)

    pred = {"embryos": em_out}
    rew, rep = score_pred(gt, pred)
    return {
        "reward": rew,
        "embryos_all_ok": rep["embryos_all_ok"],
        "subchecks_passed": rep["subchecks_passed"],
        "pred_total_blastomere_3d_count": sum(v["blastomere_3d_count"] for v in em_out.values()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-dir", type=Path, default=None)
    ap.add_argument("--workspace", type=Path, default=None)
    args = ap.parse_args()

    assets_dir = resolve_assets_dir(args.assets_dir or args.workspace)
    gt = json.loads((TASK_DIR / "tests" / "gt.json").read_text(encoding="utf-8"))
    tols = gt["tolerances"]
    em_gt = gt["embryos"]
    vols = {eid: read_mp4_gray(assets_dir / f"{eid}.mp4") for eid in EXPECTED_EMBRYOS}

    # 1. Analytical random-guessing probability across uniform biological priors
    # N in [8, 88] (span 80, band 51), Zocc in [0, 80] (span 80, band 49), Vol in [800, 3200] (span 2400, band 1300),
    # Dip in [1.0, 21.0] (span 20.0, band 5.64), RadCV in [0.05, 0.37] (span 0.32, band 0.082)
    p_emb = (51.0 / 80.0) * (49.0 / 80.0) * (1300.0 / 2400.0) * (5.64 / 20.0) * (0.082 / 0.32)
    p_joint = p_emb ** 10
    assert p_joint < 1e-6, f"Random probability too high: {p_joint}"

    # 2. Cyclic cohort shift & directed pairwise swap check
    exact_pred = {"embryos": json.loads(json.dumps(em_gt))}
    assert score_pred(gt, exact_pred)[0] == 1

    swaps_rejected = 0
    for e1 in EXPECTED_EMBRYOS:
        for e2 in EXPECTED_EMBRYOS:
            if e1 == e2:
                continue
            sw_pred = json.loads(json.dumps(exact_pred))
            sw_pred["embryos"][e1], sw_pred["embryos"][e2] = sw_pred["embryos"][e2], sw_pred["embryos"][e1]
            if score_pred(gt, sw_pred)[0] == 0:
                swaps_rejected += 1
    for shift in range(1, 10):
        cyc = {"embryos": {EXPECTED_EMBRYOS[i]: em_gt[EXPECTED_EMBRYOS[(i + shift) % 10]] for i in range(10)}}
        assert score_pred(gt, cyc)[0] == 0

    # 3. Blind prior + 4 undeconvolved volumetric CV baselines
    prior_pred = {
        "embryos": {
            eid: {
                "blastomere_3d_count": 38,
                "z_stacked_occlusion_pair_count": 14,
                "median_nuclear_volume_um3": 1820.0,
                "blastocoel_cavity_dipole_um": 8.35,
                "trophectoderm_shell_radial_cv": 0.1816,
            }
            for eid in EXPECTED_EMBRYOS
        },
    }
    rew_p, rep_p = score_pred(gt, prior_pred)
    baselines: dict[str, Any] = {
        "blind_cohort_median_prior": {"reward": rew_p, "embryos_all_ok": rep_p["embryos_all_ok"], "subchecks_passed": rep_p["subchecks_passed"]},
    }
    assert rew_p == 0 and rep_p["embryos_all_ok"] <= 2, f"Blind prior passed {rep_p['embryos_all_ok']}/10"
    for bname in ("global_3d_otsu_edt_ws", "znorm_3d_anisotropic_dog_ws", "slice2d_otsu_ziou_tracker", "local_3d_adaptive_cc"):
        baselines[bname] = run_3d_baseline(bname, vols, gt)
        assert baselines[bname]["reward"] == 0 and baselines[bname]["embryos_all_ok"] <= 2, (
            f"Baseline {bname} passed {baselines[bname]['embryos_all_ok']}/10 > 2/10!"
        )

    # 4. Decimal inclusive/exclusive & adversarial probes
    tol_rcv_dec = Decimal(str(tols["trophectoderm_shell_radial_cv"]))
    inc_p = json.loads(json.dumps(exact_pred))
    inc_p["embryos"]["embryo_01"]["trophectoderm_shell_radial_cv"] = float(Decimal(str(em_gt["embryo_01"]["trophectoderm_shell_radial_cv"])) + tol_rcv_dec)
    assert score_pred(gt, inc_p)[0] == 1

    exc_p = json.loads(json.dumps(exact_pred))
    exc_p["embryos"]["embryo_01"]["trophectoderm_shell_radial_cv"] = float(Decimal(str(em_gt["embryo_01"]["trophectoderm_shell_radial_cv"])) + tol_rcv_dec + Decimal("0.0001"))
    assert score_pred(gt, exc_p)[0] == 0

    for bad_obj in (
        {"embryos": exact_pred["embryos"], "cohort_summary": {}},
        {"embryos": [{}]},
        {"embryos": [[]]},
    ):
        rb, repb = score_pred(gt, bad_obj)
        assert rb == 0 and repb["schema_valid"] is False

    print(json.dumps({
        "assets_dir": str(assets_dir),
        "p_single_embryo_random": round(p_emb, 6),
        "p_joint_random_upper_bound": p_joint,
        "directed_S10_swaps_rejected": f"{swaps_rejected}/90",
        "cyclic_derangements_rejected": "9/9",
        "baselines": baselines,
        "verifier_decimal_and_unhashable_probes": "ALL_PASS",
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
