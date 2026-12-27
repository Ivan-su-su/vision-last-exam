#!/usr/bin/env python3
"""Reproducible visual & verifier ablation baselines for sport-dartboard-homography-checkout-001.

Runs both:
1. Verifier robustness, schema, non-visual prompt-only, and Double-Out rule-bug checks.
2. End-to-end visual geometry ablations on the 48 oblique images in environment/assets/:
   - Single-camera image-space foreground connected-component centroid + homography (cam0, cam1, cam2)
   - Single-camera board-plane warped foreground blob centroid (cam0, cam1, cam2)
   - Single-camera WITH directional needle-terminus filter (cam0, cam1, cam2, no multi-view fusion)
   - 3-camera z=0 plane-sweep minimum consensus WITHOUT directional needle-terminus filter
   - Full 3-camera z=0 plane-sweep consensus + directional needle-terminus filter (oracle sanity check)
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
EVAL_SCRIPT = TASK_DIR / "tests" / "evaluate.py"
GT_PATH = TASK_DIR / "tests" / "gt.json"
STATE_PATH = ASSETS_DIR / "match_state.json"

SECTORS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
SZ = 600
C = 300.0
R_PX = 240.0


def run_eval(payload: str | None) -> tuple[int, dict]:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        pred_path = tdp / "answer.json"
        log_dir = tdp / "logs"
        if payload is not None:
            pred_path.write_text(payload, encoding="utf-8")
        env = {
            "PATH": "/usr/bin:/bin",
            "VLE_GT_PATH": str(GT_PATH),
            "VLE_PRED_PATH": str(pred_path),
            "VLE_LOG_DIR": str(log_dir),
        }
        res = subprocess.run([sys.executable, str(EVAL_SCRIPT)], env=env, capture_output=True, text=True)
        assert res.returncode == 0, f"Evaluator crashed: {res.stderr}"
        rew = int((log_dir / "reward.txt").read_text(encoding="utf-8").strip())
        assert not (log_dir / "reward.json").exists(), "Must not emit reward.json"
        rep = json.loads((log_dir / "report.json").read_text(encoding="utf-8"))
        return rew, rep


def norm_to_canvas(xn: float, yn: float) -> tuple[float, float]:
    return (C + xn * R_PX, C - yn * R_PX)


def score_point(xn: float, yn: float, board: dict) -> tuple[str, int]:
    r_do = float(board["double_outer_diameter"]) / 2.0
    r_mm = math.hypot(xn, yn) * r_do
    if r_mm <= float(board["bull_inner_diameter"]) / 2.0:
        return "DB", 50
    if r_mm <= float(board["bull_outer_diameter"]) / 2.0:
        return "SB", 25
    if r_mm > r_do:
        return "M", 0
    ang = (math.degrees(math.atan2(xn, yn)) + 360.0) % 360.0
    sec_idx = int(((ang + 9.0) % 360.0) // 18.0)
    sec = SECTORS[sec_idx]
    if r_mm >= r_do - float(board["double_bed_size"]):
        return f"D{sec}", 2 * sec
    r_to = float(board["treble_outer_diameter"]) / 2.0
    if r_to - float(board["treble_bed_size"]) <= r_mm <= r_to:
        return f"T{sec}", 3 * sec
    return f"S{sec}", sec


def adjudicate_order_independent_501(labels: list[str], points: list[int], start_rem: int) -> tuple[int, str, int]:
    total = int(sum(points))
    has_double = any(lbl == "DB" or lbl.startswith("D") for lbl in labels)
    rem = start_rem - total
    if rem == 0 and has_double:
        return total, "valid_checkout", 0
    if rem < 0 or rem == 1 or (rem == 0 and not has_double):
        return total, "bust", start_rem
    return total, "in_play", rem


def get_cam_homography(cam: dict, wire_angles: dict) -> np.ndarray:
    cal = cam["calibration_pixels"]
    src_pts = [cal["bull"]]
    dst_pts = [list(norm_to_canvas(0.0, 0.0))]
    for wire_name, deg in wire_angles.items():
        rad = math.radians(float(deg))
        src_pts.append(cal["DoubleOuter"][wire_name])
        dst_pts.append(list(norm_to_canvas(math.sin(rad), math.cos(rad))))
    H, _ = cv2.findHomography(
        np.asarray(src_pts, dtype=np.float32),
        np.asarray(dst_pts, dtype=np.float32),
        0,
    )
    return H


def pack_visit_prediction(decoded: list[tuple[str, int]], start_rem: int) -> dict:
    while len(decoded) < 3:
        decoded.append(("M", 0))
    decoded = decoded[:3]
    labels = sorted(lbl for lbl, _ in decoded)
    pts = [p for _, p in decoded]
    total, outcome, end_rem = adjudicate_order_independent_501(labels, pts, start_rem)
    return {
        "dart_beds": labels,
        "visit_total": total,
        "checkout_outcome": outcome,
        "ending_remaining": end_rem,
    }


def predict_single_camera_cc_centroid(state: dict, cam_idx: int) -> dict:
    """Single-camera image-space foreground connected-component centroid projected via H."""
    board = state["board_geometry_mm"]
    wires = state["cardinal_wire_angles_deg_cw_from_12oclock"]
    visits_out = {}
    for visit in state["visits"]:
        cam = visit["cameras"][cam_idx]
        im0 = cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR)
        im3 = cv2.imread(str(ASSETS_DIR / cam["visit_image"]), cv2.IMREAD_COLOR)
        diff = cv2.GaussianBlur(
            np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2),
            (7, 7),
            1.5,
        )
        mask = (diff > 28.0).astype(np.uint8)
        num, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        comps = [
            (int(stats[i, cv2.CC_STAT_AREA]), float(centroids[i][0]), float(centroids[i][1]))
            for i in range(1, num)
            if int(stats[i, cv2.CC_STAT_AREA]) >= 25
        ]
        comps.sort(reverse=True)
        H = get_cam_homography(cam, wires)
        decoded = []
        for _, ux, uy in comps[:3]:
            pt = cv2.perspectiveTransform(np.array([[[ux, uy]]], dtype=np.float32), H)[0, 0]
            xn, yn = (float(pt[0]) - C) / R_PX, (C - float(pt[1])) / R_PX
            decoded.append(score_point(xn, yn, board))
        visits_out[visit["visit_id"]] = pack_visit_prediction(decoded, int(visit["starting_remaining"]))
    return {"visits": visits_out}


def predict_single_camera_warped_centroid(state: dict, cam_idx: int) -> dict:
    """Single-camera warped foreground difference peaks on z=0 without 3D tip filtering."""
    board = state["board_geometry_mm"]
    wires = state["cardinal_wire_angles_deg_cw_from_12oclock"]
    yy, xx = np.mgrid[0:SZ, 0:SZ]
    valid_mask = (np.hypot(xx - C, yy - C) <= 1.25 * R_PX).astype(np.float32)
    visits_out = {}
    for visit in state["visits"]:
        cam = visit["cameras"][cam_idx]
        im0 = cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR)
        im3 = cv2.imread(str(ASSETS_DIR / cam["visit_image"]), cv2.IMREAD_COLOR)
        diff = np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2)
        H = get_cam_homography(cam, wires)
        work = cv2.GaussianBlur(cv2.warpPerspective(diff, H, (SZ, SZ)), (31, 31), 8.0) * valid_mask
        decoded = []
        for _ in range(3):
            py, px = divmod(int(np.argmax(work)), SZ)
            xn, yn = (px - C) / R_PX, (C - py) / R_PX
            decoded.append(score_point(xn, yn, board))
            cv2.circle(work, (px, py), 45, 0.0, -1)
        visits_out[visit["visit_id"]] = pack_visit_prediction(decoded, int(visit["starting_remaining"]))
    return {"visits": visits_out}


def predict_single_camera_with_tip_filter(state: dict, cam_idx: int) -> dict:
    """Single-camera with directional lower-terminus tip filter (no multi-camera consensus)."""
    board = state["board_geometry_mm"]
    wires = state["cardinal_wire_angles_deg_cw_from_12oclock"]
    yy, xx = np.mgrid[0:SZ, 0:SZ]
    valid_mask = (np.hypot(xx - C, yy - C) <= 1.25 * R_PX).astype(np.float32)
    visits_out = {}
    for visit in state["visits"]:
        cam = visit["cameras"][cam_idx]
        im0 = cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR)
        im3 = cv2.imread(str(ASSETS_DIR / cam["visit_image"]), cv2.IMREAD_COLOR)
        diff = cv2.GaussianBlur(
            np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2),
            (5, 5),
            1.0,
        )
        above = cv2.boxFilter(diff, -1, (7, 25), anchor=(3, 24), borderType=cv2.BORDER_REPLICATE)
        below = cv2.boxFilter(diff, -1, (9, 15), anchor=(4, 0), borderType=cv2.BORDER_REPLICATE)
        tip = np.minimum(diff, above) * np.exp(-below / 35.0)
        H = get_cam_homography(cam, wires)
        work = cv2.GaussianBlur(cv2.warpPerspective(tip, H, (SZ, SZ)), (9, 9), 2.0) * valid_mask
        decoded = []
        for _ in range(3):
            py, px = divmod(int(np.argmax(work)), SZ)
            xn, yn = (px - C) / R_PX, (C - py) / R_PX
            decoded.append(score_point(xn, yn, board))
            cv2.circle(work, (px, py), 16, 0.0, -1)
        visits_out[visit["visit_id"]] = pack_visit_prediction(decoded, int(visit["starting_remaining"]))
    return {"visits": visits_out}


def predict_three_camera_without_tip_filter(state: dict, use_tip_filter: bool = False) -> dict:
    """3-camera z=0 plane-sweep consensus without (or with) directional needle-terminus filter."""
    board = state["board_geometry_mm"]
    wires = state["cardinal_wire_angles_deg_cw_from_12oclock"]
    yy, xx = np.mgrid[0:SZ, 0:SZ]
    valid_mask = (np.hypot(xx - C, yy - C) <= 1.25 * R_PX).astype(np.float32)
    visits_out = {}
    for visit in state["visits"]:
        warped_tip = []
        warped_raw = []
        for cam in visit["cameras"]:
            im0 = cv2.imread(str(ASSETS_DIR / cam["empty_image"]), cv2.IMREAD_COLOR)
            im3 = cv2.imread(str(ASSETS_DIR / cam["visit_image"]), cv2.IMREAD_COLOR)
            diff = cv2.GaussianBlur(
                np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2),
                (5, 5),
                1.0,
            )
            H = get_cam_homography(cam, wires)
            warped_raw.append(cv2.warpPerspective(diff, H, (SZ, SZ)))
            if use_tip_filter:
                above = cv2.boxFilter(diff, -1, (7, 25), anchor=(3, 24), borderType=cv2.BORDER_REPLICATE)
                below = cv2.boxFilter(diff, -1, (9, 15), anchor=(4, 0), borderType=cv2.BORDER_REPLICATE)
                tip = np.minimum(diff, above) * np.exp(-below / 35.0)
                warped_tip.append(cv2.warpPerspective(tip, H, (SZ, SZ)))

        min_raw = np.min(np.stack(warped_raw, axis=0), axis=0)
        if use_tip_filter:
            med_tip = np.median(np.stack(warped_tip, axis=0), axis=0)
            score_map = cv2.GaussianBlur(med_tip * np.sqrt(np.maximum(min_raw, 0.0)), (9, 9), 2.0)
            supp_r = 16
        else:
            score_map = cv2.GaussianBlur(min_raw, (15, 15), 3.0)
            supp_r = 24

        work = score_map * valid_mask
        decoded = []
        for _ in range(3):
            py, px = divmod(int(np.argmax(work)), SZ)
            if use_tip_filter:
                y0, y1 = max(0, py - 3), min(SZ, py + 4)
                x0, x1 = max(0, px - 3), min(SZ, px + 4)
                patch = work[y0:y1, x0:x1]
                wsum = float(patch.sum())
                if wsum > 0.0:
                    gy, gx = np.mgrid[y0:y1, x0:x1]
                    cx = float((patch * gx).sum() / wsum)
                    cy = float((patch * gy).sum() / wsum)
                else:
                    cx, cy = float(px), float(py)
            else:
                cx, cy = float(px), float(py)
            xn, yn = (cx - C) / R_PX, (C - cy) / R_PX
            decoded.append(score_point(xn, yn, board))
            cv2.circle(work, (int(round(cx)), int(round(cy))), supp_r, 0.0, -1)
        visits_out[visit["visit_id"]] = pack_visit_prediction(decoded, int(visit["starting_remaining"]))
    return {"visits": visits_out}


def main() -> None:
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))

    gt_clean = {
        vid: {
            "dart_beds": g["dart_beds"],
            "visit_total": g["visit_total"],
            "checkout_outcome": g["checkout_outcome"],
            "ending_remaining": g["ending_remaining"],
        }
        for vid, g in gt["visits"].items()
    }

    # --- Group A: Verifier schema & edge-case checks ---
    assert run_eval(None)[0] == 0, "Missing file must fail"
    assert run_eval("{broken json")[0] == 0, "Malformed JSON must fail"

    dup_json = '{"visits": ' + json.dumps(gt_clean) + ', "visits": ' + json.dumps(gt_clean) + "}"
    assert run_eval(dup_json)[0] == 0, "Duplicate key must fail"

    ws_entries = [f'"{vid}": {json.dumps(val)}' for vid, val in gt_clean.items()]
    ws_entries.append(f'" visit_01 ": {json.dumps(gt_clean["visit_01"])}')
    ws_dup_json = '{"visits": {' + ", ".join(ws_entries) + "}}"
    assert run_eval(ws_dup_json)[0] == 0, "Whitespace-colliding JSON key must fail"

    bool_fake = json.loads(json.dumps({"visits": gt_clean}))
    bool_fake["visits"]["visit_02"]["ending_remaining"] = False
    assert run_eval(json.dumps(bool_fake))[0] == 0, "Boolean masquerading as int must fail"

    unsorted = json.loads(json.dumps({"visits": gt_clean}))
    unsorted["visits"]["visit_01"]["dart_beds"] = ["T20", "S5", "S5"]
    assert run_eval(json.dumps(unsorted))[0] == 0, "Unsorted dart_beds must fail"

    # --- Group B: Non-visual & rule-misconception baselines ---
    const_pred = {
        "visits": {
            v["visit_id"]: pack_visit_prediction([("S20", 20)] * 3, int(v["starting_remaining"]))
            for v in state["visits"]
        }
    }
    rew, rep = run_eval(json.dumps(const_pred))
    assert rew == 0, "Constant 3xS20 baseline must fail"
    print(f"[Blind] Constant 3xS20 baseline: {rep['exact_darts']}/24 darts, {rep['exact_visits']}/8 visits, reward={rew}")

    prompt_echo = {
        "visits": {
            v["visit_id"]: pack_visit_prediction(
                [("D10", 20), ("S1", 1), ("T18", 54)], int(v["starting_remaining"])
            )
            for v in state["visits"]
        }
    }
    rew, rep = run_eval(json.dumps(prompt_echo))
    assert rew == 0 and rep["exact_darts"] == 0, "Synthetic prompt placeholder must have 0 GT overlap"
    print(f"[Blind] Prompt-example echo baseline: {rep['exact_darts']}/24 darts, {rep['exact_visits']}/8 visits, reward={rew}")

    sb_bug = json.loads(json.dumps({"visits": gt_clean}))
    sb_bug["visits"]["visit_07"]["checkout_outcome"] = "valid_checkout"
    sb_bug["visits"]["visit_07"]["ending_remaining"] = 0
    assert run_eval(json.dumps(sb_bug))[0] == 0, "SB-as-double misconception must fail"

    # --- Group C: Reproducible visual geometry & parallax ablations on the 48 task images ---
    for cam_idx in range(3):
        pred_cc = predict_single_camera_cc_centroid(state, cam_idx)
        rew, rep = run_eval(json.dumps(pred_cc))
        assert rew == 0, f"Single-cam CC centroid (cam{cam_idx}) must score 0"
        print(
            f"[Visual Ablation] Single-cam foreground CC centroid + H (cam{cam_idx}): "
            f"{rep['exact_darts']}/24 darts, {rep['exact_visits']}/8 visits, reward={rew}"
        )

    for cam_idx in range(3):
        pred_warp = predict_single_camera_warped_centroid(state, cam_idx)
        rew, rep = run_eval(json.dumps(pred_warp))
        assert rew == 0, f"Single-cam warped blob centroid (cam{cam_idx}) must score 0"
        print(
            f"[Visual Ablation] Single-cam warped diff blob peaks (cam{cam_idx}): "
            f"{rep['exact_darts']}/24 darts, {rep['exact_visits']}/8 visits, reward={rew}"
        )

    for cam_idx in range(3):
        pred_tip1 = predict_single_camera_with_tip_filter(state, cam_idx)
        rew, rep = run_eval(json.dumps(pred_tip1))
        assert rew == 0, f"Single-cam with tip filter (cam{cam_idx}) must score 0"
        print(
            f"[Visual Ablation] Single-cam WITH tip filter, no multi-view (cam{cam_idx}): "
            f"{rep['exact_darts']}/24 darts, {rep['exact_visits']}/8 visits, reward={rew}"
        )

    pred_3cam_notip = predict_three_camera_without_tip_filter(state, use_tip_filter=False)
    rew, rep = run_eval(json.dumps(pred_3cam_notip))
    assert rew == 0, "3-camera consensus without tip filter must score 0"
    print(
        f"[Visual Ablation] 3-cam z=0 min-consensus WITHOUT tip filter: "
        f"{rep['exact_darts']}/24 darts, {rep['exact_visits']}/8 visits, reward={rew}"
    )

    # --- Group D: Full 3-camera reference solver + exact GT sanity checks ---
    pred_oracle = predict_three_camera_without_tip_filter(state, use_tip_filter=True)
    rew_oracle, rep_oracle = run_eval(json.dumps(pred_oracle))
    assert rew_oracle == 1 and rep_oracle["exact_darts"] == 24 and rep_oracle["exact_visits"] == 8, (
        f"3-cam plane-sweep + tip-filter oracle must achieve 24/24: {rep_oracle}"
    )
    print(
        f"[Oracle Sanity] Full 3-cam z=0 plane-sweep + tip filter: "
        f"{rep_oracle['exact_darts']}/24 darts, {rep_oracle['exact_visits']}/8 visits, reward={rew_oracle}"
    )

    assert run_eval(json.dumps({"visits": gt_clean}))[0] == 1, "Exact GT must pass"
    print("All 19 negative/visual-ablation baselines scored 0, and both 3-cam oracle & exact GT scored 1.")


if __name__ == "__main__":
    main()
