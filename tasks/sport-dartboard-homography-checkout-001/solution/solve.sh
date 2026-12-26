#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
import json
import math
from pathlib import Path
import cv2
import numpy as np

WORKSPACE = Path("/workspace")
STATE_PATH = WORKSPACE / "match_state.json"
OUT_PATH = WORKSPACE / "answer.json"

SECTORS = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]
SZ = 600
C = 300.0
R_PX = 240.0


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


def adjudicate_501(labels: list[str], points: list[int], start_rem: int) -> tuple[int, str, int]:
    total = int(sum(points))
    has_double = any(lbl == "DB" or lbl.startswith("D") for lbl in labels)
    rem = start_rem - total
    if rem == 0 and has_double:
        return total, "valid_checkout", 0
    if rem < 0 or rem == 1 or (rem == 0 and not has_double):
        return total, "bust", start_rem
    return total, "in_play", rem


def solve_visit(visit: dict, board: dict, wire_angles: dict) -> dict:
    warped_tip = []
    warped_raw = []
    for cam in visit["cameras"]:
        im0 = cv2.imread(str(WORKSPACE / cam["empty_image"]), cv2.IMREAD_COLOR)
        im3 = cv2.imread(str(WORKSPACE / cam["visit_image"]), cv2.IMREAD_COLOR)
        if im0 is None or im3 is None:
            raise RuntimeError(f"Failed to read camera imagery for {visit['visit_id']}")
        diff = np.max(np.abs(im3.astype(np.float32) - im0.astype(np.float32)), axis=2)
        diff = cv2.GaussianBlur(diff, (5, 5), 1.0)

        # In oblique dartboard camera views, the embedded steel needle sits at the
        # lower contact terminus of each dart silhouette (shaft extends upward in
        # image coordinates, empty bristle board immediately below).
        above = cv2.boxFilter(diff, -1, (7, 25), anchor=(3, 24), borderType=cv2.BORDER_REPLICATE)
        below = cv2.boxFilter(diff, -1, (9, 15), anchor=(4, 0), borderType=cv2.BORDER_REPLICATE)
        tip = np.minimum(diff, above) * np.exp(-below / 35.0)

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
        warped_tip.append(cv2.warpPerspective(tip, H, (SZ, SZ)))
        warped_raw.append(cv2.warpPerspective(diff, H, (SZ, SZ)))

    # Plane-sweep z=0 consensus across all 3 oblique cameras suppresses elevated 3D
    # shaft ghosts (which diverge under perspective) and reinforces surface needle entries.
    med_tip = np.median(np.stack(warped_tip, axis=0), axis=0)
    min_raw = np.min(np.stack(warped_raw, axis=0), axis=0)
    score_map = cv2.GaussianBlur(med_tip * np.sqrt(np.maximum(min_raw, 0.0)), (9, 9), 2.0)

    yy, xx = np.mgrid[0:SZ, 0:SZ]
    valid_mask = (np.hypot(xx - C, yy - C) <= 1.25 * R_PX).astype(np.float32)
    work = score_map * valid_mask

    decoded = []
    for _ in range(3):
        idx = int(np.argmax(work))
        py, px = divmod(idx, SZ)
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
        xn = (cx - C) / R_PX
        yn = (C - cy) / R_PX
        decoded.append(score_point(xn, yn, board))
        cv2.circle(work, (int(round(cx)), int(round(cy))), 16, 0.0, -1)

    labels = sorted(lbl for lbl, _ in decoded)
    pts = [p for _, p in decoded]
    total, outcome, end_rem = adjudicate_501(labels, pts, int(visit["starting_remaining"]))
    return {
        "dart_beds": labels,
        "visit_total": total,
        "checkout_outcome": outcome,
        "ending_remaining": end_rem,
    }


def main() -> None:
    state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    board = state["board_geometry_mm"]
    wire_angles = state["cardinal_wire_angles_deg_cw_from_12oclock"]
    out = {"visits": {}}
    for visit in state["visits"]:
        out["visits"][visit["visit_id"]] = solve_visit(visit, board, wire_angles)
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PY
