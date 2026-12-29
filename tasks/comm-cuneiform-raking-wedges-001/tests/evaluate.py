#!/usr/bin/env python3
"""Strict deterministic verifier for comm-cuneiform-raking-wedges-001."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Tuple

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_NUM_TOKEN_LEN = 64
INT_RE = re.compile(r"^[+-]?\d+$")
REQUIRED_ITEM_KEYS = {
    "vertical_wedge_count",
    "horizontal_wedge_count",
    "oblique_wedge_count",
    "winkelhaken_count",
    "target_sign_bbox",
    "target_sign_wedge_count",
}


class SchemaViolation(Exception):
    pass


class ExactNumber:
    __slots__ = ("val", "is_int")

    def __init__(self, raw: str, is_int: bool) -> None:
        if len(raw) > MAX_NUM_TOKEN_LEN:
            raise SchemaViolation("Numeric token exceeds 64 chars")
        try:
            d = Decimal(raw)
        except (InvalidOperation, DecimalException) as exc:
            raise SchemaViolation("Invalid numeric token") from exc
        if not d.is_finite() or abs(d.adjusted()) > 200:
            raise SchemaViolation("Out-of-range numeric exponent")
        try:
            fval = float(d)
        except (OverflowError, ValueError) as exc:
            raise SchemaViolation("Float overflow") from exc
        if not math.isfinite(fval):
            raise SchemaViolation("Non-finite float")
        self.val = d
        self.is_int = is_int


def _has_surrogate(s: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def _scrub(s: str) -> str:
    return "".join("\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in s)


def _parse_int(tok: str) -> ExactNumber:
    if not INT_RE.match(tok):
        raise SchemaViolation("Invalid integer token")
    return ExactNumber(tok, is_int=True)


def _parse_float(tok: str) -> ExactNumber:
    return ExactNumber(tok, is_int=False)


def _reject_const(tok: str) -> Any:
    raise SchemaViolation(f"Forbidden constant {tok!r}")


def _pairs_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    seen: set[str] = set()
    for k, v in pairs:
        if not isinstance(k, str) or _has_surrogate(k) or not k or k != k.strip():
            raise SchemaViolation("Invalid or padded JSON key")
        if k in out or k.strip() in seen:
            raise SchemaViolation("Duplicate JSON key")
        seen.add(k.strip())
        out[k] = v
    return out


def _no_surrogates(obj: Any) -> None:
    if isinstance(obj, str):
        if _has_surrogate(obj):
            raise SchemaViolation("UTF-16 surrogate in string")
    elif isinstance(obj, list):
        for x in obj:
            _no_surrogates(x)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and _has_surrogate(k):
                raise SchemaViolation("UTF-16 surrogate in key")
            _no_surrogates(v)


def load_strict_json(pred_path: Path) -> Any:
    if not pred_path.exists() or not pred_path.is_file():
        raise SchemaViolation("Prediction file missing")
    raw = pred_path.read_bytes()
    if not raw or len(raw) > MAX_FILE_BYTES:
        raise SchemaViolation("Empty or >2 MiB prediction file")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SchemaViolation("Invalid UTF-8") from exc
    if not text.strip():
        raise SchemaViolation("Whitespace-only JSON")
    try:
        parsed = json.loads(
            text,
            object_pairs_hook=_pairs_hook,
            parse_int=_parse_int,
            parse_float=_parse_float,
            parse_constant=_reject_const,
        )
    except SchemaViolation:
        raise
    except Exception as exc:
        raise SchemaViolation(f"Malformed JSON: {_scrub(str(exc))}") from exc
    _no_surrogates(parsed)
    return parsed


def _req_int(val: Any, min_val: int, name: str) -> Decimal:
    if isinstance(val, bool) or not isinstance(val, ExactNumber) or not val.is_int:
        raise SchemaViolation(f"{name} must be a strict JSON integer")
    if val.val < Decimal(min_val):
        raise SchemaViolation(f"{name} < {min_val}")
    return val.val


def _req_bbox(val: Any, w_px: int, h_px: int) -> List[Decimal]:
    if not isinstance(val, list) or len(val) != 4:
        raise SchemaViolation("target_sign_bbox must be 4 numbers")
    cs: List[Decimal] = []
    for c in val:
        if isinstance(c, bool) or not isinstance(c, ExactNumber):
            raise SchemaViolation("Bbox coord must be finite number")
        cs.append(c.val)
    x0, y0, x1, y1 = cs
    if not (Decimal(0) <= x0 < x1 <= Decimal(w_px) and Decimal(0) <= y0 < y1 <= Decimal(h_px)):
        raise SchemaViolation("Bbox out of image bounds")
    return cs


def _iou_ok(pb: List[Decimal], gb: List[Decimal], min_iou: Decimal) -> Tuple[bool, float]:
    iw = max(Decimal(0), min(pb[2], gb[2]) - max(pb[0], gb[0]))
    ih = max(Decimal(0), min(pb[3], gb[3]) - max(pb[1], gb[1]))
    inter = iw * ih
    union = (pb[2] - pb[0]) * (pb[3] - pb[1]) + (gb[2] - gb[0]) * (gb[3] - gb[1]) - inter
    if union <= Decimal(0):
        return False, 0.0
    return inter >= min_iou * union, round(float(inter / union), 6)


def grade(gt: Dict[str, Any], pred_path: Path) -> Tuple[int, Dict[str, Any]]:
    try:
        pred = load_strict_json(pred_path)
    except SchemaViolation as exc:
        return 0, {"pass": False, "schema_error": _scrub(str(exc))}

    if not isinstance(pred, dict) or set(pred.keys()) != {"tablets"}:
        return 0, {"pass": False, "schema_error": "Top-level key must be {'tablets'}"}

    pred_tabs, gt_tabs = pred["tablets"], gt["tablets"]
    if not isinstance(pred_tabs, dict) or set(pred_tabs.keys()) != set(gt_tabs.keys()):
        return 0, {"pass": False, "schema_error": "Tablets keys must match tablet_01..tablet_08"}

    v_rel, v_min = Decimal(str(gt["vertical_rel_tolerance"])), Decimal(str(gt["vertical_min_abs_tolerance"]))
    h_rel, h_min = Decimal(str(gt["horizontal_rel_tolerance"])), Decimal(str(gt["horizontal_min_abs_tolerance"]))
    o_rel, o_min = Decimal(str(gt["oblique_rel_tolerance"])), Decimal(str(gt["oblique_min_abs_tolerance"]))
    w_rel, w_min = Decimal(str(gt["winkelhaken_rel_tolerance"])), Decimal(str(gt["winkelhaken_min_abs_tolerance"]))
    min_iou = Decimal(str(gt["target_sign_bbox_min_iou"]))
    sw_tol = Decimal(str(gt["target_sign_wedge_abs_tolerance"]))

    per_tab: Dict[str, Any] = {}
    all_ok, passed_n = True, 0

    for tid in sorted(gt_tabs.keys()):
        pi, gi = pred_tabs[tid], gt_tabs[tid]
        if not isinstance(pi, dict) or set(pi.keys()) != REQUIRED_ITEM_KEYS:
            return 0, {"pass": False, "schema_error": f"{tid}: invalid keys"}
        try:
            pv = _req_int(pi["vertical_wedge_count"], 0, f"{tid}.vertical")
            ph = _req_int(pi["horizontal_wedge_count"], 0, f"{tid}.horizontal")
            po = _req_int(pi["oblique_wedge_count"], 0, f"{tid}.oblique")
            pw = _req_int(pi["winkelhaken_count"], 0, f"{tid}.winkelhaken")
            pb = _req_bbox(pi["target_sign_bbox"], int(gi["width"]), int(gi["height"]))
            ps = _req_int(pi["target_sign_wedge_count"], 1, f"{tid}.target_sign_wedge_count")
        except SchemaViolation as exc:
            return 0, {"pass": False, "schema_error": _scrub(str(exc))}

        gv, gh = Decimal(int(gi["vertical_wedge_count"])), Decimal(int(gi["horizontal_wedge_count"]))
        go, gw = Decimal(int(gi["oblique_wedge_count"])), Decimal(int(gi["winkelhaken_count"]))
        gb = [Decimal(str(x)) for x in gi["target_sign_bbox"]]
        gs = Decimal(int(gi["target_sign_wedge_count"]))

        ok_v = abs(pv - gv) <= max(v_min, v_rel * gv)
        ok_h = abs(ph - gh) <= max(h_min, h_rel * gh)
        ok_o = abs(po - go) <= max(o_min, o_rel * go)
        ok_w = abs(pw - gw) <= max(w_min, w_rel * gw)
        ok_b, iou_f = _iou_ok(pb, gb, min_iou)
        ok_s = abs(ps - gs) <= sw_tol

        tok = ok_v and ok_h and ok_o and ok_w and ok_b and ok_s
        if tok:
            passed_n += 1
        else:
            all_ok = False
        per_tab[tid] = {
            "pass": tok,
            "checks": {
                "vertical_wedge_count": ok_v,
                "horizontal_wedge_count": ok_h,
                "oblique_wedge_count": ok_o,
                "winkelhaken_count": ok_w,
                "target_sign_bbox": ok_b,
                "target_sign_wedge_count": ok_s,
            },
            "target_sign_bbox_iou": iou_f,
        }

    reward = 1 if all_ok else 0
    return reward, {"pass": all_ok, "reward": reward, "tablets_passed": passed_n, "tablets_total": len(gt_tabs), "per_tablet": per_tab}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--reward", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    gt = json.loads(args.gt.read_text(encoding="utf-8"))
    try:
        reward, report = grade(gt, args.pred)
    except Exception as exc:
        reward, report = 0, {"pass": False, "internal_handled_error": _scrub(str(exc))}

    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{reward}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
