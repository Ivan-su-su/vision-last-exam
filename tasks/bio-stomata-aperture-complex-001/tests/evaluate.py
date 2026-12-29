#!/usr/bin/env python3
"""Strict deterministic verifier for bio-stomata-aperture-complex-001."""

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
    "unclipped_stomata_count",
    "open_pore_stomata_count",
    "median_guard_to_complex_ratio",
    "mean_open_pore_to_complex_pct",
    "dominant_stomatal_axis_deg",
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


def _req_int(val: Any, min_val: int, max_val: int | None, name: str) -> Decimal:
    if isinstance(val, bool) or not isinstance(val, ExactNumber) or not val.is_int:
        raise SchemaViolation(f"{name} must be a strict JSON integer")
    if val.val < Decimal(min_val):
        raise SchemaViolation(f"{name} < {min_val}")
    if max_val is not None and val.val > Decimal(max_val):
        raise SchemaViolation(f"{name} > {max_val}")
    return val.val


def _req_num(val: Any, lo: Decimal, hi: Decimal, hi_inclusive: bool, name: str) -> Decimal:
    if isinstance(val, bool) or not isinstance(val, ExactNumber):
        raise SchemaViolation(f"{name} must be a finite JSON number")
    if val.val < lo or (val.val > hi if hi_inclusive else val.val >= hi):
        raise SchemaViolation(f"{name} out of domain bounds")
    return val.val


def _axial_err_deg(pred_deg: Decimal, gt_deg: Decimal) -> Decimal:
    diff = abs(pred_deg - gt_deg)
    return min(diff, Decimal(180) - diff)


def grade(gt: Dict[str, Any], pred_path: Path) -> Tuple[int, Dict[str, Any]]:
    try:
        pred = load_strict_json(pred_path)
    except SchemaViolation as exc:
        return 0, {"pass": False, "schema_error": _scrub(str(exc))}

    if not isinstance(pred, dict) or set(pred.keys()) != {"micrographs"}:
        return 0, {"pass": False, "schema_error": "Top-level key must be {'micrographs'}"}

    pred_mics, gt_mics = pred["micrographs"], gt["micrographs"]
    if not isinstance(pred_mics, dict) or set(pred_mics.keys()) != set(gt_mics.keys()):
        return 0, {"pass": False, "schema_error": "Micrograph keys must match micrograph_01..micrograph_12"}

    c_rel = Decimal(str(gt["stomata_count_rel_tolerance"]))
    c_min = Decimal(str(gt["stomata_count_min_abs_tolerance"]))
    o_rel = Decimal(str(gt["open_pore_count_rel_tolerance"]))
    o_min = Decimal(str(gt["open_pore_count_min_abs_tolerance"]))
    g_tol = Decimal(str(gt["guard_ratio_abs_tolerance"]))
    p_rel = Decimal(str(gt["pore_pct_rel_tolerance"]))
    p_min = Decimal(str(gt["pore_pct_min_abs_tolerance"]))
    a_tol = Decimal(str(gt["axis_deg_abs_tolerance"]))

    per_mic: Dict[str, Any] = {}
    all_ok, passed_n = True, 0

    for mid in sorted(gt_mics.keys()):
        pi, gi = pred_mics[mid], gt_mics[mid]
        if not isinstance(pi, dict) or set(pi.keys()) != REQUIRED_ITEM_KEYS:
            return 0, {"pass": False, "schema_error": f"{mid}: invalid keys"}
        try:
            pc = _req_int(pi["unclipped_stomata_count"], 1, None, f"{mid}.unclipped_stomata_count")
            po = _req_int(pi["open_pore_stomata_count"], 0, int(pc), f"{mid}.open_pore_stomata_count")
            pg = _req_num(pi["median_guard_to_complex_ratio"], Decimal("0.0001"), Decimal(1), True, f"{mid}.guard_ratio")
            pp = _req_num(pi["mean_open_pore_to_complex_pct"], Decimal(0), Decimal(100), True, f"{mid}.pore_pct")
            pa = _req_num(pi["dominant_stomatal_axis_deg"], Decimal(0), Decimal(180), False, f"{mid}.axis_deg")
        except SchemaViolation as exc:
            return 0, {"pass": False, "schema_error": _scrub(str(exc))}

        gc = Decimal(int(gi["unclipped_stomata_count"]))
        go = Decimal(int(gi["open_pore_stomata_count"]))
        gg = Decimal(str(gi["median_guard_to_complex_ratio"]))
        gp = Decimal(str(gi["mean_open_pore_to_complex_pct"]))
        ga = Decimal(str(gi["dominant_stomatal_axis_deg"]))

        ok_c = abs(pc - gc) <= max(c_min, c_rel * gc)
        ok_o = abs(po - go) <= max(o_min, o_rel * go)
        ok_g = abs(pg - gg) <= g_tol
        ok_p = abs(pp - gp) <= max(p_min, p_rel * gp)
        ax_err = _axial_err_deg(pa, ga)
        ok_a = ax_err <= a_tol

        mok = ok_c and ok_o and ok_g and ok_p and ok_a
        if mok:
            passed_n += 1
        else:
            all_ok = False
        per_mic[mid] = {
            "pass": mok,
            "checks": {
                "unclipped_stomata_count": ok_c,
                "open_pore_stomata_count": ok_o,
                "median_guard_to_complex_ratio": ok_g,
                "mean_open_pore_to_complex_pct": ok_p,
                "dominant_stomatal_axis_deg": ok_a,
            },
            "axial_error_deg": round(float(ax_err), 4),
        }

    reward = 1 if all_ok else 0
    return reward, {
        "pass": all_ok,
        "reward": reward,
        "micrographs_passed": passed_n,
        "micrographs_total": len(gt_mics),
        "per_micrograph": per_mic,
    }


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
