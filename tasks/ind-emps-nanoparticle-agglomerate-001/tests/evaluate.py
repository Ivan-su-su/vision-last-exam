#!/usr/bin/env python3
"""Strict deterministic verifier for ind-emps-nanoparticle-agglomerate-001."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Tuple

MAX_NUM_TOKEN_LEN = 64
INT_RE = re.compile(r"^[+-]?\d+$")
REQUIRED_ITEM_KEYS = {
    "unclipped_particle_count",
    "scale_nm_per_px",
    "d10_nm",
    "d50_nm",
    "d90_nm",
}


class SchemaViolation(Exception):
    """Raised when prediction JSON violates strict schema or encoding rules."""


class ExactNumber:
    """Exact Decimal wrapper preserving integer vs floating-point token distinction."""

    __slots__ = ("val", "is_int")

    def __init__(self, raw: str, is_int: bool) -> None:
        if len(raw) > MAX_NUM_TOKEN_LEN:
            raise SchemaViolation(f"Numeric token exceeds {MAX_NUM_TOKEN_LEN} chars")
        try:
            d = Decimal(raw)
        except (InvalidOperation, DecimalException) as exc:
            raise SchemaViolation(f"Invalid numeric token: {raw!r}") from exc
        if not d.is_finite() or abs(d.adjusted()) > 200:
            raise SchemaViolation(f"Non-finite or out-of-range numeric exponent: {raw!r}")
        try:
            fval = float(d)
        except (OverflowError, ValueError) as exc:
            raise SchemaViolation(f"Numeric magnitude overflows IEEE-754 float: {raw!r}") from exc
        if not math.isfinite(fval):
            raise SchemaViolation(f"Numeric value is non-finite in IEEE-754 float: {raw!r}")
        self.val = d
        self.is_int = is_int


def _contains_surrogate(s: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def _scrub_text(s: str) -> str:
    return "".join("\ufffd" if 0xD800 <= ord(ch) <= 0xDFFF else ch for ch in s)


def _parse_int_token(token: str) -> ExactNumber:
    if not INT_RE.match(token):
        raise SchemaViolation("Invalid integer token")
    return ExactNumber(token, is_int=True)


def _parse_float_token(token: str) -> ExactNumber:
    return ExactNumber(token, is_int=False)


def _reject_constant(token: str) -> Any:
    raise SchemaViolation(f"Non-standard JSON constant {token!r} is forbidden")


def _strict_object_pairs_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    seen_stripped: set[str] = set()
    for k, v in pairs:
        if not isinstance(k, str) or _contains_surrogate(k):
            raise SchemaViolation("Invalid or surrogate-containing JSON key")
        if k != k.strip() or not k:
            raise SchemaViolation(f"Whitespace-padded or empty JSON key: {k!r}")
        if k in out or k.strip() in seen_stripped:
            raise SchemaViolation(f"Duplicate or whitespace-colliding JSON key: {k!r}")
        seen_stripped.add(k.strip())
        out[k] = v
    return out


def _check_no_surrogates(obj: Any) -> None:
    if isinstance(obj, str) and _contains_surrogate(obj):
        raise SchemaViolation("Unpaired UTF-16 surrogate in string value")
    elif isinstance(obj, list):
        for item in obj:
            _check_no_surrogates(item)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if _contains_surrogate(k):
                raise SchemaViolation("Unpaired UTF-16 surrogate in dict key")
            _check_no_surrogates(v)


def strict_load_json(path: Path) -> Any:
    if not path.is_file():
        raise SchemaViolation("Prediction file does not exist or is not a regular file")
    raw_bytes = path.read_bytes()
    if not raw_bytes or not raw_bytes.strip():
        raise SchemaViolation("Prediction file is empty")
    if len(raw_bytes) > 2 * 1024 * 1024:
        raise SchemaViolation("Prediction file exceeds 2 MiB size limit")
    try:
        raw_text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SchemaViolation("Prediction file is not valid UTF-8") from exc
    try:
        parsed = json.loads(
            raw_text,
            parse_int=_parse_int_token,
            parse_float=_parse_float_token,
            parse_constant=_reject_constant,
            object_pairs_hook=_strict_object_pairs_hook,
        )
    except SchemaViolation:
        raise
    except Exception as exc:
        raise SchemaViolation(f"Malformed JSON: {exc}") from exc
    _check_no_surrogates(parsed)
    return parsed


def grade(gt: Dict[str, Any], pred_path: Path) -> Tuple[int, Dict[str, Any]]:
    try:
        pred = strict_load_json(pred_path)
    except SchemaViolation as exc:
        return 0, {"pass": False, "error": _scrub_text(str(exc))}

    if not isinstance(pred, dict) or set(pred.keys()) != {"micrographs"}:
        return 0, {"pass": False, "error": "Top-level JSON must have exact key 'micrographs'"}

    gt_mics: Dict[str, Any] = gt["micrographs"]
    expected_ids = set(gt_mics.keys())
    pred_mics = pred["micrographs"]
    if not isinstance(pred_mics, dict) or set(pred_mics.keys()) != expected_ids:
        return 0, {"pass": False, "error": "micrographs must have exact keys micrograph_01..micrograph_12"}

    count_rel_tol = Decimal(str(gt["count_rel_tolerance"]))
    count_min_tol = Decimal(str(gt["count_min_abs_tolerance"]))
    scale_rel_tol = Decimal(str(gt["scale_rel_tolerance"]))
    diam_rel_tol = Decimal(str(gt["diameter_rel_tolerance"]))

    for mid in sorted(expected_ids):
        pm = pred_mics[mid]
        if not isinstance(pm, dict) or set(pm.keys()) != REQUIRED_ITEM_KEYS:
            return 0, {"pass": False, "error": f"micrographs[{mid}] has invalid keys"}
        cnt = pm["unclipped_particle_count"]
        if isinstance(cnt, bool) or not isinstance(cnt, ExactNumber) or not cnt.is_int or cnt.val <= Decimal("0"):
            return 0, {"pass": False, "error": f"micrographs[{mid}].unclipped_particle_count must be a positive int"}
        for fk in ("scale_nm_per_px", "d10_nm", "d50_nm", "d90_nm"):
            fv = pm[fk]
            if isinstance(fv, bool) or not isinstance(fv, ExactNumber) or fv.val <= Decimal("0"):
                return 0, {"pass": False, "error": f"micrographs[{mid}].{fk} must be a positive finite number"}
        if not (pm["d10_nm"].val <= pm["d50_nm"].val <= pm["d90_nm"].val):
            return 0, {"pass": False, "error": f"micrographs[{mid}] violates d10_nm <= d50_nm <= d90_nm"}

    panels_exact = 0
    subchecks_passed = 0
    max_count_norm_err = Decimal("0")
    max_scale_rel_err = Decimal("0")
    max_diam_rel_err = Decimal("0")
    per_micrograph: Dict[str, Any] = {}
    all_passed = True

    for mid in sorted(expected_ids):
        pm, gm = pred_mics[mid], gt_mics[mid]
        g_cnt = Decimal(str(gm["unclipped_particle_count"]))
        c_tol = max(count_min_tol, count_rel_tol * g_cnt)
        c_err = abs(pm["unclipped_particle_count"].val - g_cnt)
        cnt_ok = c_err <= c_tol
        max_count_norm_err = max(max_count_norm_err, c_err / c_tol)

        g_sc = Decimal(str(gm["scale_nm_per_px"]))
        s_err = abs(pm["scale_nm_per_px"].val - g_sc)
        sc_ok = s_err <= (scale_rel_tol * g_sc)
        max_scale_rel_err = max(max_scale_rel_err, s_err / g_sc)

        q_ok: Dict[str, bool] = {}
        for qk in ("d10_nm", "d50_nm", "d90_nm"):
            g_q = Decimal(str(gm[qk]))
            q_err = abs(pm[qk].val - g_q)
            q_ok[qk] = q_err <= (diam_rel_tol * g_q)
            max_diam_rel_err = max(max_diam_rel_err, q_err / g_q)

        checks = [cnt_ok, sc_ok, q_ok["d10_nm"], q_ok["d50_nm"], q_ok["d90_nm"]]
        subchecks_passed += sum(1 for x in checks if x)
        panel_ok = all(checks)
        if panel_ok:
            panels_exact += 1
        else:
            all_passed = False

        per_micrograph[mid] = {
            "panel_pass": panel_ok,
            "count_ok": cnt_ok,
            "scale_ok": sc_ok,
            "d10_ok": q_ok["d10_nm"],
            "d50_ok": q_ok["d50_nm"],
            "d90_ok": q_ok["d90_nm"],
        }

    report: Dict[str, Any] = {
        "pass": all_passed,
        "micrographs_exact": f"{panels_exact}/{len(expected_ids)}",
        "subchecks_passed": f"{subchecks_passed}/{len(expected_ids) * 5}",
        "max_count_tol_ratio": f"{float(max_count_norm_err):.4f}",
        "max_scale_rel_error": f"{float(max_scale_rel_err):.4f}",
        "max_diameter_rel_error": f"{float(max_diam_rel_err):.4f}",
        "per_micrograph": per_micrograph,
    }
    return (1 if all_passed else 0), report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ind-emps-nanoparticle-agglomerate-001")
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--reward", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    gt = json.loads(args.gt.read_text(encoding="utf-8"))
    try:
        reward, report = grade(gt, args.pred)
    except DecimalException as exc:
        reward, report = 0, {"pass": False, "error": f"Decimal arithmetic overflow/error: {exc}"}

    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{reward}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
