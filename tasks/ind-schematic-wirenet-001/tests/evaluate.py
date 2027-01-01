#!/usr/bin/env python3
"""Strict deterministic verifier for ind-schematic-wirenet-001."""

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
VALID_PROBES = {f"P{i}" for i in range(1, 15)}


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
        if not d.is_finite():
            raise SchemaViolation("Non-finite numeric value is forbidden")
        if abs(d.adjusted()) > 200:
            raise SchemaViolation(f"Numeric exponent out of range: {raw!r}")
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
        if k in out:
            raise SchemaViolation(f"Duplicate JSON key: {k!r}")
        ks = k.strip()
        if ks in seen_stripped:
            raise SchemaViolation(f"Whitespace-colliding JSON key: {k!r}")
        seen_stripped.add(ks)
        out[k] = v
    return out


def _check_no_surrogates(obj: Any) -> None:
    if isinstance(obj, str):
        if _contains_surrogate(obj):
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

    if not isinstance(pred, dict) or set(pred.keys()) != {"sheets"}:
        return 0, {"pass": False, "error": "Top-level JSON must be an object with exact key 'sheets'"}

    gt_sheets: Dict[str, Any] = gt["sheets"]
    expected_sheet_ids = set(gt_sheets.keys())
    pred_sheets = pred["sheets"]
    if not isinstance(pred_sheets, dict) or set(pred_sheets.keys()) != expected_sheet_ids:
        return 0, {
            "pass": False,
            "error": "sheets must be an object with exact keys sheet_01..sheet_08",
        }

    xov_tol = Decimal(str(gt["crossover_count_tolerance"]))
    len_tol = Decimal(str(gt["path_length_tolerance_px"]))

    clusters_exact_count = 0
    xov_ok_count = 0
    len_ok_count = 0
    total_gt_pairs = 0
    max_xov_err = Decimal("0")
    max_len_err = Decimal("0")
    sheet_summaries: Dict[str, Any] = {}

    all_passed = True

    for sid in sorted(expected_sheet_ids):
        ps = pred_sheets[sid]
        gs = gt_sheets[sid]
        if not isinstance(ps, dict) or set(ps.keys()) != {"net_clusters", "connected_pair_paths"}:
            return 0, {
                "pass": False,
                "error": f"sheets[{sid}] must have exact keys ['connected_pair_paths', 'net_clusters']",
            }

        # 1. Validate net_clusters schema & canonical partition of P1..P14
        p_clusters = ps["net_clusters"]
        if not isinstance(p_clusters, list) or len(p_clusters) == 0:
            return 0, {"pass": False, "error": f"sheets[{sid}].net_clusters must be a non-empty list"}

        seen_probes: List[str] = []
        first_elems: List[str] = []
        expected_pairs_from_pred: List[Tuple[str, str]] = []

        for c_idx, cl in enumerate(p_clusters):
            if not isinstance(cl, list) or len(cl) == 0:
                return 0, {
                    "pass": False,
                    "error": f"sheets[{sid}].net_clusters[{c_idx}] must be a non-empty list",
                }
            for item in cl:
                if not isinstance(item, str) or item not in VALID_PROBES:
                    return 0, {
                        "pass": False,
                        "error": f"Invalid probe ID in sheets[{sid}].net_clusters[{c_idx}]",
                    }
            if cl != sorted(cl) or len(set(cl)) != len(cl):
                return 0, {
                    "pass": False,
                    "error": f"sheets[{sid}].net_clusters[{c_idx}] must be sorted ascending without duplicates",
                }
            first_elems.append(cl[0])
            seen_probes.extend(cl)
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    expected_pairs_from_pred.append((cl[i], cl[j]))

        if len(seen_probes) != len(VALID_PROBES) or set(seen_probes) != VALID_PROBES:
            return 0, {
                "pass": False,
                "error": f"sheets[{sid}].net_clusters must partition P1..P14 without omissions or duplicates",
            }
        if first_elems != sorted(first_elems):
            return 0, {
                "pass": False,
                "error": f"sheets[{sid}].net_clusters must be sorted ascending by each cluster's first probe ID",
            }

        expected_pairs_from_pred.sort()

        # 2. Validate connected_pair_paths schema and consistency with predicted net_clusters
        p_paths = ps["connected_pair_paths"]
        if not isinstance(p_paths, list):
            return 0, {
                "pass": False,
                "error": f"sheets[{sid}].connected_pair_paths must be a list",
            }

        parsed_pred_paths: Dict[Tuple[str, str], Tuple[Decimal, Decimal]] = {}
        listed_pairs: List[Tuple[str, str]] = []
        for p_idx, pobj in enumerate(p_paths):
            if not isinstance(pobj, dict) or set(pobj.keys()) != {
                "source",
                "target",
                "crossover_count",
                "path_length_px",
            }:
                return 0, {
                    "pass": False,
                    "error": f"sheets[{sid}].connected_pair_paths[{p_idx}] has invalid keys",
                }
            src = pobj["source"]
            dst = pobj["target"]
            xc = pobj["crossover_count"]
            pl = pobj["path_length_px"]

            if not isinstance(src, str) or not isinstance(dst, str) or src not in VALID_PROBES or dst not in VALID_PROBES or not (src < dst):
                return 0, {
                    "pass": False,
                    "error": f"sheets[{sid}].connected_pair_paths[{p_idx}] must have valid source < target in P1..P14",
                }
            if isinstance(xc, bool) or not isinstance(xc, ExactNumber) or not xc.is_int or xc.val < Decimal("0"):
                return 0, {
                    "pass": False,
                    "error": f"sheets[{sid}].connected_pair_paths[{p_idx}].crossover_count must be a non-negative integer",
                }
            if isinstance(pl, bool) or not isinstance(pl, ExactNumber) or pl.val <= Decimal("0"):
                return 0, {
                    "pass": False,
                    "error": f"sheets[{sid}].connected_pair_paths[{p_idx}].path_length_px must be a positive number",
                }
            listed_pairs.append((src, dst))
            parsed_pred_paths[(src, dst)] = (xc.val, pl.val)

        if listed_pairs != expected_pairs_from_pred:
            return 0, {
                "pass": False,
                "error": f"sheets[{sid}].connected_pair_paths pairs must match all intra-cluster pairs of net_clusters in sorted (source, target) order",
            }

        # 3. Grade against GT for this sheet
        g_clusters = gs["net_clusters"]
        g_paths = gs["connected_pair_paths"]
        total_gt_pairs += len(g_paths)

        cl_exact = (p_clusters == g_clusters)
        if cl_exact:
            clusters_exact_count += 1
        else:
            all_passed = False

        sheet_xov_ok = cl_exact
        sheet_len_ok = cl_exact
        for gobj in g_paths:
            pair_key = (gobj["source"], gobj["target"])
            g_xc = Decimal(str(gobj["crossover_count"]))
            g_pl = Decimal(str(gobj["path_length_px"]))
            if pair_key not in parsed_pred_paths:
                sheet_xov_ok = False
                sheet_len_ok = False
                all_passed = False
                continue
            p_xc, p_pl = parsed_pred_paths[pair_key]
            err_xc = abs(p_xc - g_xc)
            err_pl = abs(p_pl - g_pl)
            if err_xc > max_xov_err:
                max_xov_err = err_xc
            if err_pl > max_len_err:
                max_len_err = err_pl
            if err_xc <= xov_tol:
                xov_ok_count += 1
            else:
                sheet_xov_ok = False
                all_passed = False
            if err_pl <= len_tol:
                len_ok_count += 1
            else:
                sheet_len_ok = False
                all_passed = False

        sheet_summaries[sid] = {
            "net_clusters_exact": cl_exact,
            "crossover_counts_ok": sheet_xov_ok,
            "path_lengths_ok": sheet_len_ok,
        }

    report: Dict[str, Any] = {
        "pass": all_passed,
        "sheets_clusters_exact": f"{clusters_exact_count}/{len(expected_sheet_ids)}",
        "pairs_crossover_ok": f"{xov_ok_count}/{total_gt_pairs}",
        "pairs_path_length_ok": f"{len_ok_count}/{total_gt_pairs}",
        "max_crossover_error": str(max_xov_err),
        "crossover_count_tolerance": str(xov_tol),
        "max_path_length_error_px": str(max_len_err),
        "path_length_tolerance_px": str(len_tol),
        "per_sheet": sheet_summaries,
    }
    return (1 if all_passed else 0), report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ind-schematic-wirenet-001")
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
