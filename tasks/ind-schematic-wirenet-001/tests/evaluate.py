#!/usr/bin/env python3
"""Strict deterministic verifier for ind-schematic-wirenet-001 (net_clusters ONLY)."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

MAX_NUM_TOKEN_LEN = 64
INT_RE = re.compile(r"^[+-]?\d+$")
VALID_PROBES = {f"P{i}" for i in range(1, 49)}


class SchemaViolation(Exception):
    """Raised when prediction JSON violates strict schema or encoding rules."""


class ExactNumber:
    """Exact Decimal wrapper rejecting non-finite or exponent-overflowing numeric tokens."""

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
    seen_stripped: Set[str] = set()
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


def _intra_cluster_pairs(clusters: List[List[str]]) -> Set[Tuple[str, str]]:
    pairs: Set[Tuple[str, str]] = set()
    for cl in clusters:
        for i in range(len(cl)):
            for j in range(i + 1, len(cl)):
                pairs.add((cl[i], cl[j]))
    return pairs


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

    clusters_exact_count = 0
    total_gt_clusters = 0
    total_exact_clusters = 0
    total_tp_pairs = 0
    total_pred_pairs = 0
    total_gt_pairs = 0
    sheet_summaries: Dict[str, Any] = {}
    all_passed = True

    for sid in sorted(expected_sheet_ids):
        ps = pred_sheets[sid]
        gs = gt_sheets[sid]
        if not isinstance(ps, dict) or set(ps.keys()) != {"net_clusters"}:
            return 0, {
                "pass": False,
                "error": f"sheets[{sid}] must be an object with exact key ['net_clusters']",
            }

        p_clusters = ps["net_clusters"]
        if not isinstance(p_clusters, list) or len(p_clusters) == 0:
            return 0, {"pass": False, "error": f"sheets[{sid}].net_clusters must be a non-empty list"}

        seen_probes: List[str] = []
        first_elems: List[str] = []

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

        if len(seen_probes) != len(VALID_PROBES) or set(seen_probes) != VALID_PROBES:
            return 0, {
                "pass": False,
                "error": f"sheets[{sid}].net_clusters must partition P1..P48 without omissions or duplicates",
            }
        if first_elems != sorted(first_elems):
            return 0, {
                "pass": False,
                "error": f"sheets[{sid}].net_clusters must be sorted ascending by each cluster's first probe ID",
            }

        g_clusters: List[List[str]] = gs["net_clusters"]
        cl_exact = (p_clusters == g_clusters)
        if cl_exact:
            clusters_exact_count += 1
        else:
            all_passed = False

        gt_cl_set = {tuple(c) for c in g_clusters}
        pred_cl_set = {tuple(c) for c in p_clusters}
        matched_cl = len(gt_cl_set & pred_cl_set)
        total_gt_clusters += len(g_clusters)
        total_exact_clusters += matched_cl

        g_pairs = _intra_cluster_pairs(g_clusters)
        p_pairs = _intra_cluster_pairs(p_clusters)
        tp = len(g_pairs & p_pairs)
        total_tp_pairs += tp
        total_pred_pairs += len(p_pairs)
        total_gt_pairs += len(g_pairs)

        prec = (tp / len(p_pairs)) if p_pairs else (1.0 if not g_pairs else 0.0)
        rec = (tp / len(g_pairs)) if g_pairs else 1.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

        sheet_summaries[sid] = {
            "net_clusters_exact": cl_exact,
            "exact_clusters": f"{matched_cl}/{len(g_clusters)}",
            "pred_cluster_count": len(p_clusters),
            "gt_cluster_count": len(g_clusters),
            "pairwise_tp": tp,
            "pairwise_pred": len(p_pairs),
            "pairwise_gt": len(g_pairs),
            "pairwise_precision": round(prec, 4),
            "pairwise_recall": round(rec, 4),
            "pairwise_f1": round(f1, 4),
        }

    overall_prec = (total_tp_pairs / total_pred_pairs) if total_pred_pairs else 0.0
    overall_rec = (total_tp_pairs / total_gt_pairs) if total_gt_pairs else 0.0
    overall_f1 = (
        (2.0 * overall_prec * overall_rec / (overall_prec + overall_rec))
        if (overall_prec + overall_rec) > 0.0
        else 0.0
    )

    report: Dict[str, Any] = {
        "pass": all_passed,
        "sheets_clusters_exact": f"{clusters_exact_count}/{len(expected_sheet_ids)}",
        "exact_clusters_total": f"{total_exact_clusters}/{total_gt_clusters}",
        "pairwise_intra_net_tp": f"{total_tp_pairs}/{total_gt_pairs}",
        "pairwise_precision": round(overall_prec, 4),
        "pairwise_recall": round(overall_rec, 4),
        "pairwise_f1": round(overall_f1, 4),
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
