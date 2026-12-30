#!/usr/bin/env python3
"""Offline deterministic binary {0, 1} verifier for bio-root-crossing-topology-001."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import sys
from typing import Any

MAX_PRED_BYTES = 512 * 1024
MAX_NUMERIC_TOKEN_LEN = 64
MAX_DECIMAL_EXP = 200
LONG_DIGIT_RE = re.compile(r"\d{80,}")
INT_TOKEN_RE = re.compile(r"\A-?(?:0|[1-9][0-9]*)\Z")
EXPECTED_QUERY_FIELDS = {"collar_id", "branching_order", "insertion_depth_px", "collar_to_tip_px"}


@dataclass(frozen=True)
class ExactNumber:
    token: str
    dec: Decimal
    is_int_token: bool


def has_surrogate(s: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def parse_exact_number(token: str) -> ExactNumber:
    if len(token) > MAX_NUMERIC_TOKEN_LEN:
        raise ValueError("numeric literal exceeds maximum allowed token length")
    try:
        d = Decimal(token)
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid numeric literal: {exc}") from exc
    if not d.is_finite():
        raise ValueError("non-finite numeric literal rejected")
    if abs(d.adjusted()) > MAX_DECIMAL_EXP:
        raise ValueError("numeric literal exponent out of allowed bounds")
    return ExactNumber(token=token, dec=d, is_int_token=bool(INT_TOKEN_RE.fullmatch(token)))


def strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    seen_trimmed: set[str] = set()
    for key, val in pairs:
        if not isinstance(key, str) or has_surrogate(key):
            raise ValueError("invalid JSON object key")
        trimmed = key.strip()
        if key != trimmed:
            raise ValueError(f"whitespace-padded JSON object key rejected: {key!r}")
        if key in result or trimmed in seen_trimmed:
            raise ValueError(f"duplicate or whitespace-colliding JSON object key: {key!r}")
        if isinstance(val, str) and has_surrogate(val):
            raise ValueError(f"unpaired UTF-16 surrogate in string value for key {key!r}")
        result[key] = val
        seen_trimmed.add(trimmed)
    return result


def check_strings_recursively(obj: Any) -> None:
    if isinstance(obj, str):
        if has_surrogate(obj):
            raise ValueError("unpaired UTF-16 surrogate in JSON string")
    elif isinstance(obj, list):
        for item in obj:
            check_strings_recursively(item)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_strings_recursively(k)
            check_strings_recursively(v)


def reject_nonstandard_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON numeric constant rejected: {token!r}")


def to_strict_binary_int(val: Any, field_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, ExactNumber) or not val.is_int_token:
        raise ValueError(f"{field_name} must be integer 0 or 1")
    iv = int(val.token)
    if iv not in (0, 1):
        raise ValueError(f"{field_name} must be integer 0 or 1")
    return iv


def to_nonneg_decimal(val: Any, field_name: str) -> Decimal:
    if isinstance(val, bool) or not isinstance(val, ExactNumber):
        raise ValueError(f"{field_name} must be a finite JSON number")
    d = val.dec
    if not d.is_finite() or d < Decimal("0") or d > Decimal("1000000"):
        raise ValueError(f"{field_name} out of valid finite non-negative range")
    return d


def write_outputs(reward_path: Path, report_path: Path, report: dict[str, Any]) -> int:
    reward_val = 1 if report.get("passed") else 0
    report["reward"] = reward_val
    reward_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    reward_path.write_text(f"{reward_val}\n", encoding="utf-8")
    report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "task": report["task"],
                "passed": report["passed"],
                "reward": reward_val,
                "plates_all_ok": report["plates_all_ok"],
                "total_plates": report["total_plates"],
                "matched_queries": report["matched_queries"],
                "total_queries": report["total_queries"],
                "error": report["error"],
            },
            ensure_ascii=True,
        )
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, type=Path)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--reward", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    args = ap.parse_args()

    gt_raw = json.loads(args.gt.read_text(encoding="utf-8"), parse_float=Decimal)
    tol = Decimal(str(gt_raw["tolerance_px"]))
    gt_plates: dict[str, dict[str, dict[str, Any]]] = gt_raw["plates"]
    total_queries = sum(len(qs) for qs in gt_plates.values())

    report: dict[str, Any] = {
        "task": "vle/bio-root-crossing-topology-001",
        "valid_format": False,
        "passed": False,
        "reward": 0,
        "tolerance_px": float(tol),
        "total_plates": len(gt_plates),
        "plates_all_ok": 0,
        "per_plate_exact": {},
        "total_queries": total_queries,
        "matched_queries": 0,
        "collar_matches": 0,
        "order_matches": 0,
        "insertion_tol_matches": 0,
        "arc_len_tol_matches": 0,
        "max_insertion_err_px": None,
        "max_arc_len_err_px": None,
        "continuous_score": 0.0,
        "first_failure": None,
        "error": None,
    }

    if not args.pred.exists() or not args.pred.is_file():
        report["error"] = f"prediction file missing or not a regular file: {args.pred}"
        return write_outputs(args.reward, args.report, report)

    try:
        raw_bytes = args.pred.read_bytes()
    except OSError as exc:
        report["error"] = f"failed to read prediction file: {exc}"
        return write_outputs(args.reward, args.report, report)

    if len(raw_bytes) == 0:
        report["error"] = "prediction file is empty"
        return write_outputs(args.reward, args.report, report)
    if len(raw_bytes) > MAX_PRED_BYTES:
        report["error"] = f"prediction file exceeds {MAX_PRED_BYTES} byte limit"
        return write_outputs(args.reward, args.report, report)

    try:
        raw_text = raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        report["error"] = f"invalid UTF-8 in prediction file: {exc}"
        return write_outputs(args.reward, args.report, report)

    if LONG_DIGIT_RE.search(raw_text):
        report["error"] = "excessively long numeric literal rejected"
        return write_outputs(args.reward, args.report, report)

    try:
        pred_data = json.loads(
            raw_text,
            object_pairs_hook=strict_object_pairs,
            parse_float=parse_exact_number,
            parse_int=parse_exact_number,
            parse_constant=reject_nonstandard_constant,
        )
        check_strings_recursively(pred_data)
    except Exception as exc:
        report["error"] = f"invalid JSON: {exc}"
        return write_outputs(args.reward, args.report, report)

    if not isinstance(pred_data, dict) or set(pred_data.keys()) != {"plates"}:
        report["error"] = "top-level JSON must be an object with the exact single key 'plates'"
        return write_outputs(args.reward, args.report, report)

    pred_plates = pred_data["plates"]
    if not isinstance(pred_plates, dict) or set(pred_plates.keys()) != set(gt_plates.keys()):
        report["error"] = f"'plates' must be an object with exact keys {sorted(gt_plates.keys())}"
        return write_outputs(args.reward, args.report, report)

    parsed_preds: dict[tuple[str, str], tuple[str, int, Decimal, Decimal]] = {}
    for pid in sorted(gt_plates.keys()):
        gt_qs = gt_plates[pid]
        p_qs = pred_plates[pid]
        if not isinstance(p_qs, dict) or set(p_qs.keys()) != set(gt_qs.keys()):
            report["error"] = f"{pid} must be an object with exact query keys {sorted(gt_qs.keys())}"
            return write_outputs(args.reward, args.report, report)
        for qid in sorted(gt_qs.keys()):
            rec = p_qs[qid]
            if not isinstance(rec, dict) or set(rec.keys()) != EXPECTED_QUERY_FIELDS:
                report["error"] = f"{pid}.{qid} must be an object with exact keys {sorted(EXPECTED_QUERY_FIELDS)}"
                return write_outputs(args.reward, args.report, report)

            cid = rec["collar_id"]
            if not isinstance(cid, str) or not re.fullmatch(r"C[1-9][0-9]*", cid):
                report["error"] = f"{pid}.{qid}.collar_id must be a valid collar ID string 'C1'..'CK'"
                return write_outputs(args.reward, args.report, report)

            try:
                bord = to_strict_binary_int(rec["branching_order"], f"{pid}.{qid}.branching_order")
                ins_d = to_nonneg_decimal(rec["insertion_depth_px"], f"{pid}.{qid}.insertion_depth_px")
                len_d = to_nonneg_decimal(rec["collar_to_tip_px"], f"{pid}.{qid}.collar_to_tip_px")
            except ValueError as exc:
                report["error"] = str(exc)
                return write_outputs(args.reward, args.report, report)

            parsed_preds[(pid, qid)] = (cid, bord, ins_d, len_d)

    report["valid_format"] = True
    matched_q = 0
    plates_ok = 0
    per_plate: dict[str, dict[str, Any]] = {}
    c_ok_cnt = 0
    o_ok_cnt = 0
    i_ok_cnt = 0
    l_ok_cnt = 0
    max_ins_err = Decimal("0")
    max_len_err = Decimal("0")

    for pid in sorted(gt_plates.keys()):
        plate_q_tot = len(gt_plates[pid])
        plate_q_ok = 0
        for qid in sorted(gt_plates[pid].keys(), key=lambda k: int(k[1:])):
            g = gt_plates[pid][qid]
            g_cid = str(g["collar_id"])
            g_ord = int(g["branching_order"])
            g_ins = Decimal(str(g["insertion_depth_px"]))
            g_len = Decimal(str(g["collar_to_tip_px"]))

            p_cid, p_ord, p_ins, p_len = parsed_preds[(pid, qid)]
            ins_err = abs(p_ins - g_ins)
            len_err = abs(p_len - g_len)
            if ins_err > max_ins_err:
                max_ins_err = ins_err
            if len_err > max_len_err:
                max_len_err = len_err

            c_ok = p_cid == g_cid
            o_ok = p_ord == g_ord
            i_ok = ins_err <= tol
            l_ok = len_err <= tol

            c_ok_cnt += int(c_ok)
            o_ok_cnt += int(o_ok)
            i_ok_cnt += int(i_ok)
            l_ok_cnt += int(l_ok)

            if c_ok and o_ok and i_ok and l_ok:
                matched_q += 1
                plate_q_ok += 1
            elif report["first_failure"] is None:
                report["first_failure"] = {
                    "plate": pid,
                    "query": qid,
                    "gt": {
                        "collar_id": g_cid,
                        "branching_order": g_ord,
                        "insertion_depth_px": str(g_ins),
                        "collar_to_tip_px": str(g_len),
                    },
                    "pred": {
                        "collar_id": p_cid,
                        "branching_order": p_ord,
                        "insertion_depth_px": str(p_ins),
                        "collar_to_tip_px": str(p_len),
                    },
                    "insertion_err_px": str(ins_err),
                    "arc_len_err_px": str(len_err),
                }
        all_plate_ok = plate_q_ok == plate_q_tot
        if all_plate_ok:
            plates_ok += 1
        per_plate[pid] = {
            "matched_queries": plate_q_ok,
            "total_queries": plate_q_tot,
            "exact": all_plate_ok,
        }

    report["plates_all_ok"] = plates_ok
    report["per_plate_exact"] = per_plate
    report["matched_queries"] = matched_q
    report["collar_matches"] = c_ok_cnt
    report["order_matches"] = o_ok_cnt
    report["insertion_tol_matches"] = i_ok_cnt
    report["arc_len_tol_matches"] = l_ok_cnt
    report["max_insertion_err_px"] = float(round(max_ins_err, 4))
    report["max_arc_len_err_px"] = float(round(max_len_err, 4))
    report["continuous_score"] = round(matched_q / float(total_queries), 6)
    report["passed"] = bool(matched_q == total_queries)
    return write_outputs(args.reward, args.report, report)


if __name__ == "__main__":
    sys.exit(main())
