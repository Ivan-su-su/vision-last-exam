#!/usr/bin/env python3
"""Deterministic binary verifier for med-metaphase-karyotype-001."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys
from typing import Any

VALID_CLASSES = ("hypodiploid", "euploid", "hyperdiploid", "polyploid")
SPREAD_IDS = tuple(f"spread_{i:02d}" for i in range(1, 15))
MAX_INT_DIGITS = 12
MAX_ABS_DECIMAL = Decimal("1000000000")


def has_surrogate(s: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in s)


def is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def strict_parse_int(token: str) -> int:
    digits = token.lstrip("+-")
    if len(digits) > MAX_INT_DIGITS:
        raise ValueError("integer literal exceeds maximum digit length")
    return int(token, 10)


def strict_parse_float(token: str) -> Decimal:
    if len(token) > 64:
        raise ValueError("float literal exceeds maximum token length")
    d = Decimal(token)
    if not d.is_finite() or abs(d) > MAX_ABS_DECIMAL:
        raise ValueError("non-finite or out-of-range float literal")
    return d


def strict_parse_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant forbidden: {token!r}")


def strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seen_raw: set[str] = set()
    seen_stripped: set[str] = set()
    for k, v in pairs:
        if not isinstance(k, str) or has_surrogate(k):
            raise ValueError("invalid or surrogate JSON object key")
        ks = k.strip()
        if k != ks:
            raise ValueError(f"whitespace-padded JSON key forbidden: {k!r}")
        if k in seen_raw or ks in seen_stripped:
            raise ValueError(f"duplicate or colliding JSON key forbidden: {k!r}")
        seen_raw.add(k)
        seen_stripped.add(ks)
        out[k] = v
    return out


def check_no_surrogates(obj: Any) -> None:
    if isinstance(obj, str):
        if has_surrogate(obj):
            raise ValueError("unpaired UTF-16 surrogate in string value")
    elif isinstance(obj, list):
        for item in obj:
            check_no_surrogates(item)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and has_surrogate(k):
                raise ValueError("unpaired UTF-16 surrogate in key")
            check_no_surrogates(v)


def strict_load_answer(answer_path: Path) -> dict[str, Any]:
    if not answer_path.is_file() or answer_path.is_dir():
        raise FileNotFoundError(f"answer file missing or not a regular file: {answer_path}")
    raw_bytes = answer_path.read_bytes()
    if not raw_bytes or len(raw_bytes) > 2 * 1024 * 1024:
        raise ValueError("answer file is empty or exceeds 2 MiB size limit")
    raw_text = raw_bytes.decode("utf-8", errors="strict")
    if not raw_text.strip():
        raise ValueError("answer file contains only whitespace")
    parsed = json.loads(
        raw_text,
        object_pairs_hook=strict_object_pairs_hook,
        parse_int=strict_parse_int,
        parse_float=strict_parse_float,
        parse_constant=strict_parse_constant,
    )
    if not isinstance(parsed, dict):
        raise ValueError(f"top-level JSON value must be an object, got {type(parsed).__name__}")
    check_no_surrogates(parsed)
    return parsed


def iscn_class_of_count(n: int) -> str:
    if n <= 45:
        return "hypodiploid"
    if n == 46:
        return "euploid"
    if n <= 68:
        return "hyperdiploid"
    return "polyploid"


def to_strict_decimal(val: Any) -> Decimal | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        d = Decimal(val)
        return d if abs(d) <= MAX_ABS_DECIMAL else None
    if isinstance(val, Decimal):
        return val if (val.is_finite() and abs(val) <= MAX_ABS_DECIMAL) else None
    return None


def grade_submission(pred: dict[str, Any], gt: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    failures: list[str] = []
    details: dict[str, Any] = {}

    expected_top_keys = {"spreads", "cohort_summary"}
    if set(pred.keys()) != expected_top_keys:
        extra = sorted(set(pred.keys()) - expected_top_keys)
        missing = sorted(expected_top_keys - set(pred.keys()))
        failures.append(f"top-level keys mismatch: missing={missing}, extra={extra}")
        return 0, {"failures": failures}

    pred_spreads = pred.get("spreads")
    pred_summary = pred.get("cohort_summary")
    if not isinstance(pred_spreads, dict):
        failures.append("spreads must be a JSON object")
        return 0, {"failures": failures}
    if not isinstance(pred_summary, dict):
        failures.append("cohort_summary must be a JSON object")
        return 0, {"failures": failures}

    if set(pred_spreads.keys()) != set(SPREAD_IDS):
        extra = sorted(set(pred_spreads.keys()) - set(SPREAD_IDS))
        missing = sorted(set(SPREAD_IDS) - set(pred_spreads.keys()))
        failures.append(f"spreads keys mismatch: missing={missing}, extra={extra}")
        return 0, {"failures": failures}

    gt_spreads = gt["spreads"]
    gt_summary = gt["cohort_summary"]
    tol_spread = Decimal(str(gt["tolerances"]["spread_chromosome_count_abs"]))
    tol_total = Decimal(str(gt["tolerances"]["total_chromosomes_abs"]))
    tol_mean = Decimal(str(gt["tolerances"]["mean_chromosomes_per_spread_abs"]))

    spread_checks: dict[str, Any] = {}
    count_pass_n = 0
    class_pass_n = 0

    for sid in SPREAD_IDS:
        entry = pred_spreads[sid]
        gt_entry = gt_spreads[sid]
        if not isinstance(entry, dict):
            failures.append(f"{sid}: value must be an object")
            continue
        req_skeys = {"chromosome_count", "ploidy_class"}
        if set(entry.keys()) != req_skeys:
            failures.append(f"{sid}: keys must be exactly {sorted(req_skeys)}, got {sorted(entry.keys())}")
            continue

        c_val = entry["chromosome_count"]
        p_val = entry["ploidy_class"]
        if not is_strict_int(c_val) or c_val < 0 or c_val > 500:
            failures.append(f"{sid}.chromosome_count must be an integer in [0, 500]")
            continue
        if not isinstance(p_val, str) or p_val not in VALID_CLASSES:
            failures.append(f"{sid}.ploidy_class must be one of {list(VALID_CLASSES)}")
            continue

        gt_c = int(gt_entry["chromosome_count"])
        gt_p = str(gt_entry["ploidy_class"])
        err_c = abs(Decimal(c_val) - Decimal(gt_c))
        c_ok = err_c <= tol_spread
        derived_p = iscn_class_of_count(c_val)
        consistent_ok = p_val == derived_p
        p_ok = (p_val == gt_p) and consistent_ok

        if c_ok:
            count_pass_n += 1
        else:
            failures.append(f"{sid}.chromosome_count={c_val} misses gt={gt_c} (|err|={err_c} > {tol_spread})")
        if p_ok:
            class_pass_n += 1
        else:
            failures.append(
                f"{sid}.ploidy_class={p_val!r} (derived from count={c_val}: {derived_p!r}) misses gt={gt_p!r}"
            )

        spread_checks[sid] = {
            "pred_count": c_val,
            "gt_count": gt_c,
            "abs_err": int(err_c),
            "count_ok": c_ok,
            "pred_class": p_val,
            "gt_class": gt_p,
            "consistent_with_pred_count": consistent_ok,
            "class_ok": p_ok,
        }

    details["spread_count_passed"] = f"{count_pass_n}/{len(SPREAD_IDS)}"
    details["spread_class_passed"] = f"{class_pass_n}/{len(SPREAD_IDS)}"
    details["spreads"] = spread_checks

    expected_sum_keys = {
        "total_chromosomes",
        "mean_chromosomes_per_spread",
        "class_counts",
        "aneuploid_or_polyploid_spread_ids",
        "top_3_highest_count_spreads",
    }
    if set(pred_summary.keys()) != expected_sum_keys:
        extra = sorted(set(pred_summary.keys()) - expected_sum_keys)
        missing = sorted(expected_sum_keys - set(pred_summary.keys()))
        failures.append(f"cohort_summary keys mismatch: missing={missing}, extra={extra}")
        details["failures"] = failures
        return 0, details

    # 1. total_chromosomes
    pred_tot = pred_summary["total_chromosomes"]
    gt_tot = int(gt_summary["total_chromosomes"])
    if not is_strict_int(pred_tot):
        failures.append("cohort_summary.total_chromosomes must be an integer")
    else:
        tot_err = abs(Decimal(pred_tot) - Decimal(gt_tot))
        details["total_chromosomes_err"] = int(tot_err)
        if tot_err > tol_total:
            failures.append(f"total_chromosomes={pred_tot} misses gt={gt_tot} (|err|={tot_err} > {tol_total})")

    # 2. mean_chromosomes_per_spread (exact Decimal inclusive tolerance comparison)
    pred_mean_dec = to_strict_decimal(pred_summary["mean_chromosomes_per_spread"])
    gt_mean_dec = Decimal(str(gt_summary["mean_chromosomes_per_spread"]))
    if pred_mean_dec is None:
        failures.append("cohort_summary.mean_chromosomes_per_spread must be a finite JSON number")
    else:
        mean_err = abs(pred_mean_dec - gt_mean_dec)
        details["mean_chromosomes_per_spread_err"] = str(mean_err)
        if mean_err > tol_mean:
            failures.append(
                f"mean_chromosomes_per_spread={pred_mean_dec} misses gt={gt_mean_dec} (|err|={mean_err} > {tol_mean})"
            )

    # 3. class_counts
    pred_cc = pred_summary["class_counts"]
    gt_cc = gt_summary["class_counts"]
    if not isinstance(pred_cc, dict) or set(pred_cc.keys()) != set(VALID_CLASSES):
        failures.append(f"cohort_summary.class_counts must be an object with exact keys {list(VALID_CLASSES)}")
    else:
        for cname in VALID_CLASSES:
            v = pred_cc[cname]
            gv = int(gt_cc[cname])
            if not is_strict_int(v) or v != gv:
                failures.append(f"class_counts.{cname}={v!r} misses gt={gv}")

    # 4. aneuploid_or_polyploid_spread_ids
    pred_aneu = pred_summary["aneuploid_or_polyploid_spread_ids"]
    gt_aneu = gt_summary["aneuploid_or_polyploid_spread_ids"]
    if not isinstance(pred_aneu, list) or not all(isinstance(x, str) for x in pred_aneu):
        failures.append("cohort_summary.aneuploid_or_polyploid_spread_ids must be a list of strings")
    elif pred_aneu != gt_aneu:
        failures.append(f"aneuploid_or_polyploid_spread_ids={pred_aneu} misses gt={gt_aneu}")

    # 5. top_3_highest_count_spreads
    pred_top3 = pred_summary["top_3_highest_count_spreads"]
    gt_top3 = gt_summary["top_3_highest_count_spreads"]
    if not isinstance(pred_top3, list) or len(pred_top3) != 3 or not all(isinstance(x, str) for x in pred_top3):
        failures.append("cohort_summary.top_3_highest_count_spreads must be a 3-element list of strings")
    elif pred_top3 != gt_top3:
        failures.append(f"top_3_highest_count_spreads={pred_top3} misses gt={gt_top3}")

    details["failures"] = failures
    reward = 1 if len(failures) == 0 else 0
    return reward, details


def write_outputs(log_dir: Path, reward: int, report: dict[str, Any]) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
    (log_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Grade med-metaphase-karyotype-001 submission.")
    parser.add_argument("--answer", required=True, type=Path)
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--log-dir", required=True, type=Path)
    args = parser.parse_args()

    try:
        gt = json.loads(args.gt.read_text(encoding="utf-8"))
        pred = strict_load_answer(args.answer)
        reward, details = grade_submission(pred, gt)
        report = {
            "task": "med-metaphase-karyotype-001",
            "reward": reward,
            "details": details,
        }
        write_outputs(args.log_dir, reward, report)
    except BaseException as exc:  # noqa: BLE001
        report = {
            "task": "med-metaphase-karyotype-001",
            "reward": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
        write_outputs(args.log_dir, 0, report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
