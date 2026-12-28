#!/usr/bin/env python3
"""Strict deterministic verifier for vle/forensics-coin-dielink-001."""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
from pathlib import Path
from typing import Any

MAX_ANSWER_BYTES = 256 * 1024
COIN_IDS = tuple(f"coin_{i:02d}" for i in range(1, 19))
COIN_ID_SET = frozenset(COIN_IDS)
COIN_FIELDS = ("obverse_rep", "reverse_rep", "component_rep")
SUMMARY_FIELDS = (
    "distinct_obverse_dies",
    "distinct_reverse_dies",
    "connected_components",
    "max_component_size",
)


class SchemaValidationError(ValueError):
    """Raised when answer.json violates strict JSON or schema rules."""


def _reject_surrogates(text: str) -> None:
    for ch in text:
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF:
            raise SchemaValidationError("Unpaired UTF-16 surrogate in JSON string")


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    stripped_seen: set[str] = set()
    for key, val in pairs:
        if not isinstance(key, str):
            raise SchemaValidationError("Non-string JSON key")
        _reject_surrogates(key)
        if key != key.strip():
            raise SchemaValidationError(f"Whitespace-padded JSON key forbidden: {key!r}")
        if key in out or key in stripped_seen:
            raise SchemaValidationError(f"Duplicate JSON key forbidden: {key!r}")
        if isinstance(val, str):
            _reject_surrogates(val)
        out[key] = val
        stripped_seen.add(key)
    return out


def _reject_constant(token: str) -> Any:
    raise SchemaValidationError(f"Non-standard JSON constant forbidden: {token!r}")


def _strict_parse_int(token: str) -> int:
    if len(token) > 18:
        raise SchemaValidationError("Integer literal exceeds 18 digits")
    return int(token)


def _strict_parse_float(token: str) -> Decimal:
    # Any float in an integer-only schema is preserved as Decimal so type(v) is int rejects it cleanly.
    if len(token) > 64:
        raise SchemaValidationError("Float literal exceeds 64 chars")
    return Decimal(token)


def _scan_strings_for_surrogates(obj: Any) -> None:
    if isinstance(obj, str):
        _reject_surrogates(obj)
    elif isinstance(obj, list):
        for item in obj:
            _scan_strings_for_surrogates(item)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _reject_surrogates(k)
            _scan_strings_for_surrogates(v)


def load_strict_json(path: Path) -> Any:
    if not path.is_file():
        raise SchemaValidationError(f"Missing answer file: {path}")
    size = path.stat().st_size
    if size == 0:
        raise SchemaValidationError("Empty answer file")
    if size > MAX_ANSWER_BYTES:
        raise SchemaValidationError(f"Answer file exceeds {MAX_ANSWER_BYTES} bytes")
    raw_bytes = path.read_bytes()
    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SchemaValidationError(f"Invalid UTF-8 encoding: {exc}") from exc
    if raw_text.startswith("\ufeff"):
        raise SchemaValidationError("UTF-8 BOM is not permitted in strict JSON")
    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_strict_object_pairs,
            parse_constant=_reject_constant,
            parse_int=_strict_parse_int,
            parse_float=_strict_parse_float,
        )
    except SchemaValidationError:
        raise
    except (json.JSONDecodeError, RecursionError, ValueError, TypeError) as exc:
        raise SchemaValidationError(f"Malformed JSON: {exc}") from exc
    _scan_strings_for_surrogates(parsed)
    return parsed


def validate_answer_schema(obj: Any) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    if type(obj) is not dict:
        raise SchemaValidationError("Top-level JSON value must be an object")
    expected_top = {"coins", "summary"}
    if set(obj.keys()) != expected_top:
        extra = sorted(set(obj.keys()) - expected_top)
        missing = sorted(expected_top - set(obj.keys()))
        raise SchemaValidationError(f"Top-level keys mismatch: missing={missing}, extra={extra}")

    coins = obj["coins"]
    if type(coins) is not dict:
        raise SchemaValidationError("'coins' must be a JSON object")
    if set(coins.keys()) != COIN_ID_SET:
        extra = sorted(set(coins.keys()) - COIN_ID_SET)
        missing = sorted(COIN_ID_SET - set(coins.keys()))
        raise SchemaValidationError(f"'coins' keys mismatch: missing={missing}, extra={extra}")

    validated_coins: dict[str, dict[str, str]] = {}
    expected_coin_fields = set(COIN_FIELDS)
    for cid in COIN_IDS:
        entry = coins[cid]
        if type(entry) is not dict:
            raise SchemaValidationError(f"'coins.{cid}' must be a JSON object")
        if set(entry.keys()) != expected_coin_fields:
            extra = sorted(set(entry.keys()) - expected_coin_fields)
            missing = sorted(expected_coin_fields - set(entry.keys()))
            raise SchemaValidationError(
                f"'coins.{cid}' fields mismatch: missing={missing}, extra={extra}"
            )
        row: dict[str, str] = {}
        for field in COIN_FIELDS:
            val = entry[field]
            if type(val) is not str:
                raise SchemaValidationError(
                    f"'coins.{cid}.{field}' must be a string coin ID, got {type(val).__name__}"
                )
            if val not in COIN_ID_SET:
                raise SchemaValidationError(
                    f"'coins.{cid}.{field}' value {val!r} is not a valid coin ID in coin_01..coin_18"
                )
            row[field] = val
        validated_coins[cid] = row

    summary = obj["summary"]
    if type(summary) is not dict:
        raise SchemaValidationError("'summary' must be a JSON object")
    expected_summary_fields = set(SUMMARY_FIELDS)
    if set(summary.keys()) != expected_summary_fields:
        extra = sorted(set(summary.keys()) - expected_summary_fields)
        missing = sorted(expected_summary_fields - set(summary.keys()))
        raise SchemaValidationError(f"'summary' fields mismatch: missing={missing}, extra={extra}")

    validated_summary: dict[str, int] = {}
    for field in SUMMARY_FIELDS:
        val = summary[field]
        # Strictly reject bool (since bool subclasses int in Python), Decimal/float, and strings.
        if type(val) is not int:
            raise SchemaValidationError(
                f"'summary.{field}' must be an exact JSON integer, got {type(val).__name__}"
            )
        if not (1 <= val <= 18):
            raise SchemaValidationError(
                f"'summary.{field}' integer {val} out of valid domain [1, 18]"
            )
        validated_summary[field] = val

    return validated_coins, validated_summary


def pairwise_metrics(
    pred_coins: dict[str, dict[str, str]],
    gt_coins: dict[str, dict[str, str]],
    field: str,
) -> dict[str, Any]:
    tp = fp = fn = 0
    for i in range(len(COIN_IDS)):
        u = COIN_IDS[i]
        for j in range(i + 1, len(COIN_IDS)):
            v = COIN_IDS[j]
            pred_same = pred_coins[u][field] == pred_coins[v][field]
            gt_same = gt_coins[u][field] == gt_coins[v][field]
            if pred_same and gt_same:
                tp += 1
            elif pred_same and not gt_same:
                fp += 1
            elif not pred_same and gt_same:
                fn += 1
    denom = 2 * tp + fp + fn
    f1 = float(Decimal(2 * tp) / Decimal(denom)) if denom > 0 else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 6)}


def check_canonical_consistency(coins: dict[str, dict[str, str]]) -> list[str]:
    """Check whether predicted representatives form self-consistent canonical min-ID partitions."""
    issues: list[str] = []
    for field in ("obverse_rep", "reverse_rep"):
        for cid in COIN_IDS:
            rep = coins[cid][field]
            if rep > cid:
                issues.append(f"{cid}.{field}={rep} > {cid} (not lexicographically minimal)")
            elif coins[rep][field] != rep:
                issues.append(f"{cid}.{field}={rep} is not idempotent ({rep}.{field}={coins[rep][field]})")
    return issues


def evaluate(answer_path: Path, gt_path: Path) -> dict[str, Any]:
    gt_raw = json.loads(gt_path.read_text(encoding="utf-8"))
    gt_coins = gt_raw["coins"]
    gt_summary = gt_raw["summary"]
    total_subchecks = len(COIN_IDS) * len(COIN_FIELDS) + len(SUMMARY_FIELDS)

    try:
        parsed = load_strict_json(answer_path)
        pred_coins, pred_summary = validate_answer_schema(parsed)
    except Exception as exc:
        return {
            "reward": 0,
            "valid_format": False,
            "total_subchecks": total_subchecks,
            "passed_subchecks": 0,
            "failed_subchecks": total_subchecks,
            "error": str(exc),
        }

    mismatches: list[dict[str, Any]] = []
    passed = 0

    for cid in COIN_IDS:
        for field in COIN_FIELDS:
            p_val = pred_coins[cid][field]
            g_val = gt_coins[cid][field]
            if p_val == g_val:
                passed += 1
            else:
                mismatches.append(
                    {"scope": f"coins.{cid}.{field}", "predicted": p_val, "expected": g_val}
                )

    for field in SUMMARY_FIELDS:
        p_val = pred_summary[field]
        g_val = int(gt_summary[field])
        if Decimal(p_val) == Decimal(g_val):
            passed += 1
        else:
            mismatches.append(
                {"scope": f"summary.{field}", "predicted": p_val, "expected": g_val}
            )

    failed = total_subchecks - passed
    reward = 1 if failed == 0 else 0

    return {
        "reward": reward,
        "valid_format": True,
        "total_subchecks": total_subchecks,
        "passed_subchecks": passed,
        "failed_subchecks": failed,
        "canonical_partition_issues": check_canonical_consistency(pred_coins),
        "pairwise_obverse": pairwise_metrics(pred_coins, gt_coins, "obverse_rep"),
        "pairwise_reverse": pairwise_metrics(pred_coins, gt_coins, "reverse_rep"),
        "pairwise_component": pairwise_metrics(pred_coins, gt_coins, "component_rep"),
        "mismatches": mismatches,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--answer", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--reward", type=Path, required=True)
    args = ap.parse_args()

    try:
        report = evaluate(args.answer, args.gt)
    except Exception as exc:
        report = {
            "reward": 0,
            "valid_format": False,
            "error": f"Evaluator failure: {exc}",
        }

    reward_int = 1 if report.get("reward") == 1 else 0
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.reward.write_text(f"{reward_int}\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
