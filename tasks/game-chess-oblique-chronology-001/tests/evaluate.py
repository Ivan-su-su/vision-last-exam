#!/usr/bin/env python3
"""Offline deterministic binary {0, 1} verifier for game-chess-oblique-chronology-001."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
from typing import Any

TASK = "game-chess-oblique-chronology-001"
MAX_PRED_BYTES = 64_000
MAX_NUM_TOKEN_LEN = 40
_INT_TAG = "__vle_exact_int__"
_FLOAT_TAG = "__vle_exact_float__"
EXPECTED_KEYS = {"chronological_order", "moves_uci", "first_mover", "total_captures"}
UCI_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")
PHOTO_RE = re.compile(r"^photo_(0[1-9]|1[0-9]|20)\.jpg$")


def _has_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def _pairs_hook(pairs: list[tuple[Any, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seen: set[str] = set()
    for k, v in pairs:
        if not isinstance(k, str) or _has_surrogate(k):
            raise ValueError("Invalid JSON key.")
        if k != k.strip():
            raise ValueError(f"Whitespace-padded JSON key rejected: {k!r}")
        if k in out or k.strip() in seen:
            raise ValueError(f"Duplicate JSON key rejected: {k!r}")
        seen.add(k.strip())
        out[k] = v
    return out


def _parse_int(tok: str) -> tuple[str, int]:
    if len(tok) > MAX_NUM_TOKEN_LEN:
        raise ValueError("Integer literal too long.")
    return (_INT_TAG, int(tok))


def _parse_float(tok: str) -> tuple[str, Decimal]:
    if len(tok) > MAX_NUM_TOKEN_LEN:
        raise ValueError("Float literal too long.")
    try:
        val = Decimal(tok)
    except InvalidOperation as exc:
        raise ValueError("Invalid number literal.") from exc
    if not val.is_finite():
        raise ValueError("Non-finite number rejected.")
    return (_FLOAT_TAG, val)


def _reject_constant(tok: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {tok!r}")


def _check_strings(obj: Any) -> None:
    if isinstance(obj, str):
        if _has_surrogate(obj):
            raise ValueError("Unpaired UTF-16 surrogate in string value.")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_strings(k)
            _check_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            _check_strings(v)


def _fail(reason: str, reward_p: Path, report_p: Path) -> int:
    reason = reason.encode("utf-8", errors="backslashreplace").decode("utf-8")[:500]
    reward_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.parent.mkdir(parents=True, exist_ok=True)
    reward_p.write_text("0\n", encoding="utf-8")
    report_p.write_text(json.dumps({"task": TASK, "reward": 0, "error": reason}, indent=2) + "\n", encoding="utf-8")
    print(f"FAIL: {reason}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--reward", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()
    reward_p, report_p, pred_p = Path(args.reward), Path(args.report), Path(args.pred)

    try:
        gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
        gt_order: list[str] = gt["chronological_order"]
        gt_moves: list[str] = gt["moves_uci"]
        gt_first: str = gt["first_mover"]
        gt_caps: int = int(gt["total_captures"])
    except Exception as exc:
        return _fail(f"Failed to load GT: {exc}", reward_p, report_p)

    if not pred_p.is_file():
        return _fail(f"Prediction file missing or not a regular file: {pred_p}", reward_p, report_p)
    try:
        raw = pred_p.read_bytes()
    except Exception as exc:
        return _fail(f"Cannot read prediction: {exc}", reward_p, report_p)
    if not raw or len(raw) > MAX_PRED_BYTES:
        return _fail("Prediction file is empty or too large.", reward_p, report_p)
    try:
        text = raw.decode("utf-8", errors="strict")
        pred = json.loads(
            text,
            object_pairs_hook=_pairs_hook,
            parse_int=_parse_int,
            parse_float=_parse_float,
            parse_constant=_reject_constant,
        )
        _check_strings(pred)
    except Exception as exc:
        return _fail(f"Malformed or non-compliant JSON: {exc}", reward_p, report_p)

    if not isinstance(pred, dict):
        return _fail("Top-level JSON value must be an object.", reward_p, report_p)
    if set(pred.keys()) != EXPECTED_KEYS:
        return _fail(
            f"Top-level key mismatch (missing={sorted(EXPECTED_KEYS - set(pred))}, extra={sorted(set(pred) - EXPECTED_KEYS)}).",
            reward_p,
            report_p,
        )

    order = pred["chronological_order"]
    moves = pred["moves_uci"]
    first = pred["first_mover"]
    caps = pred["total_captures"]

    n = len(gt_order)
    if not isinstance(order, list) or len(order) != n or not all(isinstance(x, str) and PHOTO_RE.match(x) for x in order):
        return _fail(f"'chronological_order' must be a list of exactly {n} photo filenames photo_01.jpg..photo_20.jpg.", reward_p, report_p)
    if len(set(order)) != n:
        return _fail("'chronological_order' must contain every photo exactly once.", reward_p, report_p)
    if not isinstance(moves, list) or len(moves) != n - 1 or not all(isinstance(x, str) and UCI_RE.match(x) for x in moves):
        return _fail(f"'moves_uci' must be a list of exactly {n - 1} lowercase UCI strings.", reward_p, report_p)
    if not isinstance(first, str) or first not in ("white", "black"):
        return _fail("'first_mover' must be \"white\" or \"black\".", reward_p, report_p)
    if not (isinstance(caps, tuple) and len(caps) == 2 and caps[0] == _INT_TAG):
        return _fail("'total_captures' must be an exact JSON integer (not bool, float, or string).", reward_p, report_p)
    caps_v = caps[1]
    if not (0 <= caps_v <= n - 1):
        return _fail("'total_captures' out of range.", reward_p, report_p)

    order_hits = sum(1 for a, b in zip(order, gt_order) if a == b)
    move_hits = sum(1 for a, b in zip(moves, gt_moves) if a == b)
    order_ok = order == gt_order
    moves_ok = moves == gt_moves
    first_ok = first == gt_first
    caps_ok = caps_v == gt_caps
    reward = 1 if (order_ok and moves_ok and first_ok and caps_ok) else 0

    report = {
        "task": TASK,
        "reward": reward,
        "order_exact": order_ok,
        "order_position_hits": order_hits,
        "moves_exact": moves_ok,
        "move_hits": move_hits,
        "total_moves": n - 1,
        "first_mover_ok": first_ok,
        "total_captures_ok": caps_ok,
        "per_move": [
            {"index": i, "pred": moves[i], "match": moves[i] == gt_moves[i]} for i in range(n - 1)
        ],
    }
    reward_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.parent.mkdir(parents=True, exist_ok=True)
    reward_p.write_text(f"{reward}\n", encoding="utf-8")
    report_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"order_hits={order_hits}/{n} move_hits={move_hits}/{n - 1} first={first_ok} caps={caps_ok} -> reward={reward}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
