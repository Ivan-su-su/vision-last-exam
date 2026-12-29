#!/usr/bin/env python3
"""Strict deterministic offline verifier for music-omr-polyphonic-ties-001."""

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
CHAIN_KEYS = {"midi_pitch", "note_count", "barlines_crossed", "duration_ticks"}
SCORE_KEYS = {"tied_note_chains", "accidental_carryover_pitches", "shared_stem_chord_count"}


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


def _require_int(tok: Any, label: str, lo: int, hi: int | None = None) -> int:
    if not isinstance(tok, ExactNumber) or not tok.is_int:
        raise SchemaViolation(f"{label} must be an exact JSON integer")
    ival = int(tok.val)
    if ival < lo:
        raise SchemaViolation(f"{label}={ival} is below minimum {lo}")
    if hi is not None and ival > hi:
        raise SchemaViolation(f"{label}={ival} exceeds maximum {hi}")
    return ival


def grade(gt: Dict[str, Any], pred_path: Path) -> Tuple[int, Dict[str, Any]]:
    try:
        pred = strict_load_json(pred_path)
    except SchemaViolation as exc:
        return 0, {"pass": False, "error": _scrub_text(str(exc))}

    if not isinstance(pred, dict) or set(pred.keys()) != {"scores"}:
        return 0, {"pass": False, "error": "Top-level JSON must be an object with exact key 'scores'"}

    gt_scores: Dict[str, Any] = gt["scores"]
    expected_ids = set(gt_scores.keys())
    pred_scores = pred["scores"]
    if not isinstance(pred_scores, dict) or set(pred_scores.keys()) != expected_ids:
        return 0, {
            "pass": False,
            "error": "scores must be an object with exact keys score_01..score_10",
        }

    chord_tol = Decimal(str(gt["shared_stem_chord_tolerance"]))

    panels_exact = 0
    chains_exact_panels = 0
    carryover_exact_panels = 0
    chords_ok_panels = 0
    total_gt_chains = 0
    matched_gt_chains = 0
    max_chord_err = Decimal("0")
    per_score: Dict[str, Any] = {}
    all_passed = True

    try:
        for sid in sorted(expected_ids):
            ps = pred_scores[sid]
            gs = gt_scores[sid]
            if not isinstance(ps, dict) or set(ps.keys()) != SCORE_KEYS:
                return 0, {
                    "pass": False,
                    "error": f"scores[{sid}] must have exact keys {sorted(SCORE_KEYS)}",
                }

            # 1. Validate tied_note_chains
            raw_chains = ps["tied_note_chains"]
            if not isinstance(raw_chains, list):
                return 0, {"pass": False, "error": f"scores[{sid}].tied_note_chains must be a list"}
            parsed_chains: List[Tuple[int, int, int, int]] = []
            for idx, item in enumerate(raw_chains):
                if not isinstance(item, dict) or set(item.keys()) != CHAIN_KEYS:
                    return 0, {
                        "pass": False,
                        "error": f"scores[{sid}].tied_note_chains[{idx}] must have exact keys {sorted(CHAIN_KEYS)}",
                    }
                mp = _require_int(item["midi_pitch"], f"{sid}.tied_note_chains[{idx}].midi_pitch", 0, 127)
                dt = _require_int(item["duration_ticks"], f"{sid}.tied_note_chains[{idx}].duration_ticks", 1, 10000)
                nc = _require_int(item["note_count"], f"{sid}.tied_note_chains[{idx}].note_count", 2, 64)
                bc = _require_int(item["barlines_crossed"], f"{sid}.tied_note_chains[{idx}].barlines_crossed", 0, 64)
                parsed_chains.append((mp, dt, nc, bc))

            if parsed_chains != sorted(parsed_chains):
                return 0, {
                    "pass": False,
                    "error": (
                        f"scores[{sid}].tied_note_chains must be sorted ascending by "
                        "(midi_pitch, duration_ticks, note_count, barlines_crossed)"
                    ),
                }

            # 2. Validate accidental_carryover_pitches
            raw_carry = ps["accidental_carryover_pitches"]
            if not isinstance(raw_carry, list):
                return 0, {
                    "pass": False,
                    "error": f"scores[{sid}].accidental_carryover_pitches must be a list",
                }
            parsed_carry: List[int] = []
            for idx, tok in enumerate(raw_carry):
                parsed_carry.append(
                    _require_int(tok, f"{sid}.accidental_carryover_pitches[{idx}]", 0, 127)
                )
            if parsed_carry != sorted(parsed_carry):
                return 0, {
                    "pass": False,
                    "error": f"scores[{sid}].accidental_carryover_pitches must be sorted ascending",
                }

            # 3. Validate shared_stem_chord_count
            pred_chord_int = _require_int(
                ps["shared_stem_chord_count"],
                f"{sid}.shared_stem_chord_count",
                0,
                10000,
            )
            pred_chord_dec = Decimal(pred_chord_int)

            # Compare against GT
            gt_chains = [
                (
                    int(c["midi_pitch"]),
                    int(c["duration_ticks"]),
                    int(c["note_count"]),
                    int(c["barlines_crossed"]),
                )
                for c in gs["tied_note_chains"]
            ]
            total_gt_chains += len(gt_chains)
            # Multiset intersection count for diagnostic logging
            rem_gt = list(gt_chains)
            m_cnt = 0
            for pc in parsed_chains:
                if pc in rem_gt:
                    rem_gt.remove(pc)
                    m_cnt += 1
            matched_gt_chains += m_cnt

            chains_ok = parsed_chains == gt_chains
            carry_ok = parsed_carry == [int(x) for x in gs["accidental_carryover_pitches"]]
            gt_chord_dec = Decimal(str(gs["shared_stem_chord_count"]))
            chord_err = abs(pred_chord_dec - gt_chord_dec)
            if chord_err > max_chord_err:
                max_chord_err = chord_err
            chord_ok = chord_err <= chord_tol

            if chains_ok:
                chains_exact_panels += 1
            if carry_ok:
                carryover_exact_panels += 1
            if chord_ok:
                chords_ok_panels += 1

            panel_ok = chains_ok and carry_ok and chord_ok
            if panel_ok:
                panels_exact += 1
            else:
                all_passed = False

            per_score[sid] = {
                "panel_pass": panel_ok,
                "tied_note_chains_exact": chains_ok,
                "pred_chain_count": len(parsed_chains),
                "gt_chain_count": len(gt_chains),
                "matched_chains": m_cnt,
                "accidental_carryover_exact": carry_ok,
                "pred_carryover_count": len(parsed_carry),
                "gt_carryover_count": len(gs["accidental_carryover_pitches"]),
                "shared_stem_chord_ok": chord_ok,
                "chord_count_abs_error": str(chord_err),
            }
    except SchemaViolation as exc:
        return 0, {"pass": False, "error": _scrub_text(str(exc))}

    n_tot = len(expected_ids)
    report: Dict[str, Any] = {
        "pass": all_passed,
        "scores_all_exact": f"{panels_exact}/{n_tot}",
        "scores_tied_chains_exact": f"{chains_exact_panels}/{n_tot}",
        "scores_accidental_carryover_exact": f"{carryover_exact_panels}/{n_tot}",
        "scores_shared_stem_chords_ok": f"{chords_ok_panels}/{n_tot}",
        "tied_chains_matched_total": f"{matched_gt_chains}/{total_gt_chains}",
        "max_chord_count_error": str(max_chord_err),
        "shared_stem_chord_tolerance": str(chord_tol),
        "per_score": per_score,
    }
    return (1 if all_passed else 0), report


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate music-omr-polyphonic-ties-001")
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
