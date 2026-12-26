#!/usr/bin/env python3
"""Deterministic offline binary {0, 1} verifier for trans-sonar-optical-registration-001."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

EXPECTED_STATIONS = [f"station_{i:02d}" for i in range(1, 8)]
EXPECTED_SONARS = [f"sonar_{c}" for c in ("A", "B", "C", "D", "E", "F", "G")]
EXPECTED_TOP_FIELDS = {"stations"}
EXPECTED_ENTRY_FIELDS = {"matched_sonar", "range_m", "bearing_deg"}


def unique_object_fields(pairs):
    result = {}
    trimmed = set()
    for key, value in pairs:
        if not isinstance(key, str):
            raise ValueError("non-string JSON key")
        tk = key.strip()
        if key in result or tk in trimmed:
            raise ValueError(f"duplicate or whitespace-colliding JSON key: {key!r}")
        result[key] = value
        trimmed.add(tk)
    return result


def is_finite_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, type=Path)
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--reward", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    gt = json.loads(args.gt.read_text(encoding="utf-8"))
    gt_stations = gt["stations"]
    tol = gt["tolerances"]
    rng_tol = float(tol["range_abs_m"])
    brg_tol = float(tol["bearing_abs_deg"])

    report = {
        "task": "vle/trans-sonar-optical-registration-001",
        "valid_format": False,
        "match_passes": 0,
        "range_passes": 0,
        "bearing_passes": 0,
        "per_station": {},
        "continuous_score": 0.0,
        "passed": False,
        "reward": 0,
        "error": None,
    }

    if not args.pred.is_file():
        report["error"] = f"prediction file not found: {args.pred}"
    else:
        try:
            raw_bytes = args.pred.read_bytes()
            if len(raw_bytes) > 256 * 1024:
                raise ValueError("prediction file exceeds 256 KiB limit")
            pred = json.loads(raw_bytes.decode("utf-8"), object_pairs_hook=unique_object_fields)
        except Exception as exc:
            pred = None
            report["error"] = f"invalid JSON: {exc}"

        if report["error"] is None:
            if not isinstance(pred, dict) or set(pred.keys()) != EXPECTED_TOP_FIELDS:
                report["error"] = f"top-level JSON object must contain exact keys {sorted(EXPECTED_TOP_FIELDS)}"
            elif not isinstance(pred.get("stations"), dict) or set(pred["stations"].keys()) != set(EXPECTED_STATIONS):
                report["error"] = f"'stations' must be an object with exact keys {EXPECTED_STATIONS}"
            else:
                schema_ok = True
                seen_sonars = []
                for sid in EXPECTED_STATIONS:
                    entry = pred["stations"][sid]
                    if not isinstance(entry, dict) or set(entry.keys()) != EXPECTED_ENTRY_FIELDS:
                        report["error"] = f"{sid} must have exact keys {sorted(EXPECTED_ENTRY_FIELDS)}"
                        schema_ok = False
                        break
                    ms = entry["matched_sonar"]
                    if not isinstance(ms, str) or ms not in EXPECTED_SONARS:
                        report["error"] = f"{sid} matched_sonar must be in {EXPECTED_SONARS}"
                        schema_ok = False
                        break
                    seen_sonars.append(ms)
                    if not (is_finite_number(entry["range_m"]) and is_finite_number(entry["bearing_deg"])):
                        report["error"] = f"{sid} range_m and bearing_deg must be finite numbers"
                        schema_ok = False
                        break

                if schema_ok and set(seen_sonars) != set(EXPECTED_SONARS):
                    report["error"] = f"matched_sonar values must form a duplicate-free bijection over {EXPECTED_SONARS}"
                    schema_ok = False

                if schema_ok:
                    report["valid_format"] = True
                    m_cnt = r_cnt = b_cnt = 0
                    for sid in EXPECTED_STATIONS:
                        pe = pred["stations"][sid]
                        ge = gt_stations[sid]
                        m_ok = pe["matched_sonar"] == ge["matched_sonar"]
                        r_err = abs(float(pe["range_m"]) - float(ge["range_m"]))
                        b_err = abs(float(pe["bearing_deg"]) - float(ge["bearing_deg"]))
                        # Inclusive thresholds applied BEFORE diagnostic rounding
                        r_ok = m_ok and (r_err <= rng_tol)
                        b_ok = m_ok and (b_err <= brg_tol)
                        m_cnt += int(m_ok)
                        r_cnt += int(r_ok)
                        b_cnt += int(b_ok)
                        report["per_station"][sid] = {
                            "match_ok": m_ok,
                            "range_abs_err_m": round(r_err, 6) if m_ok else None,
                            "range_ok": r_ok,
                            "bearing_abs_err_deg": round(b_err, 6) if m_ok else None,
                            "bearing_ok": b_ok,
                        }
                    report["match_passes"] = m_cnt
                    report["range_passes"] = r_cnt
                    report["bearing_passes"] = b_cnt
                    total_checks = 3 * len(EXPECTED_STATIONS)
                    passed_checks = m_cnt + r_cnt + b_cnt
                    report["continuous_score"] = round(passed_checks / total_checks, 6)
                    report["passed"] = passed_checks == total_checks
                    report["reward"] = 1 if report["passed"] else 0

    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{report['reward']}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
