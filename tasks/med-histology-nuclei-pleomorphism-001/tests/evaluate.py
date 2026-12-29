#!/usr/bin/env python3
"""Strict deterministic verifier for med-histology-nuclei-pleomorphism-001."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys
from typing import Any

EXPECTED_FIELDS = tuple(f"field_{i:02d}" for i in range(1, 13))
EXPECTED_FIELD_SET = frozenset(EXPECTED_FIELDS)
FIELD_KEYS = frozenset({
    "interior_nucleus_count",
    "anisokaryosis_area_cv",
    "median_nuclear_eccentricity",
    "syncytial_contact_fraction",
    "hematoxylin_od_contrast",
})
SUMMARY_SET_KEYS = (
    "anisokaryotic_field_ids",
    "syncytial_crowded_field_ids",
    "hyperchromatic_field_ids",
)
SUMMARY_KEYS = frozenset({"total_interior_nuclei", *SUMMARY_SET_KEYS})


class SchemaViolation(Exception):
    """Raised on schema, key, or numeric violation."""


class ExactNumber:
    __slots__ = ("dec", "is_int")

    def __init__(self, raw: str, is_int: bool) -> None:
        s = raw.strip()
        if len(s) > 64:
            raise SchemaViolation("Numeric token exceeds 64 chars.")
        try:
            d = Decimal(s)
        except InvalidOperation as exc:
            raise SchemaViolation("Invalid numeric token.") from exc
        if not d.is_finite():
            raise SchemaViolation("NaN/Infinity forbidden.")
        if d != 0 and abs(d.adjusted()) > 200:
            raise SchemaViolation("Exponent magnitude exceeds 200.")
        self.dec = d
        self.is_int = is_int


def _pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if not isinstance(k, str) or k != k.strip():
            raise SchemaViolation(f"Invalid or whitespace-padded key: {k!r}")
        if any(0xD800 <= ord(c) <= 0xDFFF for c in k) or k in out:
            raise SchemaViolation(f"Surrogate or duplicate key: {k!r}")
        out[k] = v
    return out


def _reject_const(tok: str) -> Any:
    raise SchemaViolation(f"Forbidden constant: {tok!r}")


def _parse_json(pred_path: Path) -> Any:
    try:
        if not pred_path.is_file():
            raise SchemaViolation("Prediction file missing.")
        sz = pred_path.stat().st_size
        if sz == 0 or sz > 2_000_000:
            raise SchemaViolation(f"Invalid size: {sz}")
        txt = pred_path.read_bytes().decode("utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        raise SchemaViolation(f"Read/UTF-8 error: {exc}") from exc
    if any(0xD800 <= ord(c) <= 0xDFFF for c in txt):
        raise SchemaViolation("UTF-16 surrogate in JSON.")
    try:
        return json.loads(
            txt,
            object_pairs_hook=_pairs_hook,
            parse_int=lambda s: ExactNumber(s, True),
            parse_float=lambda s: ExactNumber(s, False),
            parse_constant=_reject_const,
        )
    except SchemaViolation:
        raise
    except Exception as exc:
        raise SchemaViolation(f"Malformed JSON: {exc}") from exc


def _req_int(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, ExactNumber) or not val.is_int:
        raise SchemaViolation(f"{name} must be integer.")
    iv = int(val.dec)
    if iv < lo or iv > hi:
        raise SchemaViolation(f"{name}={iv} out of [{lo}, {hi}].")
    return iv


def _req_num(val: Any, name: str, lo: str, hi: str) -> Decimal:
    if isinstance(val, bool) or not isinstance(val, ExactNumber):
        raise SchemaViolation(f"{name} must be number.")
    if val.dec < Decimal(lo) or val.dec > Decimal(hi):
        raise SchemaViolation(f"{name}={val.dec} out of [{lo}, {hi}].")
    return val.dec


def _req_ids(val: Any, name: str) -> set[str]:
    if not isinstance(val, list):
        raise SchemaViolation(f"{name} must be list.")
    seen: set[str] = set()
    for elem in val:
        if not isinstance(elem, str) or elem not in EXPECTED_FIELD_SET or elem in seen:
            raise SchemaViolation(f"Invalid or duplicate ID in {name}.")
        seen.add(elem)
    return seen


def evaluate_prediction(gt: dict[str, Any], pred_path: Path) -> tuple[int, dict[str, Any]]:
    data = _parse_json(pred_path)
    if not isinstance(data, dict) or set(data.keys()) != {"tissue_fields", "cohort_summary"}:
        raise SchemaViolation("Top-level keys must be {'tissue_fields', 'cohort_summary'}.")
    tf_p, cs_p = data["tissue_fields"], data["cohort_summary"]
    if not isinstance(tf_p, dict) or set(tf_p.keys()) != EXPECTED_FIELD_SET:
        raise SchemaViolation("tissue_fields must map field_01..field_12.")
    if not isinstance(cs_p, dict) or set(cs_p.keys()) != SUMMARY_KEYS:
        raise SchemaViolation("Invalid cohort_summary keys.")

    tols = gt["tolerances"]
    tol_n, tol_tot = int(tols["interior_nucleus_count"]), int(tols["total_interior_nuclei"])
    tol_cv = Decimal(str(tols["anisokaryosis_area_cv"]))
    tol_ecc = Decimal(str(tols["median_nuclear_eccentricity"]))
    tol_cnt = Decimal(str(tols["syncytial_contact_fraction"]))
    tol_od = Decimal(str(tols["hematoxylin_od_contrast"]))

    parsed: dict[str, dict[str, Any]] = {}
    for fid in EXPECTED_FIELDS:
        fo = tf_p[fid]
        if not isinstance(fo, dict) or set(fo.keys()) != FIELD_KEYS:
            raise SchemaViolation(f"Invalid keys in {fid}.")
        parsed[fid] = {
            "n": _req_int(fo["interior_nucleus_count"], f"{fid}.n", 1, 5000),
            "cv": _req_num(fo["anisokaryosis_area_cv"], f"{fid}.cv", "0.0", "10.0"),
            "ecc": _req_num(fo["median_nuclear_eccentricity"], f"{fid}.ecc", "0.0", "1.0"),
            "cnt": _req_num(fo["syncytial_contact_fraction"], f"{fid}.cnt", "0.0", "1.0"),
            "od": _req_num(fo["hematoxylin_od_contrast"], f"{fid}.od", "-3.0", "3.0"),
        }

    pred_tot = _req_int(cs_p["total_interior_nuclei"], "total_interior_nuclei", 12, 60000)
    pred_sets = {k: _req_ids(cs_p[k], k) for k in SUMMARY_SET_KEYS}

    field_reports: dict[str, Any] = {}
    fields_exact = 0
    sub_ok = 0
    for fid in EXPECTED_FIELDS:
        g, p = gt["tissue_fields"][fid], parsed[fid]
        cks = {
            "interior_nucleus_count_ok": abs(p["n"] - int(g["interior_nucleus_count"])) <= tol_n,
            "anisokaryosis_area_cv_ok": abs(p["cv"] - Decimal(str(g["anisokaryosis_area_cv"]))) <= tol_cv,
            "median_nuclear_eccentricity_ok": abs(p["ecc"] - Decimal(str(g["median_nuclear_eccentricity"]))) <= tol_ecc,
            "syncytial_contact_fraction_ok": abs(p["cnt"] - Decimal(str(g["syncytial_contact_fraction"]))) <= tol_cnt,
            "hematoxylin_od_contrast_ok": abs(p["od"] - Decimal(str(g["hematoxylin_od_contrast"]))) <= tol_od,
        }
        sub_ok += sum(int(v) for v in cks.values())
        all_ok = all(cks.values())
        fields_exact += int(all_ok)
        field_reports[fid] = {"all_ok": all_ok, **cks}

    gt_cs = gt["cohort_summary"]
    tot_ok = abs(pred_tot - int(gt_cs["total_interior_nuclei"])) <= tol_tot
    set_cks = {f"{k}_exact": (pred_sets[k] == set(gt_cs[k])) for k in SUMMARY_SET_KEYS}
    sub_ok += int(tot_ok) + sum(int(v) for v in set_cks.values())
    reward = 1 if (fields_exact == 12 and tot_ok and all(set_cks.values())) else 0
    return reward, {
        "schema_valid": True,
        "reward": reward,
        "fields_all_ok": fields_exact,
        "total_fields": 12,
        "subchecks_passed": sub_ok,
        "total_subchecks": 64,
        "summary_checks": {"total_interior_nuclei_ok": tot_ok, **set_cks},
        "field_reports": field_reports,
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
        reward, report = evaluate_prediction(gt, args.pred)
    except SchemaViolation as exc:
        reward, report = 0, {"schema_valid": False, "reward": 0, "error": str(exc)}

    args.reward.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.reward.write_text(f"{reward}\n", encoding="utf-8")
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"reward": reward, "schema_valid": report["schema_valid"], "fields_all_ok": report.get("fields_all_ok", 0)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
