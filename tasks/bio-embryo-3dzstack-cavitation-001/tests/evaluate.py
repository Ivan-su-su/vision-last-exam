#!/usr/bin/env python3
"""Strict deterministic verifier for bio-embryo-3dzstack-cavitation-001."""
from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import sys
from typing import Any

EXPECTED_EMBRYOS = tuple(f"embryo_{i:02d}" for i in range(1, 11))
EXPECTED_EMBRYO_SET = frozenset(EXPECTED_EMBRYOS)
EMBRYO_KEYS = frozenset({
    "blastomere_3d_count",
    "z_stacked_occlusion_pair_count",
    "median_nuclear_volume_um3",
    "blastocoel_cavity_dipole_um",
    "trophectoderm_shell_radial_cv",
})
SUMMARY_SET_KEYS = (
    "large_nucleus_embryo_ids",
    "eccentric_blastocoel_embryo_ids",
    "high_radial_dispersion_embryo_ids",
)
SUMMARY_KEYS = frozenset({"total_blastomere_3d_count", *SUMMARY_SET_KEYS})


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
        if sz == 0 or sz > 2_097_152:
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
        if not isinstance(elem, str) or elem not in EXPECTED_EMBRYO_SET or elem in seen:
            raise SchemaViolation(f"Invalid or duplicate ID in {name}.")
        seen.add(elem)
    return seen


def evaluate_prediction(gt: dict[str, Any], pred_path: Path) -> tuple[int, dict[str, Any]]:
    data = _parse_json(pred_path)
    if not isinstance(data, dict) or set(data.keys()) != {"embryos", "cohort_summary"}:
        raise SchemaViolation("Top-level keys must be {'embryos', 'cohort_summary'}.")
    em_p, cs_p = data["embryos"], data["cohort_summary"]
    if not isinstance(em_p, dict) or set(em_p.keys()) != EXPECTED_EMBRYO_SET:
        raise SchemaViolation("embryos must map embryo_01..embryo_10.")
    if not isinstance(cs_p, dict) or set(cs_p.keys()) != SUMMARY_KEYS:
        raise SchemaViolation("Invalid cohort_summary keys.")

    tols = gt["tolerances"]
    tol_n = int(tols["blastomere_3d_count"])
    tol_zocc = int(tols["z_stacked_occlusion_pair_count"])
    tol_vol = Decimal(str(tols["median_nuclear_volume_um3"]))
    tol_dip = Decimal(str(tols["blastocoel_cavity_dipole_um"]))
    tol_rcv = Decimal(str(tols["trophectoderm_shell_radial_cv"]))
    tol_tot = int(tols["total_blastomere_3d_count"])

    parsed: dict[str, dict[str, Any]] = {}
    for eid in EXPECTED_EMBRYOS:
        eo = em_p[eid]
        if not isinstance(eo, dict) or set(eo.keys()) != EMBRYO_KEYS:
            raise SchemaViolation(f"Invalid keys in {eid}.")
        parsed[eid] = {
            "n": _req_int(eo["blastomere_3d_count"], f"{eid}.n", 2, 500),
            "zocc": _req_int(eo["z_stacked_occlusion_pair_count"], f"{eid}.zocc", 0, 125000),
            "vol": _req_num(eo["median_nuclear_volume_um3"], f"{eid}.vol", "20.0", "50000.0"),
            "dip": _req_num(eo["blastocoel_cavity_dipole_um"], f"{eid}.dip", "0.0", "200.0"),
            "rcv": _req_num(eo["trophectoderm_shell_radial_cv"], f"{eid}.rcv", "0.0", "5.0"),
        }

    pred_tot = _req_int(cs_p["total_blastomere_3d_count"], "total_blastomere_3d_count", 20, 5000)
    pred_sets = {k: _req_ids(cs_p[k], k) for k in SUMMARY_SET_KEYS}

    embryo_reports: dict[str, Any] = {}
    embryos_exact = 0
    sub_ok = 0
    for eid in EXPECTED_EMBRYOS:
        g, p = gt["embryos"][eid], parsed[eid]
        cks = {
            "blastomere_3d_count_ok": abs(p["n"] - int(g["blastomere_3d_count"])) <= tol_n,
            "z_stacked_occlusion_pair_count_ok": abs(p["zocc"] - int(g["z_stacked_occlusion_pair_count"])) <= tol_zocc,
            "median_nuclear_volume_um3_ok": abs(p["vol"] - Decimal(str(g["median_nuclear_volume_um3"]))) <= tol_vol,
            "blastocoel_cavity_dipole_um_ok": abs(p["dip"] - Decimal(str(g["blastocoel_cavity_dipole_um"]))) <= tol_dip,
            "trophectoderm_shell_radial_cv_ok": abs(p["rcv"] - Decimal(str(g["trophectoderm_shell_radial_cv"]))) <= tol_rcv,
        }
        sub_ok += sum(int(v) for v in cks.values())
        all_ok = all(cks.values())
        embryos_exact += int(all_ok)
        embryo_reports[eid] = {"all_ok": all_ok, **cks}

    gt_cs = gt["cohort_summary"]
    tot_ok = abs(pred_tot - int(gt_cs["total_blastomere_3d_count"])) <= tol_tot
    set_cks = {f"{k}_exact": (pred_sets[k] == set(gt_cs[k])) for k in SUMMARY_SET_KEYS}
    sub_ok += int(tot_ok) + sum(int(v) for v in set_cks.values())
    reward = 1 if (embryos_exact == 10 and tot_ok and all(set_cks.values())) else 0
    return reward, {
        "schema_valid": True,
        "reward": reward,
        "embryos_all_ok": embryos_exact,
        "total_embryos": 10,
        "subchecks_passed": sub_ok,
        "total_subchecks": 54,
        "summary_checks": {"total_blastomere_3d_count_ok": tot_ok, **set_cks},
        "embryo_reports": embryo_reports,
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
    print(json.dumps({"reward": reward, "schema_valid": report["schema_valid"], "embryos_all_ok": report.get("embryos_all_ok", 0)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
