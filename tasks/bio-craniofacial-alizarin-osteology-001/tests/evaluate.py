#!/usr/bin/env python3
"""Offline deterministic binary {0, 1} verifier for bio-craniofacial-alizarin-osteology-001."""
from __future__ import annotations

import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

MAX_ANSWER_BYTES = 2 * 1024 * 1024
MAX_TOKEN_CHARS = 64
MAX_ABS_EXPONENT = 200
EXPECTED_SPECIMENS = tuple(f"specimen_{i:02d}" for i in range(1, 11))

TOL_SPAN = Decimal("0.034")
TOL_ANGLE = Decimal("1.50")
TOL_OD = Decimal("0.018")


class StrictParseError(ValueError):
    pass


class ExactNumber:
    __slots__ = ("raw", "is_int")

    def __init__(self, raw: str, is_int: bool) -> None:
        if len(raw) > MAX_TOKEN_CHARS:
            raise StrictParseError("Numeric token too long")
        self.raw = raw
        self.is_int = is_int

    def as_int(self) -> int:
        if not self.is_int:
            raise StrictParseError("Expected integer")
        return int(self.raw)

    def as_decimal(self) -> Decimal:
        try:
            d = Decimal(self.raw)
        except InvalidOperation as exc:
            raise StrictParseError("Invalid Decimal") from exc
        if not d.is_finite() or abs(d.adjusted()) > MAX_ABS_EXPONENT:
            raise StrictParseError("Non-finite or extreme exponent")
        return d


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    seen: set[str] = set()
    for k, v in pairs:
        if not isinstance(k, str):
            raise StrictParseError("Non-string key")
        ks = k.strip()
        if k != ks or k in out or ks in seen:
            raise StrictParseError("Duplicate or padded key")
        seen.add(ks)
        out[k] = v
    return out


def _reject_const(tok: str) -> Any:
    raise StrictParseError(f"Disallowed constant: {tok!r}")


def _scrub(obj: Any) -> Any:
    if isinstance(obj, str):
        return obj.encode("utf-8", "replace").decode("utf-8")
    if isinstance(obj, list):
        return [_scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {_scrub(k): _scrub(v) for k, v in obj.items()}
    return obj


def _no_surrogates(obj: Any) -> None:
    if isinstance(obj, str):
        try:
            obj.encode("utf-8", "strict")
        except UnicodeEncodeError as exc:
            raise StrictParseError("UTF-16 surrogate") from exc
    elif isinstance(obj, list):
        for x in obj:
            _no_surrogates(x)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _no_surrogates(k)
            _no_surrogates(v)


def load_strict_json(path: Path) -> Any:
    if not path.is_file():
        raise StrictParseError("Missing answer file")
    sz = path.stat().st_size
    if sz == 0 or sz > MAX_ANSWER_BYTES:
        raise StrictParseError("Invalid file size")
    txt = path.read_bytes().decode("utf-8", "strict")
    if not txt.strip():
        raise StrictParseError("Empty JSON")
    parsed = json.loads(
        txt,
        object_pairs_hook=_strict_pairs_hook,
        parse_int=lambda s: ExactNumber(s, True),
        parse_float=lambda s: ExactNumber(s, False),
        parse_constant=_reject_const,
    )
    _no_surrogates(parsed)
    return parsed


def _num(v: Any) -> Decimal:
    if isinstance(v, ExactNumber):
        return v.as_decimal()
    raise StrictParseError("Expected number")


def _int(v: Any) -> int:
    if isinstance(v, ExactNumber):
        return v.as_int()
    raise StrictParseError("Expected integer")


def _specimen_id_list(v: Any) -> list[str]:
    if not isinstance(v, list):
        raise StrictParseError("Expected list of specimen IDs")
    for x in v:
        if not isinstance(x, str) or x not in EXPECTED_SPECIMENS:
            raise StrictParseError("Invalid specimen ID element in list")
    if len(v) != len(set(v)):
        raise StrictParseError("Duplicate specimen ID in list")
    return list(v)


def grade(gt: dict[str, Any], answer_path: Path) -> tuple[int, dict[str, Any]]:
    try:
        pred = load_strict_json(answer_path)
    except Exception as exc:
        return 0, {"pass": False, "error": _scrub(str(exc))}

    if not isinstance(pred, dict) or set(pred.keys()) != {"specimens", "cohort_summary"}:
        return 0, {"pass": False, "error": "Top-level keys mismatch"}

    specs, summ = pred["specimens"], pred["cohort_summary"]
    if not isinstance(specs, dict) or set(specs.keys()) != set(EXPECTED_SPECIMENS):
        return 0, {"pass": False, "error": "specimens keys mismatch"}

    req_s = {
        "total_ossified_elements",
        "unilateral_agenesis_specimen_ids",
        "broad_cephalic_span_specimen_ids",
        "hypermineralized_parasphenoid_specimen_ids",
    }
    if not isinstance(summ, dict) or set(summ.keys()) != req_s:
        return 0, {"pass": False, "error": "cohort_summary keys mismatch"}

    req_m = {
        "ossified_element_count",
        "unilateral_agenesis_pair_count",
        "branchiostegal_ray_count",
        "opercular_to_parasphenoid_span_ratio",
        "craniofacial_apex_angle_deg",
        "parasphenoid_alizarin_optical_density",
    }

    gt_specs, gt_summ = gt["specimens"], gt["cohort_summary"]
    panels_ok = cnt_ok = uni_ok = br_ok = span_ok = ang_ok = od_ok = 0
    max_span_e = max_ang_e = max_od_e = Decimal("0")

    try:
        for sid in EXPECTED_SPECIMENS:
            it = specs[sid]
            if not isinstance(it, dict) or set(it.keys()) != req_m:
                return 0, {"pass": False, "error": f"{sid}: bad keys"}

            n_p = _int(it["ossified_element_count"])
            u_p = _int(it["unilateral_agenesis_pair_count"])
            b_p = _int(it["branchiostegal_ray_count"])
            sp_p = _num(it["opercular_to_parasphenoid_span_ratio"])
            an_p = _num(it["craniofacial_apex_angle_deg"])
            od_p = _num(it["parasphenoid_alizarin_optical_density"])

            if n_p < 0 or n_p > 25 or u_p < 0 or u_p > 11 or b_p < 0 or b_p > 4:
                return 0, {"pass": False, "error": f"{sid}: out-of-domain counts"}
            if sp_p <= Decimal("0") or sp_p > Decimal("10"):
                return 0, {"pass": False, "error": f"{sid}: out-of-domain span"}
            if an_p <= Decimal("0") or an_p >= Decimal("180"):
                return 0, {"pass": False, "error": f"{sid}: out-of-domain angle"}
            if od_p <= Decimal("0") or od_p > Decimal("5"):
                return 0, {"pass": False, "error": f"{sid}: out-of-domain OD"}

            git = gt_specs[sid]
            ok_n = n_p == int(git["ossified_element_count"])
            ok_u = u_p == int(git["unilateral_agenesis_pair_count"])
            ok_b = b_p == int(git["branchiostegal_ray_count"])
            sp_e = abs(sp_p - Decimal(str(git["opercular_to_parasphenoid_span_ratio"])))
            an_e = abs(an_p - Decimal(str(git["craniofacial_apex_angle_deg"])))
            od_e = abs(od_p - Decimal(str(git["parasphenoid_alizarin_optical_density"])))

            max_span_e = max(max_span_e, sp_e)
            max_ang_e = max(max_ang_e, an_e)
            max_od_e = max(max_od_e, od_e)

            ok_sp = sp_e <= TOL_SPAN
            ok_an = an_e <= TOL_ANGLE
            ok_od = od_e <= TOL_OD

            cnt_ok += int(ok_n)
            uni_ok += int(ok_u)
            br_ok += int(ok_b)
            span_ok += int(ok_sp)
            ang_ok += int(ok_an)
            od_ok += int(ok_od)
            panels_ok += int(ok_n and ok_u and ok_b and ok_sp and ok_an and ok_od)

        tot_p = _int(summ["total_ossified_elements"])
        if tot_p < 0 or tot_p > 250:
            return 0, {"pass": False, "error": "out-of-domain total"}
        ok_tot = tot_p == int(gt_summ["total_ossified_elements"])

        ok_ua = _specimen_id_list(summ["unilateral_agenesis_specimen_ids"]) == gt_summ["unilateral_agenesis_specimen_ids"]
        ok_bs = _specimen_id_list(summ["broad_cephalic_span_specimen_ids"]) == gt_summ["broad_cephalic_span_specimen_ids"]
        ok_hp = _specimen_id_list(summ["hypermineralized_parasphenoid_specimen_ids"]) == gt_summ["hypermineralized_parasphenoid_specimen_ids"]
    except StrictParseError as exc:
        return 0, {"pass": False, "error": _scrub(str(exc))}

    n_tot = len(EXPECTED_SPECIMENS)
    ok = panels_ok == n_tot and ok_tot and ok_ua and ok_bs and ok_hp
    rep = {
        "pass": ok,
        "specimens_all_ok": f"{panels_ok}/{n_tot}",
        "element_count_ok": f"{cnt_ok}/{n_tot}",
        "unilateral_ok": f"{uni_ok}/{n_tot}",
        "branchiostegal_ok": f"{br_ok}/{n_tot}",
        "span_ratio_ok": f"{span_ok}/{n_tot}",
        "apex_angle_ok": f"{ang_ok}/{n_tot}",
        "optical_density_ok": f"{od_ok}/{n_tot}",
        "summary_exact": bool(ok_tot and ok_ua and ok_bs and ok_hp),
        "max_span_error": str(max_span_e),
        "max_angle_error": str(max_ang_e),
        "max_od_error": str(max_od_e),
    }
    return (1 if ok else 0), _scrub(rep)


def main() -> int:
    if len(sys.argv) != 4:
        return 0
    gt_p, ans_p, rep_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rew, rep = grade(json.loads(gt_p.read_text(encoding="utf-8")), ans_p)
    rep_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(rew)
    return 0


if __name__ == "__main__":
    sys.exit(main())
