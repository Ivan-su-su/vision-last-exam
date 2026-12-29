#!/usr/bin/env python3
"""Offline deterministic binary {0, 1} verifier for geo-planetary-boulder-apron-001."""
from __future__ import annotations

import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

MAX_ANSWER_BYTES = 2 * 1024 * 1024
MAX_TOKEN_CHARS = 64
MAX_ABS_EXPONENT = 200
EXPECTED_SITES = tuple(f"site_{i:02d}" for i in range(1, 11))

TOL_PACK = Decimal("0.022")
TOL_IQR = Decimal("0.55")
TOL_CER = Decimal("0.042")
TOL_DIP = Decimal("3.20")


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


def _site_id_list(v: Any) -> list[str]:
    if not isinstance(v, list):
        raise StrictParseError("Expected list of site IDs")
    for x in v:
        if not isinstance(x, str) or x not in EXPECTED_SITES:
            raise StrictParseError("Invalid site ID element in list")
    if len(v) != len(set(v)):
        raise StrictParseError("Duplicate site ID in list")
    return list(v)


def grade(gt: dict[str, Any], answer_path: Path) -> tuple[int, dict[str, Any]]:
    try:
        pred = load_strict_json(answer_path)
    except Exception as exc:
        return 0, {"pass": False, "error": _scrub(str(exc))}

    if not isinstance(pred, dict) or set(pred.keys()) != {"sites", "cohort_summary"}:
        return 0, {"pass": False, "error": "Top-level keys mismatch"}

    sites, summ = pred["sites"], pred["cohort_summary"]
    if not isinstance(sites, dict) or set(sites.keys()) != set(EXPECTED_SITES):
        return 0, {"pass": False, "error": "sites keys mismatch"}

    req_s = {
        "total_interior_boulders",
        "high_packing_site_ids",
        "coarse_sfd_tail_site_ids",
        "high_relief_dipole_site_ids",
    }
    if not isinstance(summ, dict) or set(summ.keys()) != req_s:
        return 0, {"pass": False, "error": "cohort_summary keys mismatch"}

    req_m = {
        "boulder_count",
        "areal_packing_fraction",
        "eq_diam_iqr_px",
        "clark_evans_r",
        "rim_shadow_dipole_8bit",
    }

    gt_sites, gt_summ = gt["sites"], gt["cohort_summary"]
    panels_ok = cnt_ok = pack_ok = iqr_ok = cer_ok = dip_ok = 0
    max_cnt_rel = max_pack_e = max_iqr_e = max_cer_e = max_dip_e = Decimal("0")

    try:
        for sid in EXPECTED_SITES:
            it = sites[sid]
            if not isinstance(it, dict) or set(it.keys()) != req_m:
                return 0, {"pass": False, "error": f"{sid}: bad keys"}

            n_p = _int(it["boulder_count"])
            pk_p = _num(it["areal_packing_fraction"])
            iq_p = _num(it["eq_diam_iqr_px"])
            ce_p = _num(it["clark_evans_r"])
            dp_p = _num(it["rim_shadow_dipole_8bit"])

            if n_p < 0 or pk_p <= Decimal("0") or pk_p >= Decimal("1"):
                return 0, {"pass": False, "error": f"{sid}: out-of-domain count/packing"}
            if iq_p <= Decimal("0") or ce_p <= Decimal("0") or ce_p > Decimal("5"):
                return 0, {"pass": False, "error": f"{sid}: out-of-domain SFD/dispersion"}
            if dp_p < Decimal("-255") or dp_p > Decimal("255"):
                return 0, {"pass": False, "error": f"{sid}: out-of-domain dipole contrast"}

            git = gt_sites[sid]
            n_g = int(git["boulder_count"])
            tol_n = max(6, int(round(0.07 * n_g)))
            n_e = abs(n_p - n_g)
            pk_e = abs(pk_p - Decimal(str(git["areal_packing_fraction"])))
            iq_e = abs(iq_p - Decimal(str(git["eq_diam_iqr_px"])))
            ce_e = abs(ce_p - Decimal(str(git["clark_evans_r"])))
            dp_e = abs(dp_p - Decimal(str(git["rim_shadow_dipole_8bit"])))

            max_cnt_rel = max(max_cnt_rel, Decimal(n_e) / Decimal(tol_n))
            max_pack_e = max(max_pack_e, pk_e)
            max_iqr_e = max(max_iqr_e, iq_e)
            max_cer_e = max(max_cer_e, ce_e)
            max_dip_e = max(max_dip_e, dp_e)

            ok_n = n_e <= tol_n
            ok_pk = pk_e <= TOL_PACK
            ok_iq = iq_e <= TOL_IQR
            ok_ce = ce_e <= TOL_CER
            ok_dp = dp_e <= TOL_DIP

            cnt_ok += int(ok_n)
            pack_ok += int(ok_pk)
            iqr_ok += int(ok_iq)
            cer_ok += int(ok_ce)
            dip_ok += int(ok_dp)
            panels_ok += int(ok_n and ok_pk and ok_iq and ok_ce and ok_dp)

        tot_p = _int(summ["total_interior_boulders"])
        tot_g = int(gt_summ["total_interior_boulders"])
        tol_tot = int(round(0.04 * tot_g))
        ok_tot = abs(tot_p - tot_g) <= tol_tot

        hp_p = _site_id_list(summ["high_packing_site_ids"])
        cs_p = _site_id_list(summ["coarse_sfd_tail_site_ids"])
        hd_p = _site_id_list(summ["high_relief_dipole_site_ids"])
        ok_hp = hp_p == gt_summ["high_packing_site_ids"]
        ok_cs = cs_p == gt_summ["coarse_sfd_tail_site_ids"]
        ok_hd = hd_p == gt_summ["high_relief_dipole_site_ids"]
    except StrictParseError as exc:
        return 0, {"pass": False, "error": _scrub(str(exc))}

    ok = panels_ok == len(EXPECTED_SITES) and ok_tot and ok_hp and ok_cs and ok_hd
    rep = {
        "pass": ok,
        "sites_all_ok": f"{panels_ok}/{len(EXPECTED_SITES)}",
        "sites_count_ok": f"{cnt_ok}/{len(EXPECTED_SITES)}",
        "sites_packing_ok": f"{pack_ok}/{len(EXPECTED_SITES)}",
        "sites_iqr_ok": f"{iqr_ok}/{len(EXPECTED_SITES)}",
        "sites_clark_evans_ok": f"{cer_ok}/{len(EXPECTED_SITES)}",
        "sites_dipole_ok": f"{dip_ok}/{len(EXPECTED_SITES)}",
        "total_boulders_ok": ok_tot,
        "high_packing_ids_exact": ok_hp,
        "coarse_sfd_ids_exact": ok_cs,
        "high_dipole_ids_exact": ok_hd,
        "max_count_tol_ratio": f"{float(max_cnt_rel):.4f}",
        "max_packing_error": str(max_pack_e),
        "max_iqr_error": str(max_iqr_e),
        "max_clark_evans_error": str(max_cer_e),
        "max_dipole_error": str(max_dip_e),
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
