#!/usr/bin/env python3
"""Offline deterministic binary {0, 1} verifier for art-mosaic-tesserae-opus-001."""
from __future__ import annotations

import json
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

MAX_ANSWER_BYTES = 2 * 1024 * 1024
MAX_TOKEN_CHARS = 64
MAX_ABS_EXPONENT = 200
EXPECTED_MOSAICS = tuple(f"mosaic_{i:02d}" for i in range(1, 11))

TOL_PACK = Decimal("0.025")
TOL_AR = Decimal("0.055")
TOL_R4 = Decimal("0.060")
TOL_IQR = Decimal("4.5")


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


def _id_list(v: Any) -> list[str]:
    if not isinstance(v, list):
        raise StrictParseError("Expected list of mosaic IDs")
    for x in v:
        if not isinstance(x, str) or x not in EXPECTED_MOSAICS:
            raise StrictParseError("Invalid mosaic ID element in list")
    if len(v) != len(set(v)):
        raise StrictParseError("Duplicate mosaic ID in list")
    return list(v)


def grade(gt: dict[str, Any], answer_path: Path) -> tuple[int, dict[str, Any]]:
    try:
        pred = load_strict_json(answer_path)
    except Exception as exc:
        return 0, {"pass": False, "error": _scrub(str(exc))}

    if not isinstance(pred, dict) or set(pred.keys()) != {"mosaics", "cohort_summary"}:
        return 0, {"pass": False, "error": "Top-level keys mismatch"}

    mos, summ = pred["mosaics"], pred["cohort_summary"]
    if not isinstance(mos, dict) or set(mos.keys()) != set(EXPECTED_MOSAICS):
        return 0, {"pass": False, "error": "mosaics keys mismatch"}

    req_s = {"total_unclipped_tesserae", "polychrome_mosaic_ids", "rectilinear_opus_regulatum_ids"}
    if not isinstance(summ, dict) or set(summ.keys()) != req_s:
        return 0, {"pass": False, "error": "cohort_summary keys mismatch"}

    req_m = {
        "unclipped_tessera_count",
        "tessera_packing_fraction",
        "median_aspect_ratio",
        "course_alignment_order_r4",
        "tessera_luma_iqr",
    }

    gt_mos, gt_summ = gt["mosaics"], gt["cohort_summary"]
    panels_ok = cnt_ok = pack_ok = ar_ok = r4_ok = iqr_ok = 0
    max_cnt_rel = max_pack_e = max_ar_e = max_r4_e = max_iqr_e = Decimal("0")

    try:
        for mid in EXPECTED_MOSAICS:
            it = mos[mid]
            if not isinstance(it, dict) or set(it.keys()) != req_m:
                return 0, {"pass": False, "error": f"{mid}: bad keys"}

            n_p = _int(it["unclipped_tessera_count"])
            pk_p = _num(it["tessera_packing_fraction"])
            ar_p = _num(it["median_aspect_ratio"])
            r4_p = _num(it["course_alignment_order_r4"])
            iq_p = _num(it["tessera_luma_iqr"])

            if n_p < 0 or pk_p <= Decimal("0") or pk_p >= Decimal("1"):
                return 0, {"pass": False, "error": f"{mid}: out-of-domain count/packing"}
            if ar_p < Decimal("1") or r4_p < Decimal("0") or r4_p > Decimal("1") or iq_p < Decimal("0"):
                return 0, {"pass": False, "error": f"{mid}: out-of-domain morphology/luma"}

            git = gt_mos[mid]
            n_g = int(git["unclipped_tessera_count"])
            tol_n = max(6, int(round(0.06 * n_g)))
            n_e = abs(n_p - n_g)
            pk_e = abs(pk_p - Decimal(str(git["tessera_packing_fraction"])))
            ar_e = abs(ar_p - Decimal(str(git["median_aspect_ratio"])))
            r4_e = abs(r4_p - Decimal(str(git["course_alignment_order_r4"])))
            iq_e = abs(iq_p - Decimal(str(git["tessera_luma_iqr"])))

            max_cnt_rel = max(max_cnt_rel, Decimal(n_e) / Decimal(tol_n))
            max_pack_e = max(max_pack_e, pk_e)
            max_ar_e = max(max_ar_e, ar_e)
            max_r4_e = max(max_r4_e, r4_e)
            max_iqr_e = max(max_iqr_e, iq_e)

            ok_n = n_e <= tol_n
            ok_pk = pk_e <= TOL_PACK
            ok_ar = ar_e <= TOL_AR
            ok_r4 = r4_e <= TOL_R4
            ok_iq = iq_e <= TOL_IQR

            cnt_ok += int(ok_n)
            pack_ok += int(ok_pk)
            ar_ok += int(ok_ar)
            r4_ok += int(ok_r4)
            iqr_ok += int(ok_iq)
            panels_ok += int(ok_n and ok_pk and ok_ar and ok_r4 and ok_iq)

        tot_p = _int(summ["total_unclipped_tesserae"])
        tot_g = int(gt_summ["total_unclipped_tesserae"])
        tol_tot = int(round(0.04 * tot_g))
        ok_tot = abs(tot_p - tot_g) <= tol_tot

        poly_p = _id_list(summ["polychrome_mosaic_ids"])
        rect_p = _id_list(summ["rectilinear_opus_regulatum_ids"])
        ok_poly = poly_p == gt_summ["polychrome_mosaic_ids"]
        ok_rect = rect_p == gt_summ["rectilinear_opus_regulatum_ids"]
    except StrictParseError as exc:
        return 0, {"pass": False, "error": _scrub(str(exc))}

    ok = panels_ok == len(EXPECTED_MOSAICS) and ok_tot and ok_poly and ok_rect
    rep = {
        "pass": ok,
        "mosaics_all_ok": f"{panels_ok}/{len(EXPECTED_MOSAICS)}",
        "mosaics_count_ok": f"{cnt_ok}/{len(EXPECTED_MOSAICS)}",
        "mosaics_packing_ok": f"{pack_ok}/{len(EXPECTED_MOSAICS)}",
        "mosaics_aspect_ratio_ok": f"{ar_ok}/{len(EXPECTED_MOSAICS)}",
        "mosaics_r4_ok": f"{r4_ok}/{len(EXPECTED_MOSAICS)}",
        "mosaics_luma_iqr_ok": f"{iqr_ok}/{len(EXPECTED_MOSAICS)}",
        "total_tesserae_ok": ok_tot,
        "polychrome_ids_exact": ok_poly,
        "rectilinear_ids_exact": ok_rect,
        "max_count_tol_ratio": f"{float(max_cnt_rel):.4f}",
        "max_packing_error": str(max_pack_e),
        "max_aspect_ratio_error": str(max_ar_e),
        "max_r4_error": str(max_r4_e),
        "max_luma_iqr_error": str(max_iqr_e),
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
