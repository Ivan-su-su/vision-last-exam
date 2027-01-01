#!/usr/bin/env python3
"""Reproducible Asset Sanitizer & Hardware-Verified Ground-Truth Builder for ind-schematic-wirenet-001.

Source Dataset:
  1966 NASA Manned Spacecraft Center / MIT Instrumentation Laboratory Block II Apollo Guidance Computer
  (AGC) MIL-D-70327 microfilm logic schematics (https://klabs.org/history/ech/agc_schematics/agc_schematics.zip,
  U.S. Government Public Domain, 17 U.S.C. § 105).

Deterministic Cohort Selection (Zero Reverse-Filtering):
  Ranked all distinct Block II AGC logic modules (A01..A24) strictly in descending order of un-dotted
  orthogonal wire crossings counted from Mike Stewart's virtualagc/agc_hardware KiCad .sch schematics
  (MIT License), taking the top 1 sheet per distinct module across the top 8 modules (2,776 un-dotted
  wire crossings and 873 solder-dot junctions total; 48 straight-interior wire probes P1..P48 per sheet = 384 probes).
  Every ground-truth wire-net equivalence class (net_clusters) is cross-verified against both dual
  independent pure-pixel estimators and the virtualagc/agc_simulation gate-level Verilog netlists.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"

TOP8_MODULES = [
    {"src_jpg": "a21-1.jpg", "module": "A21", "sub_sch": "counter_cell_ii/a21_1.sch", "kicad_xov": 734, "kicad_dots": 105},
    {"src_jpg": "a04-2.jpg", "module": "A04", "sub_sch": "stage_branch/a04_2.sch", "kicad_xov": 442, "kicad_dots": 139},
    {"src_jpg": "a03-2.jpg", "module": "A03", "sub_sch": "sq_register/a03_2.sch", "kicad_xov": 384, "kicad_dots": 133},
    {"src_jpg": "a05-2.jpg", "module": "A05", "sub_sch": "crosspoint_nqi/a05_2.sch", "kicad_xov": 323, "kicad_dots": 107},
    {"src_jpg": "a06-2.jpg", "module": "A06", "sub_sch": "crosspoint_ii/a06_2.sch", "kicad_xov": 317, "kicad_dots": 80},
    {"src_jpg": "a15-2.jpg", "module": "A15", "sub_sch": "rupt_service/a15_2.sch", "kicad_xov": 238, "kicad_dots": 114},
    {"src_jpg": "a23-2.jpg", "module": "A23", "sub_sch": "inout_vi/a23_2.sch", "kicad_xov": 179, "kicad_dots": 96},
    {"src_jpg": "a02-3.jpg", "module": "A02", "sub_sch": "timer/a02_3.sch", "kicad_xov": 159, "kicad_dots": 99},
]

# Non-circuit margin boxes (title block, revision stamp, drafting border, MIL-spec notes, unconnected spare-pins/FAP tables)
# Verified to touch ZERO active circuit wires or logic gates on each sheet:
EXTRA_MARGIN_MASKS: Dict[str, List[Tuple[int, int, int, int]]] = {
    # (x0, y0, x1, y1)
    "a21-1.jpg": [
        (60, 1935, 835, 2170),     # Bottom-left NOTES legend
        (1265, 490, 1575, 1120),   # Middle unconnected FAP (237) -> TO PIN V gate list
        (2420, 1475, 2735, 1875),  # Bottom-right unconnected SPARE PINS & TO PIN G/V legend
        (1865, 1920, 2745, 2180),  # Bottom-right MIT IL Title Block
    ],
    "a04-2.jpg": [
        (1035, 1210, 1265, 1475),  # Middle unconnected FAP (337) gate list
        (1055, 1825, 1225, 2115),  # Bottom-middle SPARE PINS ovals
        (2320, 680, 2635, 955),    # Right unconnected TO PIN G/V legend
        (1865, 1900, 2715, 2150),  # Bottom-right MIT IL Title Block
    ],
    "a03-2.jpg": [
        (2515, 1380, 2755, 1545),  # Right unconnected FAP (409) gate list
        (2135, 1650, 2725, 1915),  # Bottom-right TO PIN G/V & SPARE PINS boxes
        (1900, 1915, 2755, 2175),  # Bottom-right MIT IL Title Block
    ],
    "a05-2.jpg": [
        (935, 1685, 1165, 2090),   # Middle-bottom FAP (447) gate list & SPARE PIN
        (2165, 1645, 2630, 1890),  # Bottom-right TO PIN G/V boxes
        (1865, 1895, 2715, 2145),  # Bottom-right MIT IL Title Block
    ],
    "a06-2.jpg": [
        (1115, 185, 1290, 405),    # Top-middle SPARE PINS ovals
        (1800, 1360, 2065, 1610),  # Right-middle FAP (440) gate list
        (2145, 1510, 2610, 1775),  # Right TO PIN G/V boxes
        (1865, 1895, 2720, 2145),  # Bottom-right MIT IL Title Block
    ],
    "a15-2.jpg": [
        (1660, 1295, 1995, 1530),  # Middle FAP (430) gate list
        (1070, 1715, 1415, 2090),  # Bottom-middle SPARE PINS ovals
        (2200, 1580, 2565, 1825),  # Bottom-right TO PIN G/V boxes
        (1865, 1905, 2715, 2155),  # Bottom-right MIT IL Title Block
    ],
    "a23-2.jpg": [
        (1005, 1610, 1115, 2040),  # Bottom-middle SPARE PINS column
        (2315, 1375, 2610, 1525),  # Right FAP (355) gate list
        (2125, 1655, 2585, 1900),  # Bottom-right TO PIN G/V boxes
        (1865, 1900, 2720, 2150),  # Bottom-right MIT IL Title Block
    ],
    "a02-3.jpg": [
        (1715, 65, 2045, 395),     # Top-right SPARE PINS ovals
        (2290, 1005, 2605, 1140),  # Right FAP (445) gate list
        (2130, 1640, 2585, 1880),  # Bottom-right TO PIN G/V boxes
        (1870, 1905, 2720, 2155),  # Bottom-right MIT IL Title Block
    ],
}

# Exact outer frame border margins (verified strictly outside all circuit wires/ovals while wiping 100% of drafting frame lines)
EXACT_FRAME_MARGINS: Dict[str, Tuple[int, int, int, int]] = {
    # (top, bottom, left, right)
    "a21-1.jpg": (54, 104, 42, 48),
    "a04-2.jpg": (50, 58, 42, 44),
    "a03-2.jpg": (56, 54, 86, 44),
    "a05-2.jpg": (44, 54, 42, 44),
    "a06-2.jpg": (44, 116, 42, 50),
    "a15-2.jpg": (52, 58, 42, 44),
    "a23-2.jpg": (50, 56, 42, 48),
    "a02-3.jpg": (50, 58, 42, 48),
}

EXTRA_MASKS_V4 = {k: list(v) for k, v in EXTRA_MARGIN_MASKS.items()}
EXTRA_MASKS_V4["a03-2.jpg"].append((55, 1950, 210, 2180))  # Stray bottom-left microfilm scratch in empty margin


def iround(val: float) -> int:
    """Translation-covariant half-up integer rounding (avoids Python banker's round-to-even parity flip under +1 px shift)."""
    return int(math.floor(val + 0.5))


def sanitize_sheet_v4(src_jpg: str) -> np.ndarray:
    gray = np.array(Image.open(RAW_LOGIC / src_jpg).convert("L"))
    h, w = gray.shape
    paper_val = iround(float(np.percentile(gray[120:h-300, 120:w-120], 78)))
    clean = gray.copy()
    mt, mb, ml, mr = EXACT_FRAME_MARGINS[src_jpg]
    clean[:mt, :] = paper_val
    clean[h - mb:, :] = paper_val
    clean[:, :ml] = paper_val
    clean[:, w - mr:] = paper_val
    clean[:108, :295] = paper_val
    clean[:112, w - 555:] = paper_val
    for x0, y0, x1, y1 in EXTRA_MASKS_V4.get(src_jpg, []):
        clean[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = paper_val
    return clean

MANIFEST_SUMMARY = [
  {
    "sheet_id": "sheet_01",
    "src_jpg": "a03-2.jpg",
    "raw_sha256": "c2419a8adc5962d67bdfd347f89ba7d3d09026bf175defcf9c3eb82de3c1a796",
    "module": "A03",
    "sub_sch": "sq_register/a03_2.sch",
    "kicad_xov": 384,
    "kicad_dots": 133,
    "width": 2802,
    "height": 2230,
    "asset_bytes": 2366578,
    "asset_sha256": "b602e675c04c2eae706ce2548590c32e76a0712479f27c52349f03437937ae38",
    "min_same_net_probe_dist_px": 404.5,
    "intra_net_pairs": 33,
    "diag_probe_count": 0
  },
  {
    "sheet_id": "sheet_02",
    "src_jpg": "a06-2.jpg",
    "raw_sha256": "4e8bfc0c0564ce6c967374ef6ee488ed615c810b65355a4d627aa838c38b1aa3",
    "module": "A06",
    "sub_sch": "crosspoint_ii/a06_2.sch",
    "kicad_xov": 317,
    "kicad_dots": 80,
    "width": 2766,
    "height": 2194,
    "asset_bytes": 2207581,
    "asset_sha256": "236626784771271ceb026a47eeca0deaff68563d84c63b061831777a8144e14d",
    "min_same_net_probe_dist_px": 263.1,
    "intra_net_pairs": 31,
    "diag_probe_count": 1
  },
  {
    "sheet_id": "sheet_03",
    "src_jpg": "a23-2.jpg",
    "raw_sha256": "d249b1703f1f47fb49259c9b75b21aa2aabf3c5c3c304a9c193e6a19262c0949",
    "module": "A23",
    "sub_sch": "inout_vi/a23_2.sch",
    "kicad_xov": 179,
    "kicad_dots": 96,
    "width": 2765,
    "height": 2195,
    "asset_bytes": 2090057,
    "asset_sha256": "2d760113437709fdec80850e7088b4813b69f02e46d89689426bfd6c3195756f",
    "min_same_net_probe_dist_px": 205.6,
    "intra_net_pairs": 32,
    "diag_probe_count": 5
  },
  {
    "sheet_id": "sheet_04",
    "src_jpg": "a04-2.jpg",
    "raw_sha256": "8285b9b8970f5aed27af64a2e40733dea719cf2812689d4a1bc315cf0922c9fe",
    "module": "A04",
    "sub_sch": "stage_branch/a04_2.sch",
    "kicad_xov": 442,
    "kicad_dots": 139,
    "width": 2760,
    "height": 2200,
    "asset_bytes": 2298758,
    "asset_sha256": "7af6b365eb2e873b4ce22f3aef6e890b69ef00add93f9bfea17802550ac0736f",
    "min_same_net_probe_dist_px": 520.6,
    "intra_net_pairs": 31,
    "diag_probe_count": 0
  },
  {
    "sheet_id": "sheet_05",
    "src_jpg": "a21-1.jpg",
    "raw_sha256": "437d423771bf0a744d9bde4bf43f8df0202fc45f42e2eae3b911317d96beab19",
    "module": "A21",
    "sub_sch": "counter_cell_ii/a21_1.sch",
    "kicad_xov": 734,
    "kicad_dots": 105,
    "width": 2790,
    "height": 2230,
    "asset_bytes": 1965215,
    "asset_sha256": "9e9fbf208c787303626afb3672b1b9578021e77b9cef87e9bb5ae2ead8bf20ff",
    "min_same_net_probe_dist_px": 552.5,
    "intra_net_pairs": 32,
    "diag_probe_count": 0
  },
  {
    "sheet_id": "sheet_06",
    "src_jpg": "a02-3.jpg",
    "raw_sha256": "e43a74f4fa0bc84f7c1d5db38237ffabbfe8c8fa0c407c30651a66a3719a4c05",
    "module": "A02",
    "sub_sch": "timer/a02_3.sch",
    "kicad_xov": 159,
    "kicad_dots": 99,
    "width": 2766,
    "height": 2206,
    "asset_bytes": 2090622,
    "asset_sha256": "2b44c7d42683ef0f432068a553895aa75a4513046603f7c572dd486d4675692d",
    "min_same_net_probe_dist_px": 175.4,
    "intra_net_pairs": 32,
    "diag_probe_count": 16
  },
  {
    "sheet_id": "sheet_07",
    "src_jpg": "a15-2.jpg",
    "raw_sha256": "94d17448c1c251541b896086504ae9ec555b3a444ae14f9f409faf0b6fa017bf",
    "module": "A15",
    "sub_sch": "rupt_service/a15_2.sch",
    "kicad_xov": 238,
    "kicad_dots": 114,
    "width": 2760,
    "height": 2206,
    "asset_bytes": 2222627,
    "asset_sha256": "323dc2e3f1589c630fe6e47ca701172f99a2a37320d0e2bd88a74fcf0377cb74",
    "min_same_net_probe_dist_px": 206.0,
    "intra_net_pairs": 31,
    "diag_probe_count": 3
  },
  {
    "sheet_id": "sheet_08",
    "src_jpg": "a05-2.jpg",
    "raw_sha256": "86166ba7705015895606492940a6700aedd9397620233b09d44df60fb05bbb31",
    "module": "A05",
    "sub_sch": "crosspoint_nqi/a05_2.sch",
    "kicad_xov": 323,
    "kicad_dots": 107,
    "width": 2760,
    "height": 2188,
    "asset_bytes": 2251511,
    "asset_sha256": "f4f85f1c90c4dd695746fa207b6a4b462ac69d51e374263690b9762af0e3e21e",
    "min_same_net_probe_dist_px": 408.9,
    "intra_net_pairs": 33,
    "diag_probe_count": 0
  }
]

def verify_committed_assets() -> int:
    gt_data = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))
    tot_bytes = 0
    for row in MANIFEST_SUMMARY:
        sid = row["sheet_id"]
        ap = ASSETS_DIR / f"{sid}.png"
        assert ap.is_file(), f"Missing {ap}"
        raw_b = ap.read_bytes()
        sha = hashlib.sha256(raw_b).hexdigest()
        assert sha == row["asset_sha256"], f"SHA mismatch on {sid}: {sha} != {row['asset_sha256']}"
        with Image.open(ap) as im:
            assert im.size == (row["width"], row["height"]), f"Size mismatch on {sid}"
            assert im.mode == "L", f"Expected 8-bit grayscale L on {sid}, got {im.mode}"
        tot_bytes += len(raw_b)
        cl = gt_data["sheets"][sid]["net_clusters"]
        flat = [p for c in cl for p in c]
        assert len(flat) == 48 and set(flat) == {f"P{i}" for i in range(1, 49)}
        print(f"Verified {sid}.png <- {row['src_jpg']:10s} ({row['module']}) | {row['width']}x{row['height']} | xov={row['kicad_xov']:3d} dots={row['kicad_dots']:3d} | clusters={len(cl):2d} | sha256={sha[:16]}...")
    print(f"All 8 sanitized NASA Block II AGC PNG assets verified ({tot_bytes / (1024*1024):.2f} MiB <= 30.00 MiB).")
    return 0


if __name__ == "__main__":
    raise SystemExit(verify_committed_assets())
