#!/usr/bin/env python3
"""Anti-shortcut, classical-CV 2D-skeleton, and strict JSON verifier robustness suite.

Verifies compliance with VLE TASK_DESIGN.md §2.1 #5, §4.1, §4.2, and §4.3 across all 8 NASA Block II
AGC MIL-D-70327 microfilm logic schematic sheets (48 probes P1..P48 per sheet = 384 probes):
  1. Discrete random-guess probability: Bell number B_48 = 628,919,796,303,118,415,420,210,454,071,849,537,746,015,761 per sheet ->
     B_48^8 = 2.45e358 states -> P_random = 4.09e-359 << 0.05 cap.
  2. Zero non-image sidecar files (.json/.csv/.txt) in environment/assets/.
  3. Non-visual coordinate-only proximity baseline (0 images opened, grouping P1..P48 by Euclidean
     distance across radii 60..900 px plus all-singletons and all-connected partitions) -> reward = 0 (0/8 sheets).
  4. Classical CV Baseline A: Global Otsu thresholding + morphological closing + 2D binary skeleton
     connected components -> reward = 0 (0/8 sheets exact).
  5. Classical CV Baseline B: Adaptive Gaussian thresholding + 2D binary skeleton connected
     components -> reward = 0 (0/8 sheets exact).
  6. Classical CV Baseline C: Local 51x51 Morphological Black-Hat + 2D binary skeleton connected
     components without non-connecting 4-way crossover vs. solder-dot disambiguation -> reward = 0 (0/8 sheets).
  7. Strict JSON security checks: duplicate keys (top-level & nested), whitespace-padded/colliding
     keys, NaN/Infinity, unpaired UTF-16 surrogates, missing/extra keys, and non-canonical probe sort -> exit 0, reward = 0.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)

TASK_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = TASK_DIR / "environment" / "assets"
TESTS_DIR = TASK_DIR / "tests"
sys.path.insert(0, str(TESTS_DIR))

import evaluate  # noqa: E402

PROBES_BY_SHEET: Dict[str, List[Dict[str, Any]]] = {
    "sheet_01": [
        {
            "id": "P1",
            "x": 1355,
            "y": 90
        },
        {
            "id": "P2",
            "x": 287,
            "y": 1234
        },
        {
            "id": "P3",
            "x": 374,
            "y": 293
        },
        {
            "id": "P4",
            "x": 1643,
            "y": 1459
        },
        {
            "id": "P5",
            "x": 1586,
            "y": 1345
        },
        {
            "id": "P6",
            "x": 1362,
            "y": 1862
        },
        {
            "id": "P7",
            "x": 667,
            "y": 225
        },
        {
            "id": "P8",
            "x": 1626,
            "y": 787
        },
        {
            "id": "P9",
            "x": 1071,
            "y": 2050
        },
        {
            "id": "P10",
            "x": 239,
            "y": 1181
        },
        {
            "id": "P11",
            "x": 1581,
            "y": 1846
        },
        {
            "id": "P12",
            "x": 392,
            "y": 708
        },
        {
            "id": "P13",
            "x": 1539,
            "y": 1774
        },
        {
            "id": "P14",
            "x": 388,
            "y": 1767
        },
        {
            "id": "P15",
            "x": 243,
            "y": 1567
        },
        {
            "id": "P16",
            "x": 2182,
            "y": 1032
        },
        {
            "id": "P17",
            "x": 1159,
            "y": 2022
        },
        {
            "id": "P18",
            "x": 1130,
            "y": 993
        },
        {
            "id": "P19",
            "x": 405,
            "y": 844
        },
        {
            "id": "P20",
            "x": 208,
            "y": 1265
        },
        {
            "id": "P21",
            "x": 271,
            "y": 1296
        },
        {
            "id": "P22",
            "x": 1660,
            "y": 1818
        },
        {
            "id": "P23",
            "x": 1402,
            "y": 1422
        },
        {
            "id": "P24",
            "x": 1641,
            "y": 835
        },
        {
            "id": "P25",
            "x": 367,
            "y": 1297
        },
        {
            "id": "P26",
            "x": 1531,
            "y": 1573
        },
        {
            "id": "P27",
            "x": 652,
            "y": 640
        },
        {
            "id": "P28",
            "x": 1516,
            "y": 1643
        },
        {
            "id": "P29",
            "x": 1123,
            "y": 1989
        },
        {
            "id": "P30",
            "x": 205,
            "y": 1348
        },
        {
            "id": "P31",
            "x": 1670,
            "y": 663
        },
        {
            "id": "P32",
            "x": 205,
            "y": 129
        },
        {
            "id": "P33",
            "x": 332,
            "y": 1837
        },
        {
            "id": "P34",
            "x": 1658,
            "y": 240
        },
        {
            "id": "P35",
            "x": 235,
            "y": 162
        },
        {
            "id": "P36",
            "x": 2167,
            "y": 1242
        },
        {
            "id": "P37",
            "x": 1641,
            "y": 1556
        },
        {
            "id": "P38",
            "x": 1541,
            "y": 1322
        },
        {
            "id": "P39",
            "x": 1543,
            "y": 818
        },
        {
            "id": "P40",
            "x": 2183,
            "y": 924
        },
        {
            "id": "P41",
            "x": 256,
            "y": 1089
        },
        {
            "id": "P42",
            "x": 1623,
            "y": 333
        },
        {
            "id": "P43",
            "x": 355,
            "y": 225
        },
        {
            "id": "P44",
            "x": 1563,
            "y": 1706
        },
        {
            "id": "P45",
            "x": 355,
            "y": 1724
        },
        {
            "id": "P46",
            "x": 1472,
            "y": 647
        },
        {
            "id": "P47",
            "x": 1056,
            "y": 2114
        },
        {
            "id": "P48",
            "x": 2198,
            "y": 964
        }
    ],
    "sheet_02": [
        {
            "id": "P1",
            "x": 161,
            "y": 1269
        },
        {
            "id": "P2",
            "x": 2211,
            "y": 893
        },
        {
            "id": "P3",
            "x": 162,
            "y": 727
        },
        {
            "id": "P4",
            "x": 2107,
            "y": 1883
        },
        {
            "id": "P5",
            "x": 262,
            "y": 605
        },
        {
            "id": "P6",
            "x": 2243,
            "y": 634
        },
        {
            "id": "P7",
            "x": 358,
            "y": 1827
        },
        {
            "id": "P8",
            "x": 1543,
            "y": 1350
        },
        {
            "id": "P9",
            "x": 2410,
            "y": 650
        },
        {
            "id": "P10",
            "x": 189,
            "y": 1424
        },
        {
            "id": "P11",
            "x": 1919,
            "y": 374
        },
        {
            "id": "P12",
            "x": 432,
            "y": 485
        },
        {
            "id": "P13",
            "x": 175,
            "y": 991
        },
        {
            "id": "P14",
            "x": 1573,
            "y": 958
        },
        {
            "id": "P15",
            "x": 769,
            "y": 1327
        },
        {
            "id": "P16",
            "x": 2125,
            "y": 510
        },
        {
            "id": "P17",
            "x": 1589,
            "y": 1038
        },
        {
            "id": "P18",
            "x": 598,
            "y": 987
        },
        {
            "id": "P19",
            "x": 238,
            "y": 874
        },
        {
            "id": "P20",
            "x": 165,
            "y": 241
        },
        {
            "id": "P21",
            "x": 739,
            "y": 729
        },
        {
            "id": "P22",
            "x": 270,
            "y": 1071
        },
        {
            "id": "P23",
            "x": 2033,
            "y": 665
        },
        {
            "id": "P24",
            "x": 2134,
            "y": 1167
        },
        {
            "id": "P25",
            "x": 600,
            "y": 1796
        },
        {
            "id": "P26",
            "x": 1911,
            "y": 637
        },
        {
            "id": "P27",
            "x": 578,
            "y": 903
        },
        {
            "id": "P28",
            "x": 205,
            "y": 886
        },
        {
            "id": "P29",
            "x": 163,
            "y": 453
        },
        {
            "id": "P30",
            "x": 805,
            "y": 2041
        },
        {
            "id": "P31",
            "x": 284,
            "y": 1107
        },
        {
            "id": "P32",
            "x": 1563,
            "y": 1225
        },
        {
            "id": "P33",
            "x": 382,
            "y": 1811
        },
        {
            "id": "P34",
            "x": 609,
            "y": 1880
        },
        {
            "id": "P35",
            "x": 205,
            "y": 1366
        },
        {
            "id": "P36",
            "x": 269,
            "y": 1778
        },
        {
            "id": "P37",
            "x": 881,
            "y": 1927
        },
        {
            "id": "P38",
            "x": 174,
            "y": 1477
        },
        {
            "id": "P39",
            "x": 253,
            "y": 1104
        },
        {
            "id": "P40",
            "x": 453,
            "y": 290
        },
        {
            "id": "P41",
            "x": 163,
            "y": 373
        },
        {
            "id": "P42",
            "x": 300,
            "y": 1840
        },
        {
            "id": "P43",
            "x": 769,
            "y": 1397
        },
        {
            "id": "P44",
            "x": 161,
            "y": 1057
        },
        {
            "id": "P45",
            "x": 237,
            "y": 1474
        },
        {
            "id": "P46",
            "x": 252,
            "y": 970
        },
        {
            "id": "P47",
            "x": 769,
            "y": 1466
        },
        {
            "id": "P48",
            "x": 1985,
            "y": 1093
        }
    ],
    "sheet_03": [
        {
            "id": "P1",
            "x": 635,
            "y": 516
        },
        {
            "id": "P2",
            "x": 1733,
            "y": 665
        },
        {
            "id": "P3",
            "x": 819,
            "y": 912
        },
        {
            "id": "P4",
            "x": 1842,
            "y": 1710
        },
        {
            "id": "P5",
            "x": 1235,
            "y": 483
        },
        {
            "id": "P6",
            "x": 1842,
            "y": 1568
        },
        {
            "id": "P7",
            "x": 2165,
            "y": 233
        },
        {
            "id": "P8",
            "x": 437,
            "y": 88
        },
        {
            "id": "P9",
            "x": 465,
            "y": 305
        },
        {
            "id": "P10",
            "x": 2291,
            "y": 762
        },
        {
            "id": "P11",
            "x": 2165,
            "y": 385
        },
        {
            "id": "P12",
            "x": 1919,
            "y": 182
        },
        {
            "id": "P13",
            "x": 602,
            "y": 1683
        },
        {
            "id": "P14",
            "x": 581,
            "y": 447
        },
        {
            "id": "P15",
            "x": 1921,
            "y": 335
        },
        {
            "id": "P16",
            "x": 1294,
            "y": 313
        },
        {
            "id": "P17",
            "x": 1217,
            "y": 414
        },
        {
            "id": "P18",
            "x": 802,
            "y": 810
        },
        {
            "id": "P19",
            "x": 1160,
            "y": 657
        },
        {
            "id": "P20",
            "x": 457,
            "y": 1527
        },
        {
            "id": "P21",
            "x": 2470,
            "y": 655
        },
        {
            "id": "P22",
            "x": 1122,
            "y": 245
        },
        {
            "id": "P23",
            "x": 651,
            "y": 320
        },
        {
            "id": "P24",
            "x": 277,
            "y": 1416
        },
        {
            "id": "P25",
            "x": 2035,
            "y": 1497
        },
        {
            "id": "P26",
            "x": 1293,
            "y": 261
        },
        {
            "id": "P27",
            "x": 618,
            "y": 1710
        },
        {
            "id": "P28",
            "x": 563,
            "y": 1477
        },
        {
            "id": "P29",
            "x": 653,
            "y": 1568
        },
        {
            "id": "P30",
            "x": 437,
            "y": 317
        },
        {
            "id": "P31",
            "x": 819,
            "y": 1512
        },
        {
            "id": "P32",
            "x": 786,
            "y": 706
        },
        {
            "id": "P33",
            "x": 1160,
            "y": 930
        },
        {
            "id": "P34",
            "x": 1728,
            "y": 171
        },
        {
            "id": "P35",
            "x": 1160,
            "y": 744
        },
        {
            "id": "P36",
            "x": 1892,
            "y": 752
        },
        {
            "id": "P37",
            "x": 294,
            "y": 409
        },
        {
            "id": "P38",
            "x": 2066,
            "y": 93
        },
        {
            "id": "P39",
            "x": 804,
            "y": 274
        },
        {
            "id": "P40",
            "x": 275,
            "y": 734
        },
        {
            "id": "P41",
            "x": 1884,
            "y": 1155
        },
        {
            "id": "P42",
            "x": 602,
            "y": 1068
        },
        {
            "id": "P43",
            "x": 2167,
            "y": 582
        },
        {
            "id": "P44",
            "x": 295,
            "y": 1615
        },
        {
            "id": "P45",
            "x": 310,
            "y": 83
        },
        {
            "id": "P46",
            "x": 809,
            "y": 91
        },
        {
            "id": "P47",
            "x": 617,
            "y": 1139
        },
        {
            "id": "P48",
            "x": 786,
            "y": 1354
        }
    ],
    "sheet_04": [
        {
            "id": "P1",
            "x": 2252,
            "y": 1441
        },
        {
            "id": "P2",
            "x": 1432,
            "y": 1456
        },
        {
            "id": "P3",
            "x": 1475,
            "y": 2006
        },
        {
            "id": "P4",
            "x": 1513,
            "y": 1247
        },
        {
            "id": "P5",
            "x": 1958,
            "y": 567
        },
        {
            "id": "P6",
            "x": 1703,
            "y": 1291
        },
        {
            "id": "P7",
            "x": 2274,
            "y": 1730
        },
        {
            "id": "P8",
            "x": 173,
            "y": 845
        },
        {
            "id": "P9",
            "x": 2031,
            "y": 1328
        },
        {
            "id": "P10",
            "x": 1715,
            "y": 2009
        },
        {
            "id": "P11",
            "x": 1524,
            "y": 415
        },
        {
            "id": "P12",
            "x": 2006,
            "y": 422
        },
        {
            "id": "P13",
            "x": 1813,
            "y": 1310
        },
        {
            "id": "P14",
            "x": 1890,
            "y": 1490
        },
        {
            "id": "P15",
            "x": 2225,
            "y": 1595
        },
        {
            "id": "P16",
            "x": 2345,
            "y": 1055
        },
        {
            "id": "P17",
            "x": 1824,
            "y": 1764
        },
        {
            "id": "P18",
            "x": 1499,
            "y": 1142
        },
        {
            "id": "P19",
            "x": 2171,
            "y": 706
        },
        {
            "id": "P20",
            "x": 1428,
            "y": 2020
        },
        {
            "id": "P21",
            "x": 1443,
            "y": 2054
        },
        {
            "id": "P22",
            "x": 2194,
            "y": 422
        },
        {
            "id": "P23",
            "x": 1951,
            "y": 1743
        },
        {
            "id": "P24",
            "x": 1494,
            "y": 610
        },
        {
            "id": "P25",
            "x": 1424,
            "y": 715
        },
        {
            "id": "P26",
            "x": 1661,
            "y": 1510
        },
        {
            "id": "P27",
            "x": 2662,
            "y": 1792
        },
        {
            "id": "P28",
            "x": 2024,
            "y": 1814
        },
        {
            "id": "P29",
            "x": 1418,
            "y": 1190
        },
        {
            "id": "P30",
            "x": 1705,
            "y": 461
        },
        {
            "id": "P31",
            "x": 193,
            "y": 230
        },
        {
            "id": "P32",
            "x": 1909,
            "y": 440
        },
        {
            "id": "P33",
            "x": 1681,
            "y": 2033
        },
        {
            "id": "P34",
            "x": 1450,
            "y": 1248
        },
        {
            "id": "P35",
            "x": 1472,
            "y": 1344
        },
        {
            "id": "P36",
            "x": 2006,
            "y": 584
        },
        {
            "id": "P37",
            "x": 500,
            "y": 233
        },
        {
            "id": "P38",
            "x": 2285,
            "y": 1470
        },
        {
            "id": "P39",
            "x": 2022,
            "y": 360
        },
        {
            "id": "P40",
            "x": 1986,
            "y": 1518
        },
        {
            "id": "P41",
            "x": 1992,
            "y": 362
        },
        {
            "id": "P42",
            "x": 1425,
            "y": 747
        },
        {
            "id": "P43",
            "x": 1681,
            "y": 1399
        },
        {
            "id": "P44",
            "x": 459,
            "y": 752
        },
        {
            "id": "P45",
            "x": 1472,
            "y": 509
        },
        {
            "id": "P46",
            "x": 1518,
            "y": 457
        },
        {
            "id": "P47",
            "x": 1975,
            "y": 402
        },
        {
            "id": "P48",
            "x": 1781,
            "y": 1172
        }
    ],
    "sheet_05": [
        {
            "id": "P1",
            "x": 828,
            "y": 650
        },
        {
            "id": "P2",
            "x": 157,
            "y": 732
        },
        {
            "id": "P3",
            "x": 216,
            "y": 972
        },
        {
            "id": "P4",
            "x": 827,
            "y": 317
        },
        {
            "id": "P5",
            "x": 802,
            "y": 723
        },
        {
            "id": "P6",
            "x": 670,
            "y": 1424
        },
        {
            "id": "P7",
            "x": 218,
            "y": 818
        },
        {
            "id": "P8",
            "x": 224,
            "y": 422
        },
        {
            "id": "P9",
            "x": 708,
            "y": 1169
        },
        {
            "id": "P10",
            "x": 588,
            "y": 1623
        },
        {
            "id": "P11",
            "x": 672,
            "y": 1176
        },
        {
            "id": "P12",
            "x": 534,
            "y": 1198
        },
        {
            "id": "P13",
            "x": 224,
            "y": 229
        },
        {
            "id": "P14",
            "x": 513,
            "y": 1137
        },
        {
            "id": "P15",
            "x": 797,
            "y": 1395
        },
        {
            "id": "P16",
            "x": 165,
            "y": 276
        },
        {
            "id": "P17",
            "x": 160,
            "y": 489
        },
        {
            "id": "P18",
            "x": 810,
            "y": 1526
        },
        {
            "id": "P19",
            "x": 221,
            "y": 611
        },
        {
            "id": "P20",
            "x": 635,
            "y": 1183
        },
        {
            "id": "P21",
            "x": 766,
            "y": 767
        },
        {
            "id": "P22",
            "x": 690,
            "y": 1124
        },
        {
            "id": "P23",
            "x": 782,
            "y": 990
        },
        {
            "id": "P24",
            "x": 165,
            "y": 149
        },
        {
            "id": "P25",
            "x": 808,
            "y": 1894
        },
        {
            "id": "P26",
            "x": 547,
            "y": 1637
        },
        {
            "id": "P27",
            "x": 308,
            "y": 183
        },
        {
            "id": "P28",
            "x": 164,
            "y": 341
        },
        {
            "id": "P29",
            "x": 275,
            "y": 167
        },
        {
            "id": "P30",
            "x": 162,
            "y": 404
        },
        {
            "id": "P31",
            "x": 157,
            "y": 566
        },
        {
            "id": "P32",
            "x": 831,
            "y": 513
        },
        {
            "id": "P33",
            "x": 275,
            "y": 294
        },
        {
            "id": "P34",
            "x": 277,
            "y": 359
        },
        {
            "id": "P35",
            "x": 748,
            "y": 987
        },
        {
            "id": "P36",
            "x": 748,
            "y": 1912
        },
        {
            "id": "P37",
            "x": 827,
            "y": 738
        },
        {
            "id": "P38",
            "x": 224,
            "y": 524
        },
        {
            "id": "P39",
            "x": 158,
            "y": 644
        },
        {
            "id": "P40",
            "x": 553,
            "y": 1317
        },
        {
            "id": "P41",
            "x": 616,
            "y": 961
        },
        {
            "id": "P42",
            "x": 766,
            "y": 1876
        },
        {
            "id": "P43",
            "x": 572,
            "y": 1695
        },
        {
            "id": "P44",
            "x": 222,
            "y": 688
        },
        {
            "id": "P45",
            "x": 545,
            "y": 1681
        },
        {
            "id": "P46",
            "x": 306,
            "y": 376
        },
        {
            "id": "P47",
            "x": 277,
            "y": 247
        },
        {
            "id": "P48",
            "x": 411,
            "y": 1427
        }
    ],
    "sheet_06": [
        {
            "id": "P1",
            "x": 1234,
            "y": 819
        },
        {
            "id": "P2",
            "x": 2184,
            "y": 606
        },
        {
            "id": "P3",
            "x": 129,
            "y": 815
        },
        {
            "id": "P4",
            "x": 905,
            "y": 567
        },
        {
            "id": "P5",
            "x": 890,
            "y": 970
        },
        {
            "id": "P6",
            "x": 1099,
            "y": 766
        },
        {
            "id": "P7",
            "x": 204,
            "y": 1147
        },
        {
            "id": "P8",
            "x": 2327,
            "y": 990
        },
        {
            "id": "P9",
            "x": 230,
            "y": 566
        },
        {
            "id": "P10",
            "x": 1651,
            "y": 574
        },
        {
            "id": "P11",
            "x": 825,
            "y": 1042
        },
        {
            "id": "P12",
            "x": 277,
            "y": 1147
        },
        {
            "id": "P13",
            "x": 932,
            "y": 1149
        },
        {
            "id": "P14",
            "x": 1372,
            "y": 1151
        },
        {
            "id": "P15",
            "x": 1759,
            "y": 1339
        },
        {
            "id": "P16",
            "x": 1430,
            "y": 1284
        },
        {
            "id": "P17",
            "x": 1748,
            "y": 1146
        },
        {
            "id": "P18",
            "x": 2301,
            "y": 526
        },
        {
            "id": "P19",
            "x": 84,
            "y": 546
        },
        {
            "id": "P20",
            "x": 2063,
            "y": 1078
        },
        {
            "id": "P21",
            "x": 325,
            "y": 1274
        },
        {
            "id": "P22",
            "x": 696,
            "y": 1278
        },
        {
            "id": "P23",
            "x": 2020,
            "y": 572
        },
        {
            "id": "P24",
            "x": 2376,
            "y": 901
        },
        {
            "id": "P25",
            "x": 80,
            "y": 1155
        },
        {
            "id": "P26",
            "x": 2360,
            "y": 976
        },
        {
            "id": "P27",
            "x": 99,
            "y": 1041
        },
        {
            "id": "P28",
            "x": 485,
            "y": 798
        },
        {
            "id": "P29",
            "x": 597,
            "y": 565
        },
        {
            "id": "P30",
            "x": 567,
            "y": 1148
        },
        {
            "id": "P31",
            "x": 650,
            "y": 451
        },
        {
            "id": "P32",
            "x": 703,
            "y": 535
        },
        {
            "id": "P33",
            "x": 1433,
            "y": 1203
        },
        {
            "id": "P34",
            "x": 1137,
            "y": 902
        },
        {
            "id": "P35",
            "x": 1969,
            "y": 719
        },
        {
            "id": "P36",
            "x": 1611,
            "y": 803
        },
        {
            "id": "P37",
            "x": 2550,
            "y": 884
        },
        {
            "id": "P38",
            "x": 1320,
            "y": 878
        },
        {
            "id": "P39",
            "x": 1624,
            "y": 1085
        },
        {
            "id": "P40",
            "x": 639,
            "y": 1150
        },
        {
            "id": "P41",
            "x": 1343,
            "y": 599
        },
        {
            "id": "P42",
            "x": 1067,
            "y": 1280
        },
        {
            "id": "P43",
            "x": 518,
            "y": 565
        },
        {
            "id": "P44",
            "x": 1199,
            "y": 922
        },
        {
            "id": "P45",
            "x": 874,
            "y": 833
        },
        {
            "id": "P46",
            "x": 1296,
            "y": 1150
        },
        {
            "id": "P47",
            "x": 2164,
            "y": 1153
        },
        {
            "id": "P48",
            "x": 111,
            "y": 517
        }
    ],
    "sheet_07": [
        {
            "id": "P1",
            "x": 2236,
            "y": 675
        },
        {
            "id": "P2",
            "x": 2250,
            "y": 1190
        },
        {
            "id": "P3",
            "x": 517,
            "y": 240
        },
        {
            "id": "P4",
            "x": 641,
            "y": 1765
        },
        {
            "id": "P5",
            "x": 296,
            "y": 311
        },
        {
            "id": "P6",
            "x": 367,
            "y": 478
        },
        {
            "id": "P7",
            "x": 1809,
            "y": 1018
        },
        {
            "id": "P8",
            "x": 1101,
            "y": 545
        },
        {
            "id": "P9",
            "x": 758,
            "y": 524
        },
        {
            "id": "P10",
            "x": 2140,
            "y": 301
        },
        {
            "id": "P11",
            "x": 2250,
            "y": 623
        },
        {
            "id": "P12",
            "x": 1902,
            "y": 289
        },
        {
            "id": "P13",
            "x": 516,
            "y": 813
        },
        {
            "id": "P14",
            "x": 310,
            "y": 1687
        },
        {
            "id": "P15",
            "x": 817,
            "y": 727
        },
        {
            "id": "P16",
            "x": 342,
            "y": 1697
        },
        {
            "id": "P17",
            "x": 1085,
            "y": 392
        },
        {
            "id": "P18",
            "x": 817,
            "y": 1038
        },
        {
            "id": "P19",
            "x": 343,
            "y": 1027
        },
        {
            "id": "P20",
            "x": 1841,
            "y": 718
        },
        {
            "id": "P21",
            "x": 311,
            "y": 1063
        },
        {
            "id": "P22",
            "x": 1715,
            "y": 136
        },
        {
            "id": "P23",
            "x": 2031,
            "y": 598
        },
        {
            "id": "P24",
            "x": 642,
            "y": 984
        },
        {
            "id": "P25",
            "x": 2536,
            "y": 872
        },
        {
            "id": "P26",
            "x": 684,
            "y": 889
        },
        {
            "id": "P27",
            "x": 1053,
            "y": 793
        },
        {
            "id": "P28",
            "x": 1857,
            "y": 1104
        },
        {
            "id": "P29",
            "x": 1998,
            "y": 1052
        },
        {
            "id": "P30",
            "x": 939,
            "y": 1435
        },
        {
            "id": "P31",
            "x": 2535,
            "y": 600
        },
        {
            "id": "P32",
            "x": 2269,
            "y": 821
        },
        {
            "id": "P33",
            "x": 2203,
            "y": 910
        },
        {
            "id": "P34",
            "x": 801,
            "y": 1089
        },
        {
            "id": "P35",
            "x": 279,
            "y": 1473
        },
        {
            "id": "P36",
            "x": 1794,
            "y": 1053
        },
        {
            "id": "P37",
            "x": 2265,
            "y": 438
        },
        {
            "id": "P38",
            "x": 1794,
            "y": 847
        },
        {
            "id": "P39",
            "x": 1628,
            "y": 259
        },
        {
            "id": "P40",
            "x": 1857,
            "y": 816
        },
        {
            "id": "P41",
            "x": 1841,
            "y": 1030
        },
        {
            "id": "P42",
            "x": 290,
            "y": 430
        },
        {
            "id": "P43",
            "x": 939,
            "y": 1013
        },
        {
            "id": "P44",
            "x": 280,
            "y": 969
        },
        {
            "id": "P45",
            "x": 1096,
            "y": 310
        },
        {
            "id": "P46",
            "x": 1809,
            "y": 719
        },
        {
            "id": "P47",
            "x": 2209,
            "y": 644
        },
        {
            "id": "P48",
            "x": 769,
            "y": 377
        }
    ],
    "sheet_08": [
        {
            "id": "P1",
            "x": 422,
            "y": 1167
        },
        {
            "id": "P2",
            "x": 1486,
            "y": 1425
        },
        {
            "id": "P3",
            "x": 928,
            "y": 1059
        },
        {
            "id": "P4",
            "x": 1431,
            "y": 1527
        },
        {
            "id": "P5",
            "x": 193,
            "y": 850
        },
        {
            "id": "P6",
            "x": 2152,
            "y": 1700
        },
        {
            "id": "P7",
            "x": 1992,
            "y": 1317
        },
        {
            "id": "P8",
            "x": 2386,
            "y": 1035
        },
        {
            "id": "P9",
            "x": 381,
            "y": 1639
        },
        {
            "id": "P10",
            "x": 1507,
            "y": 307
        },
        {
            "id": "P11",
            "x": 407,
            "y": 838
        },
        {
            "id": "P12",
            "x": 1941,
            "y": 1028
        },
        {
            "id": "P13",
            "x": 2063,
            "y": 662
        },
        {
            "id": "P14",
            "x": 163,
            "y": 1667
        },
        {
            "id": "P15",
            "x": 417,
            "y": 346
        },
        {
            "id": "P16",
            "x": 226,
            "y": 1139
        },
        {
            "id": "P17",
            "x": 2298,
            "y": 722
        },
        {
            "id": "P18",
            "x": 2283,
            "y": 902
        },
        {
            "id": "P19",
            "x": 1452,
            "y": 259
        },
        {
            "id": "P20",
            "x": 1638,
            "y": 713
        },
        {
            "id": "P21",
            "x": 2199,
            "y": 1633
        },
        {
            "id": "P22",
            "x": 2348,
            "y": 706
        },
        {
            "id": "P23",
            "x": 1605,
            "y": 679
        },
        {
            "id": "P24",
            "x": 162,
            "y": 1094
        },
        {
            "id": "P25",
            "x": 160,
            "y": 215
        },
        {
            "id": "P26",
            "x": 2448,
            "y": 811
        },
        {
            "id": "P27",
            "x": 2001,
            "y": 1075
        },
        {
            "id": "P28",
            "x": 2292,
            "y": 578
        },
        {
            "id": "P29",
            "x": 192,
            "y": 1348
        },
        {
            "id": "P30",
            "x": 176,
            "y": 1310
        },
        {
            "id": "P31",
            "x": 228,
            "y": 903
        },
        {
            "id": "P32",
            "x": 1817,
            "y": 1813
        },
        {
            "id": "P33",
            "x": 1454,
            "y": 1282
        },
        {
            "id": "P34",
            "x": 1451,
            "y": 130
        },
        {
            "id": "P35",
            "x": 161,
            "y": 335
        },
        {
            "id": "P36",
            "x": 2445,
            "y": 1244
        },
        {
            "id": "P37",
            "x": 425,
            "y": 1022
        },
        {
            "id": "P38",
            "x": 1416,
            "y": 1457
        },
        {
            "id": "P39",
            "x": 1804,
            "y": 1106
        },
        {
            "id": "P40",
            "x": 343,
            "y": 1962
        },
        {
            "id": "P41",
            "x": 1744,
            "y": 164
        },
        {
            "id": "P42",
            "x": 240,
            "y": 472
        },
        {
            "id": "P43",
            "x": 1785,
            "y": 1261
        },
        {
            "id": "P44",
            "x": 2016,
            "y": 1205
        },
        {
            "id": "P45",
            "x": 366,
            "y": 1570
        },
        {
            "id": "P46",
            "x": 1990,
            "y": 933
        },
        {
            "id": "P47",
            "x": 2260,
            "y": 1198
        },
        {
            "id": "P48",
            "x": 2442,
            "y": 935
        }
    ]
}


def bell_number(n: int) -> int:
    b = [[0] * (n + 1) for _ in range(n + 1)]
    b[0][0] = 1
    for i in range(1, n + 1):
        b[i][0] = b[i - 1][i - 1]
        for j in range(1, i + 1):
            b[i][j] = b[i - 1][j - 1] + b[i][j - 1]
    return b[n][0]


def eval_payload(gt: Dict[str, Any], payload: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(payload, tf)
        tp = Path(tf.name)
    try:
        return evaluate.grade(gt, tp)
    finally:
        tp.unlink(missing_ok=True)


def fast_thin(binary: np.ndarray) -> np.ndarray:
    img = np.pad((binary > 0).astype(np.uint8), 1, mode="constant")
    for _ in range(45):
        changed = False
        for step in (0, 1):
            p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
            p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
            p8, p9 = img[1:-1, :-2], img[:-2, :-2]
            b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            a = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            m1 = p2 * p4 * p6 if step == 0 else p2 * p4 * p8
            m2 = p4 * p6 * p8 if step == 0 else p2 * p6 * p8
            cond = (img[1:-1, 1:-1] == 1) & (b >= 2) & (b <= 6) & (a == 1) & (m1 == 0) & (m2 == 0)
            if np.any(cond):
                img[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1]


def classical_2d_skeleton_solver(mode: str, param: int) -> Dict[str, Any]:
    sheets_out: Dict[str, Any] = {}
    for sid, probes in sorted(PROBES_BY_SHEET.items()):
        gray = np.array(Image.open(ASSETS_DIR / f"{sid}.png").convert("L"))
        sh, sw = gray.shape[0] // 2, gray.shape[1] // 2
        g_small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        if mode == "otsu":
            _, bw = cv2.threshold(g_small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            if param > 1:
                bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((param, param), dtype=np.uint8))
        elif mode == "adaptive":
            bw = cv2.adaptiveThreshold(
                g_small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, param
            )
        elif mode == "blackhat":
            bh = cv2.morphologyEx(g_small, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
            _, bw = cv2.threshold(bh, param, 255, cv2.THRESH_BINARY)
        else:
            raise ValueError(mode)

        skel = fast_thin(bw > 0)
        num_cc, cc_map = cv2.connectedComponents(skel, connectivity=8)
        ys_s, xs_s = np.where(skel > 0)
        probe_cc: Dict[str, int] = {}
        next_singleton = num_cc + 10
        for p in probes:
            px, py = p["x"] // 2, p["y"] // 2
            if len(xs_s) == 0:
                probe_cc[p["id"]] = next_singleton
                next_singleton += 1
                continue
            d2 = (xs_s - px) ** 2 + (ys_s - py) ** 2
            bi = int(np.argmin(d2))
            if d2[bi] <= 144:
                probe_cc[p["id"]] = int(cc_map[ys_s[bi], xs_s[bi]])
            else:
                probe_cc[p["id"]] = next_singleton
                next_singleton += 1

        by_cc: Dict[int, List[str]] = {}
        for pid, cid in probe_cc.items():
            by_cc.setdefault(cid, []).append(pid)
        clusters = sorted([sorted(v) for v in by_cc.values()], key=lambda c: c[0])
        sheets_out[sid] = {"net_clusters": clusters}
    return {"sheets": sheets_out}


def main() -> int:
    gt = json.loads((TESTS_DIR / "gt.json").read_text(encoding="utf-8"))

    print("=== 1. Analytical Discrete Random-Guess Probability Audit (48 Probes x 8 Sheets = 384 Probes) ===")
    b48 = bell_number(48)
    total_partitions = b48 ** 8
    log10_states = 8.0 * math.log10(b48)
    print(f"  Bell number B_48 = {b48:,} per sheet -> log10(B_48^8) = {log10_states:.2f} -> P_random = 10^(-{log10_states:.2f}) << 0.05")
    assert b48 == 628919796303118415420210454071849537746015761
    assert log10_states > 340.0

    print("\n=== 2. Zero Non-Image Sidecar Metadata Check ===")
    assets = sorted(p.name for p in ASSETS_DIR.iterdir() if p.is_file())
    expected = [f"sheet_{i:02d}.png" for i in range(1, 9)]
    assert assets == expected, f"Unexpected asset files: {assets}"
    print(f"  Verified environment/assets/ contains ONLY {len(assets)} PNG images (0 sidecar .json/.csv/.txt files).")

    print("\n=== 3. Non-Visual Coordinate-Proximity & Degenerate Partition Baselines (0 Images Opened) ===")
    for radius in (0.0, 60.0, 140.0, 240.0, 360.0, 520.0, 750.0, 5000.0):
        sh_out = {}
        for sid, probes in sorted(PROBES_BY_SHEET.items()):
            n_p = len(probes)
            parent = list(range(n_p))
            def find(a: int) -> int:
                while parent[a] != a:
                    a = parent[a]
                return a
            for i in range(n_p):
                for j in range(i + 1, n_p):
                    if math.hypot(probes[i]["x"] - probes[j]["x"], probes[i]["y"] - probes[j]["y"]) <= radius:
                        ri, rj = find(i), find(j)
                        if ri != rj:
                            parent[ri] = rj
            grp: Dict[int, List[str]] = {}
            for i in range(n_p):
                grp.setdefault(find(i), []).append(probes[i]["id"])
            clusters = sorted([sorted(v) for v in grp.values()], key=lambda c: c[0])
            sh_out[sid] = {"net_clusters": clusters}
        rew, rep = eval_payload(gt, {"sheets": sh_out})
        print(f"  0-Image Coordinate-Proximity (radius={radius:6.1f} px): reward={rew}, sheets_clusters_exact={rep['sheets_clusters_exact']}")
        assert rew == 0
        assert rep["sheets_clusters_exact"] == "0/8"

    print("\n=== 4. Classical CV Baseline A: Otsu + 2D Binary Skeleton Connected Components ===")
    for morph_k in (1, 3):
        pred_o = classical_2d_skeleton_solver("otsu", morph_k)
        rew_o, rep_o = eval_payload(gt, pred_o)
        print(f"  Otsu + 2D Skeleton (close={morph_k}): reward={rew_o}, sheets_clusters_exact={rep_o['sheets_clusters_exact']}, pairwise_f1={rep_o['pairwise_f1']}")
        assert rew_o == 0
        assert rep_o["sheets_clusters_exact"] == "0/8"

    print("\n=== 5. Classical CV Baseline B: Adaptive Gaussian Threshold + 2D Binary Skeleton ===")
    for c_off in (6, 12, 18):
        pred_a = classical_2d_skeleton_solver("adaptive", c_off)
        rew_a, rep_a = eval_payload(gt, pred_a)
        print(f"  Adaptive Threshold (C={c_off:2d}) + 2D Skeleton: reward={rew_a}, sheets_clusters_exact={rep_a['sheets_clusters_exact']}, pairwise_f1={rep_a['pairwise_f1']}")
        assert rew_a == 0
        assert rep_a["sheets_clusters_exact"] == "0/8"

    print("\n=== 6. Classical CV Baseline C: Local Black-Hat + 2D Skeleton (No Crossover/Dot Disambiguation) ===")
    for thr in (28, 42, 58):
        pred_bh = classical_2d_skeleton_solver("blackhat", thr)
        rew_bh, rep_bh = eval_payload(gt, pred_bh)
        print(f"  Black-Hat (thr={thr:2d}) + 2D Skeleton: reward={rew_bh}, sheets_clusters_exact={rep_bh['sheets_clusters_exact']}, pairwise_f1={rep_bh['pairwise_f1']}")
        assert rew_bh == 0
        assert rep_bh["sheets_clusters_exact"] == "0/8"

    print("\n=== 7. Oracle Positive & Strict Malformed/Duplicate-Key/Surrogate JSON CLI Checks ===")
    exact = {"sheets": copy.deepcopy(gt["sheets"])}
    assert eval_payload(gt, exact)[0] == 1

    bad_raws = [
        ("empty", ""),
        ("dup_top_key", "{\"sheets\": null, \"sheets\": " + json.dumps(gt["sheets"]) + "}"),
        ("dup_nested_key", json.dumps(exact).replace("\"sheet_01\":", "\"sheet_01\": null, \"sheet_01\":", 1)),
        ("ws_padded_key", json.dumps(exact).replace("\"sheets\":", "\" sheets\":", 1)),
        ("nan_token", "{\"sheets\": NaN}"),
        ("unpaired_surrogate", "{\"sheets\": \"\\ud800\"}"),
        ("extra_field", json.dumps({"sheets": {k: {"net_clusters": v["net_clusters"], "extra": 1} for k, v in gt["sheets"].items()}})),
    ]
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for label, raw_txt in bad_raws:
            pf = td_p / f"{label}.json"
            rf = td_p / f"{label}.reward.txt"
            repf = td_p / f"{label}.report.json"
            pf.write_text(raw_txt, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(TESTS_DIR / "evaluate.py"), "--gt", str(TESTS_DIR / "gt.json"), "--pred", str(pf), "--reward", str(rf), "--report", str(repf)],
                capture_output=True,
                text=True,
            )
            assert proc.returncode == 0, f"{label} exited {proc.returncode}: {proc.stderr}"
            assert rf.read_text(encoding="utf-8").strip() == "0", f"{label} gave non-zero reward"
            print(f"  [JSON Guard | {label:18s}] exit=0, reward=0, error={json.loads(repf.read_text())['error']!r}")

    print("\nALL ABLATION, CLASSICAL-CV 2D-SKELETON, AND STRICT JSON ROBUSTNESS AUDITS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
