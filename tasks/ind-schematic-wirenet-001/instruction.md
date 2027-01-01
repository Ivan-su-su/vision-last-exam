# Dense Aerospace Logic Schematic Wire-Net Equivalence Partitioning

## Problem Overview

The directory `/workspace/` contains **8 high-resolution monochrome microfilm scans of dense aerospace digital logic schematics** (`MIL-D-70327` drafting standard):

- `/workspace/sheet_01.png` through `/workspace/sheet_08.png` (`2760 x 2188` to `2802 x 2230` px lossless 8-bit grayscale PNGs).

On each sheet, **48 wire-probe locations** (`P1` through `P48`, `384` probes total across the 8 sheets) are anchored at exact pixel coordinates `(x, y)` directly on straight conducting wire segments (where `(0, 0)` is the top-left pixel of the image, `x` increases rightward, and `y` increases downward).

Your task is to trace the physical **drawn conducting wire nets** across dense multi-wire crossbar buses and cross-coupled flip-flop latches on every sheet and partition `P1`..`P48` into their exact **electrical wire-net equivalence classes** (`net_clusters`).

---

## Electrical Schematic Wire-Tracing Rules

1. **Direct drawn-wire continuity:**
   - Trace strictly along **continuous drawn dark conducting wire lines** (`horizontal` segments, `vertical` bus columns, and `diagonal` cross-coupled flip-flop latch lines).

2. **Stop at all component and terminal symbol boundaries (non-conducting barriers):**
   - Do **not** trace through or across any logic-gate or connector symbol outline, including:
     - Curved D-shield **NOR logic-gate bodies** (both standard NOR gates with a small hollow output inversion circle `o` at the right apex and expander NOR gates with a solid black wedge nose, as well as the solid black `►` input arrowheads along gate backplates—distinct input pins entering the same gate backplate are electrically separate unless explicitly joined by a drawn wire outside the gate).
     - Numbered stadium/oval **backplane pin connectors** (e.g., `(101)`..`(471)`).
     - Small circular **signal-port terminal bubbles** (`o`), upward **tie-off arrows** (`(1)`, `(2)`), and **chassis/ground symbols**.
   - **Printed text annotations are non-conducting:** Signal mnemonics, pin designators, and gate numbers printed near or alongside wires (e.g., `RG`, `WY`, `NE147/`, `NEXST0/`, `SQ5/`) are non-conducting labels. Never merge two disconnected wires merely because they carry similar text labels or pass adjacent to printed characters; wires connect **only** via continuous drawn conducting wire lines.

3. **Connecting electrical junctions vs. non-connecting crossovers:**
   - **Connecting junctions:**
     - A `2-way` wire corner (`L`-bend),
     - A `3-way` `T`-intersection where one wire terminates onto another wire, or
     - A `4-way` `+` intersection marked with an explicit **filled circular solder dot (`•`)** centered at the intersection
     electrically **connects** all meeting wire branches into the same wire net.
   - **Non-connecting crossovers:**
     - An **un-dotted `4-way` `+` orthogonal wire crossing** (two straight perpendicular wires crossing without a centered filled circular solder dot) or an **un-dotted diagonal `X` flip-flop latch crossing** is a **non-connecting crossover**: the two crossing wires pass over each other **without** electrical contact (continue straight across the crossing; never turn onto the perpendicular or opposite diagonal crossing wire).

---

## Coordinate-Anchored Wire Probes (`P1` .. `P48` per Sheet)

- **`/workspace/sheet_01.png`** (`2802 x 2230` px): `P1=(1355, 90)`, `P2=(287, 1234)`, `P3=(374, 293)`, `P4=(1643, 1459)`, `P5=(1586, 1345)`, `P6=(1362, 1862)`, `P7=(667, 225)`, `P8=(1626, 787)`, `P9=(1071, 2050)`, `P10=(239, 1181)`, `P11=(1581, 1846)`, `P12=(392, 708)`, `P13=(1539, 1774)`, `P14=(388, 1767)`, `P15=(243, 1567)`, `P16=(2182, 1032)`, `P17=(1159, 2022)`, `P18=(1130, 993)`, `P19=(405, 844)`, `P20=(208, 1265)`, `P21=(271, 1296)`, `P22=(1660, 1818)`, `P23=(1402, 1422)`, `P24=(1641, 835)`, `P25=(367, 1297)`, `P26=(1531, 1573)`, `P27=(652, 640)`, `P28=(1516, 1643)`, `P29=(1123, 1989)`, `P30=(205, 1348)`, `P31=(1670, 663)`, `P32=(205, 129)`, `P33=(332, 1837)`, `P34=(1658, 240)`, `P35=(235, 162)`, `P36=(2167, 1242)`, `P37=(1641, 1556)`, `P38=(1541, 1322)`, `P39=(1543, 818)`, `P40=(2183, 924)`, `P41=(256, 1089)`, `P42=(1623, 333)`, `P43=(355, 225)`, `P44=(1563, 1706)`, `P45=(355, 1724)`, `P46=(1472, 647)`, `P47=(1056, 2114)`, `P48=(2198, 964)`
- **`/workspace/sheet_02.png`** (`2766 x 2194` px): `P1=(161, 1269)`, `P2=(2211, 893)`, `P3=(162, 727)`, `P4=(2107, 1883)`, `P5=(262, 605)`, `P6=(2243, 634)`, `P7=(358, 1827)`, `P8=(1543, 1350)`, `P9=(2410, 650)`, `P10=(189, 1424)`, `P11=(1919, 374)`, `P12=(432, 485)`, `P13=(175, 991)`, `P14=(1573, 958)`, `P15=(769, 1327)`, `P16=(2125, 510)`, `P17=(1589, 1038)`, `P18=(598, 987)`, `P19=(238, 874)`, `P20=(165, 241)`, `P21=(739, 729)`, `P22=(270, 1071)`, `P23=(2033, 665)`, `P24=(2134, 1167)`, `P25=(600, 1796)`, `P26=(1911, 637)`, `P27=(578, 903)`, `P28=(205, 886)`, `P29=(163, 453)`, `P30=(805, 2041)`, `P31=(284, 1107)`, `P32=(1563, 1225)`, `P33=(382, 1811)`, `P34=(609, 1880)`, `P35=(205, 1366)`, `P36=(269, 1778)`, `P37=(881, 1927)`, `P38=(174, 1477)`, `P39=(253, 1104)`, `P40=(453, 290)`, `P41=(163, 373)`, `P42=(300, 1840)`, `P43=(769, 1397)`, `P44=(161, 1057)`, `P45=(237, 1474)`, `P46=(252, 970)`, `P47=(769, 1466)`, `P48=(1985, 1093)`
- **`/workspace/sheet_03.png`** (`2765 x 2195` px): `P1=(635, 516)`, `P2=(1733, 665)`, `P3=(819, 912)`, `P4=(1842, 1710)`, `P5=(1235, 483)`, `P6=(1842, 1568)`, `P7=(2165, 233)`, `P8=(437, 88)`, `P9=(465, 305)`, `P10=(2291, 762)`, `P11=(2165, 385)`, `P12=(1919, 182)`, `P13=(602, 1683)`, `P14=(581, 447)`, `P15=(1921, 335)`, `P16=(1294, 313)`, `P17=(1217, 414)`, `P18=(802, 810)`, `P19=(1160, 657)`, `P20=(457, 1527)`, `P21=(2470, 655)`, `P22=(1122, 245)`, `P23=(651, 320)`, `P24=(277, 1416)`, `P25=(2035, 1497)`, `P26=(1293, 261)`, `P27=(618, 1710)`, `P28=(563, 1477)`, `P29=(653, 1568)`, `P30=(437, 317)`, `P31=(819, 1512)`, `P32=(786, 706)`, `P33=(1160, 930)`, `P34=(1728, 171)`, `P35=(1160, 744)`, `P36=(1892, 752)`, `P37=(294, 409)`, `P38=(2066, 93)`, `P39=(804, 274)`, `P40=(275, 734)`, `P41=(1884, 1155)`, `P42=(602, 1068)`, `P43=(2167, 582)`, `P44=(295, 1615)`, `P45=(310, 83)`, `P46=(809, 91)`, `P47=(617, 1139)`, `P48=(786, 1354)`
- **`/workspace/sheet_04.png`** (`2760 x 2200` px): `P1=(2252, 1441)`, `P2=(1432, 1456)`, `P3=(1475, 2006)`, `P4=(1513, 1247)`, `P5=(1958, 567)`, `P6=(1703, 1291)`, `P7=(2274, 1730)`, `P8=(173, 845)`, `P9=(2031, 1328)`, `P10=(1715, 2009)`, `P11=(1524, 415)`, `P12=(2006, 422)`, `P13=(1813, 1310)`, `P14=(1890, 1490)`, `P15=(2225, 1595)`, `P16=(2345, 1055)`, `P17=(1824, 1764)`, `P18=(1499, 1142)`, `P19=(2171, 706)`, `P20=(1428, 2020)`, `P21=(1443, 2054)`, `P22=(2194, 422)`, `P23=(1951, 1743)`, `P24=(1494, 610)`, `P25=(1424, 715)`, `P26=(1661, 1510)`, `P27=(2662, 1792)`, `P28=(2024, 1814)`, `P29=(1418, 1190)`, `P30=(1705, 461)`, `P31=(193, 230)`, `P32=(1909, 440)`, `P33=(1681, 2033)`, `P34=(1450, 1248)`, `P35=(1472, 1344)`, `P36=(2006, 584)`, `P37=(500, 233)`, `P38=(2285, 1470)`, `P39=(2022, 360)`, `P40=(1986, 1518)`, `P41=(1992, 362)`, `P42=(1425, 747)`, `P43=(1681, 1399)`, `P44=(459, 752)`, `P45=(1472, 509)`, `P46=(1518, 457)`, `P47=(1975, 402)`, `P48=(1781, 1172)`
- **`/workspace/sheet_05.png`** (`2790 x 2230` px): `P1=(828, 650)`, `P2=(157, 732)`, `P3=(216, 972)`, `P4=(827, 317)`, `P5=(802, 723)`, `P6=(670, 1424)`, `P7=(218, 818)`, `P8=(224, 422)`, `P9=(708, 1169)`, `P10=(588, 1623)`, `P11=(672, 1176)`, `P12=(534, 1198)`, `P13=(224, 229)`, `P14=(513, 1137)`, `P15=(797, 1395)`, `P16=(165, 276)`, `P17=(160, 489)`, `P18=(810, 1526)`, `P19=(221, 611)`, `P20=(635, 1183)`, `P21=(766, 767)`, `P22=(690, 1124)`, `P23=(782, 990)`, `P24=(165, 149)`, `P25=(808, 1894)`, `P26=(547, 1637)`, `P27=(308, 183)`, `P28=(164, 341)`, `P29=(275, 167)`, `P30=(162, 404)`, `P31=(157, 566)`, `P32=(831, 513)`, `P33=(275, 294)`, `P34=(277, 359)`, `P35=(748, 987)`, `P36=(748, 1912)`, `P37=(827, 738)`, `P38=(224, 524)`, `P39=(158, 644)`, `P40=(553, 1317)`, `P41=(616, 961)`, `P42=(766, 1876)`, `P43=(572, 1695)`, `P44=(222, 688)`, `P45=(545, 1681)`, `P46=(306, 376)`, `P47=(277, 247)`, `P48=(411, 1427)`
- **`/workspace/sheet_06.png`** (`2766 x 2206` px): `P1=(1234, 819)`, `P2=(2184, 606)`, `P3=(129, 815)`, `P4=(905, 567)`, `P5=(890, 970)`, `P6=(1099, 766)`, `P7=(204, 1147)`, `P8=(2327, 990)`, `P9=(230, 566)`, `P10=(1651, 574)`, `P11=(825, 1042)`, `P12=(277, 1147)`, `P13=(932, 1149)`, `P14=(1372, 1151)`, `P15=(1759, 1339)`, `P16=(1430, 1284)`, `P17=(1748, 1146)`, `P18=(2301, 526)`, `P19=(84, 546)`, `P20=(2063, 1078)`, `P21=(325, 1274)`, `P22=(696, 1278)`, `P23=(2020, 572)`, `P24=(2376, 901)`, `P25=(80, 1155)`, `P26=(2360, 976)`, `P27=(99, 1041)`, `P28=(485, 798)`, `P29=(597, 565)`, `P30=(567, 1148)`, `P31=(650, 451)`, `P32=(703, 535)`, `P33=(1433, 1203)`, `P34=(1137, 902)`, `P35=(1969, 719)`, `P36=(1611, 803)`, `P37=(2550, 884)`, `P38=(1320, 878)`, `P39=(1624, 1085)`, `P40=(639, 1150)`, `P41=(1343, 599)`, `P42=(1067, 1280)`, `P43=(518, 565)`, `P44=(1199, 922)`, `P45=(874, 833)`, `P46=(1296, 1150)`, `P47=(2164, 1153)`, `P48=(111, 517)`
- **`/workspace/sheet_07.png`** (`2760 x 2206` px): `P1=(2236, 675)`, `P2=(2250, 1190)`, `P3=(517, 240)`, `P4=(641, 1765)`, `P5=(296, 311)`, `P6=(367, 478)`, `P7=(1809, 1018)`, `P8=(1101, 545)`, `P9=(758, 524)`, `P10=(2140, 301)`, `P11=(2250, 623)`, `P12=(1902, 289)`, `P13=(516, 813)`, `P14=(310, 1687)`, `P15=(817, 727)`, `P16=(342, 1697)`, `P17=(1085, 392)`, `P18=(817, 1038)`, `P19=(343, 1027)`, `P20=(1841, 718)`, `P21=(311, 1063)`, `P22=(1715, 136)`, `P23=(2031, 598)`, `P24=(642, 984)`, `P25=(2536, 872)`, `P26=(684, 889)`, `P27=(1053, 793)`, `P28=(1857, 1104)`, `P29=(1998, 1052)`, `P30=(939, 1435)`, `P31=(2535, 600)`, `P32=(2269, 821)`, `P33=(2203, 910)`, `P34=(801, 1089)`, `P35=(279, 1473)`, `P36=(1794, 1053)`, `P37=(2265, 438)`, `P38=(1794, 847)`, `P39=(1628, 259)`, `P40=(1857, 816)`, `P41=(1841, 1030)`, `P42=(290, 430)`, `P43=(939, 1013)`, `P44=(280, 969)`, `P45=(1096, 310)`, `P46=(1809, 719)`, `P47=(2209, 644)`, `P48=(769, 377)`
- **`/workspace/sheet_08.png`** (`2760 x 2188` px): `P1=(422, 1167)`, `P2=(1486, 1425)`, `P3=(928, 1059)`, `P4=(1431, 1527)`, `P5=(193, 850)`, `P6=(2152, 1700)`, `P7=(1992, 1317)`, `P8=(2386, 1035)`, `P9=(381, 1639)`, `P10=(1507, 307)`, `P11=(407, 838)`, `P12=(1941, 1028)`, `P13=(2063, 662)`, `P14=(163, 1667)`, `P15=(417, 346)`, `P16=(226, 1139)`, `P17=(2298, 722)`, `P18=(2283, 902)`, `P19=(1452, 259)`, `P20=(1638, 713)`, `P21=(2199, 1633)`, `P22=(2348, 706)`, `P23=(1605, 679)`, `P24=(162, 1094)`, `P25=(160, 215)`, `P26=(2448, 811)`, `P27=(2001, 1075)`, `P28=(2292, 578)`, `P29=(192, 1348)`, `P30=(176, 1310)`, `P31=(228, 903)`, `P32=(1817, 1813)`, `P33=(1454, 1282)`, `P34=(1451, 130)`, `P35=(161, 335)`, `P36=(2445, 1244)`, `P37=(425, 1022)`, `P38=(1416, 1457)`, `P39=(1804, 1106)`, `P40=(343, 1962)`, `P41=(1744, 164)`, `P42=(240, 472)`, `P43=(1785, 1261)`, `P44=(2016, 1205)`, `P45=(366, 1570)`, `P46=(1990, 933)`, `P47=(2260, 1198)`, `P48=(2442, 935)`

---

## Output Format (`/workspace/answer.json`)

Write a single UTF-8 JSON object to `/workspace/answer.json` with **exact top-level key** `"sheets"` mapping exact keys `"sheet_01"` through `"sheet_08"` to per-sheet objects, where each per-sheet object has **exact key** `"net_clusters"` (no extra, missing, duplicate, or whitespace-padded keys):

- **`"net_clusters"`** *(array of arrays of strings)*: Exact partition of `["P1", "P2", ..., "P48"]` into drawn-wire equivalence classes for that sheet:
  - Every probe ID `"P1"` through `"P48"` must appear in **exactly one** cluster (no omissions and no duplicates).
  - Each inner cluster array must be sorted in strictly ascending **standard ASCII lexicographical string order** (i.e., Python `sorted(cluster)`: `"P1" < "P10" < "P11" < "P12" < "P13" < "P14" < "P15" < "P16" < "P17" < "P18" < "P19" < "P2" < "P20" < "P21" < "P22" < "P23" < "P24" < "P25" < "P26" < "P27" < "P28" < "P29" < "P3" < "P30" < "P31" < "P32" < "P33" < "P34" < "P35" < "P36" < "P37" < "P38" < "P39" < "P4" < "P40" < "P41" < "P42" < "P43" < "P44" < "P45" < "P46" < "P47" < "P48" < "P5" < "P6" < "P7" < "P8" < "P9"`).
  - The outer `"net_clusters"` array must be sorted in strictly ascending **standard ASCII lexicographical string order** of each cluster's first probe ID (`cluster[0]`).
  - Scoring is binary pass/fail (`1` iff `"net_clusters"` matches exact ground truth across all 8 sheets `"sheet_01"`..`"sheet_08"`, else `0`).

### Schema Illustration (Synthetic 1-Sheet Toy Partition — Placeholder Grouping Only; Actual Output Must Include All `"sheet_01"`..`"sheet_08"`)

```json
{
  "sheets": {
    "sheet_01": {
      "net_clusters": [
        [
          "P1",
          "P19",
          "P37"
        ],
        [
          "P10",
          "P28"
        ],
        [
          "P11",
          "P29"
        ],
        [
          "P12",
          "P30"
        ],
        [
          "P13",
          "P31"
        ],
        [
          "P14",
          "P32"
        ],
        [
          "P15",
          "P33"
        ],
        [
          "P16",
          "P34"
        ],
        [
          "P17",
          "P35"
        ],
        [
          "P18",
          "P36"
        ],
        [
          "P2",
          "P20",
          "P38"
        ],
        [
          "P21",
          "P3"
        ],
        [
          "P22",
          "P4"
        ],
        [
          "P23",
          "P5"
        ],
        [
          "P24",
          "P6"
        ],
        [
          "P25",
          "P7"
        ],
        [
          "P26",
          "P8"
        ],
        [
          "P27",
          "P9"
        ],
        [
          "P39",
          "P44"
        ],
        [
          "P40",
          "P45"
        ],
        [
          "P41",
          "P46"
        ],
        [
          "P42",
          "P47"
        ],
        [
          "P43"
        ],
        [
          "P48"
        ]
      ]
    }
  }
}
```
