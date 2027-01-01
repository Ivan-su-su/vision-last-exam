# Hand-Drawn Industrial Electrical Schematic Wire-Net & Crossover Topology Audit

## Problem Overview

The directory `/workspace/` contains **8 photographs of freehand electrical engineering circuit schematics** drawn across different symbol standards (European and American), paper types (ruled, squared-grid, and plain sheets), lighting shadows, and camera orientations:

- `/workspace/sheet_01.png` through `/workspace/sheet_08.png` (24-bit RGB lossless PNGs).

On each sheet, **14 terminal probe locations** (`P1` through `P14`, `112` probes total across the 8 sheets) are anchored at exact pixel coordinates `(x, y)` on visible conducting wire leads near component pins (where `(0, 0)` is the top-left corner of the image, `x` increases rightward, and `y` increases downward).

Your task is to trace the physical **drawn conducting wire nets** on every sheet to:
1. Partition `P1`..`P14` into their **electrical wire-net equivalence classes** (`net_clusters`), and
2. For every pair of probes `(Pi, Pj)` (`Pi < Pj` in standard ASCII string order) belonging to the same wire net, report the number of **non-connecting wire crossovers** traversed (`crossover_count`) and the **Euclidean centerline wire path length in pixels** (`path_length_px`) along the shortest conducting drawn-wire path between `Pi` and `Pj`.

---

## Electrical Schematic Wire-Tracing Rules

1. **Direct drawn-wire net continuity (stop at component bodies):**
   - Trace strictly along **continuous drawn conducting wire strokes** connecting probe leads.
   - **Stop at all electrical component and symbol bodies**—do **not** traverse through or across integrated circuits (IC packages, resistor networks), discrete passives (resistors, capacitors, inductors, crystals), semiconductors (diodes, LEDs, transistors, optocouplers, thyristors/triacs), switches/pushbuttons/relays, logic-gate bodies, voltage/current sources, motors/speakers/buzzers, or power/ground/terminal flag symbols (`VCC`, `+5V`, `GND`, header pins). Even if two separate drawn wires both carry a `+5V` or `GND` rail symbol in separate places without a continuous drawn ink line joining them, they belong to **separate drawn-wire nets**.
   - Printed background notebook rules, squared graph-paper grids, paper fold creases, binder holes, and cast lighting shadows are **not** conducting wires.

2. **Electrical junctions vs. non-connecting crossovers:**
   - **Connecting junctions:** A 3-way `T`-intersection of wire strokes, a 2-way wire corner/bend, or a 4-way wire intersection marked with an explicit **filled junction dot (solder dot)** electrically **connects** all meeting wire branches into the same wire net (and counts as `0` crossovers).
   - **Non-connecting crossovers:** An **un-dotted 4-way `+` wire crossing** (two straight perpendicular wires crossing without a filled solder dot) or a **semicircular bridge hop** is a **non-connecting crossover**: the two wires pass over/under each other independently **without** electrical contact (you must continue straight across the crossing and never turn `90°` onto the perpendicular crossing wire). Every time the shortest conducting wire path between `Pi` and `Pj` passes straight across such a non-connecting wire crossover, increment `crossover_count` by `1`.

3. **Shortest conducting centerline path (`crossover_count` and `path_length_px`):**
   - For each unordered probe pair `(Pi, Pj)` (`Pi < Pj`) that lies on the same continuous drawn-wire net, follow the shortest conducting wire centerline between `(x_i, y_i)` and `(x_j, y_j)`.
   - `crossover_count`: non-negative integer count of non-connecting wire crossovers traversed along that path (graded within **`±1` crossover inclusive**).
   - `path_length_px`: positive finite Euclidean arc length in pixels measured along the smooth centerline of that drawn-wire path from `(x_i, y_i)` to `(x_j, y_j)` (graded within **`±38.0` pixels inclusive**).

---

## Coordinate-Anchored Terminal Probes (`P1` .. `P14` per Sheet)

- **`/workspace/sheet_01.png`** (`1600 x 1200` px): `P1=(257, 527)`, `P2=(555, 641)`, `P3=(1074, 342)`, `P4=(574, 369)`, `P5=(559, 599)`, `P6=(557, 620)`, `P7=(578, 209)`, `P8=(311, 188)`, `P9=(1181, 345)`, `P10=(252, 606)`, `P11=(1157, 344)`, `P12=(1133, 344)`, `P13=(1050, 341)`, `P14=(1164, 448)`
- **`/workspace/sheet_02.png`** (`1600 x 1200` px): `P1=(710, 689)`, `P2=(1200, 559)`, `P3=(378, 910)`, `P4=(1224, 700)`, `P5=(924, 465)`, `P6=(1222, 554)`, `P7=(924, 498)`, `P8=(1199, 706)`, `P9=(924, 364)`, `P10=(858, 191)`, `P11=(421, 910)`, `P12=(219, 906)`, `P13=(1364, 541)`, `P14=(711, 716)`
- **`/workspace/sheet_03.png`** (`1600 x 1200` px): `P1=(1423, 206)`, `P2=(468, 512)`, `P3=(786, 775)`, `P4=(1393, 139)`, `P5=(1170, 320)`, `P6=(313, 400)`, `P7=(788, 924)`, `P8=(374, 656)`, `P9=(1002, 312)`, `P10=(247, 524)`, `P11=(786, 831)`, `P12=(786, 802)`, `P13=(1094, 466)`, `P14=(382, 543)`
- **`/workspace/sheet_04.png`** (`1600 x 1200` px): `P1=(1334, 192)`, `P2=(753, 779)`, `P3=(1124, 710)`, `P4=(523, 497)`, `P5=(661, 783)`, `P6=(894, 556)`, `P7=(570, 780)`, `P8=(523, 544)`, `P9=(523, 376)`, `P10=(710, 780)`, `P11=(894, 528)`, `P12=(614, 783)`, `P13=(1049, 712)`, `P14=(895, 583)`
- **`/workspace/sheet_05.png`** (`1280 x 871` px): `P1=(434, 768)`, `P2=(951, 399)`, `P3=(1211, 135)`, `P4=(1088, 382)`, `P5=(456, 161)`, `P6=(1118, 125)`, `P7=(475, 216)`, `P8=(1004, 298)`, `P9=(396, 587)`, `P10=(569, 706)`, `P11=(607, 209)`, `P12=(945, 205)`, `P13=(1084, 335)`, `P14=(1030, 340)`
- **`/workspace/sheet_06.png`** (`1280 x 862` px): `P1=(752, 280)`, `P2=(360, 292)`, `P3=(1223, 743)`, `P4=(888, 592)`, `P5=(666, 525)`, `P6=(978, 498)`, `P7=(1215, 186)`, `P8=(269, 114)`, `P9=(974, 426)`, `P10=(1217, 687)`, `P11=(777, 502)`, `P12=(547, 576)`, `P13=(353, 625)`, `P14=(974, 450)`
- **`/workspace/sheet_07.png`** (`1600 x 1600` px): `P1=(550, 1152)`, `P2=(1366, 1505)`, `P3=(545, 829)`, `P4=(1218, 915)`, `P5=(325, 919)`, `P6=(1364, 1457)`, `P7=(318, 1245)`, `P8=(1196, 923)`, `P9=(1270, 1213)`, `P10=(1126, 1118)`, `P11=(692, 1248)`, `P12=(738, 784)`, `P13=(676, 929)`, `P14=(548, 789)`
- **`/workspace/sheet_08.png`** (`1600 x 1200` px): `P1=(1017, 737)`, `P2=(899, 582)`, `P3=(330, 791)`, `P4=(761, 938)`, `P5=(899, 606)`, `P6=(1327, 292)`, `P7=(1324, 208)`, `P8=(819, 885)`, `P9=(1324, 186)`, `P10=(823, 1019)`, `P11=(1326, 241)`, `P12=(1327, 267)`, `P13=(176, 795)`, `P14=(1323, 159)`

---

## Output Format (`/workspace/answer.json`)

Write a single JSON object to `/workspace/answer.json` with **exact top-level key** `"sheets"` mapping exact keys `"sheet_01"` through `"sheet_08"` to per-sheet objects (no extra, missing, duplicate, or whitespace-padded keys):

- **`"net_clusters"`** *(array of arrays of strings)*: Exact partition of `["P1", "P2", ..., "P14"]` into drawn-wire equivalence classes:
  - Every probe ID `"P1"`..`"P14"` must appear in **exactly one** cluster.
  - Each cluster array must be sorted in strictly ascending **standard ASCII lexicographical string order** (i.e., Python `sorted(...)`: `"P1" < "P10" < "P11" < "P12" < "P13" < "P14" < "P2" < "P3" < ... < "P9"`).
  - The outer `"net_clusters"` array must be sorted in ascending standard ASCII lexicographical string order of each cluster's first probe ID (`cluster[0]`).
  - Must match exact ground truth for all 8 sheets.
- **`"connected_pair_paths"`** *(array of objects)*: One object for **every** unordered intra-cluster pair `(Pi, Pj)` with `Pi < Pj` (in standard ASCII string order) implied by `"net_clusters"` (for example, a 2-probe cluster `["P12", "P6"]` contributes pair `("P12", "P6")`; a 3-probe cluster `["P1", "P11", "P4"]` contributes all 3 pairs `("P1", "P11")`, `("P1", "P4")`, and `("P11", "P4")`; a 1-probe singleton cluster contributes `0` pairs), sorted in ascending standard ASCII lexicographical order of `(source, target)`. Each object must contain exact keys:
  - `"source"` *(string)*: `Pi` (`Pi < Pj` in ASCII string order),
  - `"target"` *(string)*: `Pj`,
  - `"crossover_count"` *(integer `>= 0`)*: number of non-connecting wire crossovers along the shortest conducting wire path from `source` to `target` (tolerance **`±1` inclusive**),
  - `"path_length_px"` *(positive number)*: Euclidean centerline wire arc length in pixels from `source` to `target` (tolerance **`±38.0` px inclusive**).

### Schema Illustration (Synthetic 1-Sheet Toy Structure — Placeholder Numbers Only, Must Include All `"sheet_01"`..`"sheet_08"` in Actual Output)

```json
{
  "sheets": {
    "sheet_01": {
      "net_clusters": [
        ["P1", "P11", "P4"],
        ["P10"],
        ["P12", "P6"],
        ["P13"],
        ["P14"],
        ["P2"],
        ["P3"],
        ["P5"],
        ["P7"],
        ["P8"],
        ["P9"]
      ],
      "connected_pair_paths": [
        {
          "source": "P1",
          "target": "P11",
          "crossover_count": 2,
          "path_length_px": 312.5
        },
        {
          "source": "P1",
          "target": "P4",
          "crossover_count": 5,
          "path_length_px": 485.0
        },
        {
          "source": "P11",
          "target": "P4",
          "crossover_count": 4,
          "path_length_px": 274.5
        },
        {
          "source": "P12",
          "target": "P6",
          "crossover_count": 1,
          "path_length_px": 192.0
        }
      ]
    }
  }
}
```
