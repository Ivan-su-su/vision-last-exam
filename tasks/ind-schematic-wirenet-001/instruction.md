# Hand-Drawn Industrial Electrical Schematic Wire-Net & Crossover Topology Audit

## Problem Overview

The directory `/workspace/` contains **8 photographs of freehand electrical engineering circuit schematics** drawn across different symbol standards (European and American), paper types (ruled, squared-grid, and plain sheets), lighting shadows, and camera orientations:

- `/workspace/sheet_01.png` through `/workspace/sheet_08.png` (24-bit RGB lossless PNGs).

On each sheet, **8 terminal probe locations** (`P1` through `P8`) are anchored at exact pixel coordinates `(x, y)` on visible conducting wire leads near component pins (where `(0, 0)` is the top-left corner of the image, `x` increases rightward, and `y` increases downward).

Your task is to trace the physical **drawn conducting wire nets** on every sheet to:
1. Partition `P1`..`P8` into their **electrical wire-net equivalence classes** (`net_clusters`), and
2. For every pair of probes `(Pi, Pj)` (`Pi < Pj`) belonging to the same wire net, report the number of **non-connecting wire crossovers** traversed (`crossover_count`) and the **Euclidean centerline wire path length in pixels** (`path_length_px`) along the shortest conducting drawn-wire path between `Pi` and `Pj`.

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
   - `path_length_px`: positive finite Euclidean arc length in pixels measured along the smooth centerline of that drawn-wire path from `(x_i, y_i)` to `(x_j, y_j)` (graded within **`±55.0` pixels inclusive**).

---

## Coordinate-Anchored Terminal Probes (`P1` .. `P8` per Sheet)

- **`/workspace/sheet_01.png`** (`1600 x 1200` px): `P1=(575, 209)`, `P2=(301, 286)`, `P3=(572, 369)`, `P4=(553, 641)`, `P5=(557, 599)`, `P6=(257, 527)`, `P7=(574, 250)`, `P8=(1157, 344)`
- **`/workspace/sheet_02.png`** (`1600 x 1200` px): `P1=(1393, 686)`, `P2=(281, 911)`, `P3=(1146, 706)`, `P4=(1317, 694)`, `P5=(709, 598)`, `P6=(709, 673)`, `P7=(318, 906)`, `P8=(708, 636)`
- **`/workspace/sheet_03.png`** (`1600 x 1200` px): `P1=(788, 923)`, `P2=(788, 802)`, `P3=(373, 656)`, `P4=(1421, 206)`, `P5=(1094, 463)`, `P6=(1392, 140)`, `P7=(1169, 319)`, `P8=(248, 523)`
- **`/workspace/sheet_04.png`** (`1600 x 1200` px): `P1=(1124, 714)`, `P2=(570, 779)`, `P3=(520, 376)`, `P4=(520, 544)`, `P5=(521, 596)`, `P6=(615, 779)`, `P7=(520, 436)`, `P8=(520, 497)`
- **`/workspace/sheet_05.png`** (`1280 x 871` px): `P1=(365, 733)`, `P2=(329, 731)`, `P3=(569, 706)`, `P4=(1211, 135)`, `P5=(475, 216)`, `P6=(607, 209)`, `P7=(549, 756)`, `P8=(456, 161)`
- **`/workspace/sheet_06.png`** (`1280 x 862` px): `P1=(355, 394)`, `P2=(358, 306)`, `P3=(236, 286)`, `P4=(888, 645)`, `P5=(356, 356)`, `P6=(271, 114)`, `P7=(974, 426)`, `P8=(975, 468)`
- **`/workspace/sheet_07.png`** (`1600 x 1600` px): `P1=(1068, 782)`, `P2=(549, 1152)`, `P3=(1285, 1203)`, `P4=(1068, 820)`, `P5=(328, 918)`, `P6=(675, 928)`, `P7=(1196, 924)`, `P8=(543, 828)`
- **`/workspace/sheet_08.png`** (`1600 x 1200` px): `P1=(824, 1019)`, `P2=(647, 500)`, `P3=(1322, 186)`, `P4=(820, 884)`, `P5=(329, 792)`, `P6=(176, 775)`, `P7=(1324, 240)`, `P8=(899, 605)`

---

## Output Format (`/workspace/answer.json`)

Write a single JSON object to `/workspace/answer.json` with **exact top-level key** `"sheets"` mapping exact keys `"sheet_01"` through `"sheet_08"` to per-sheet objects (no extra, missing, duplicate, or whitespace-padded keys):

- **`"net_clusters"`** *(array of arrays of strings)*: Exact partition of `["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8"]` into drawn-wire equivalence classes:
  - Every probe ID `"P1"`..`"P8"` must appear in **exactly one** cluster.
  - Each cluster array must be sorted in strictly ascending lexicographical order (`"P1" < "P2" < ... < "P8"`).
  - The outer `"net_clusters"` array must be sorted in ascending lexicographical order of each cluster's first probe ID (`cluster[0]`).
  - Must match exact ground truth for all 8 sheets.
- **`"connected_pair_paths"`** *(array of objects)*: One object for **every** unordered intra-cluster pair `(Pi, Pj)` with `Pi < Pj` implied by `"net_clusters"` (for example, a 2-probe cluster `["P2", "P7"]` contributes pair `("P2", "P7")`; a 3-probe cluster `["P1", "P3", "P4"]` contributes all 3 pairs `("P1", "P3")`, `("P1", "P4")`, and `("P3", "P4")`; a 1-probe singleton cluster contributes `0` pairs), sorted in ascending lexicographical order of `(source, target)`. Each object must contain exact keys:
  - `"source"` *(string)*: `Pi` (`Pi < Pj`),
  - `"target"` *(string)*: `Pj`,
  - `"crossover_count"` *(integer `>= 0`)*: number of non-connecting wire crossovers along the shortest conducting wire path from `source` to `target` (tolerance **`±1` inclusive**),
  - `"path_length_px"` *(positive number)*: Euclidean centerline wire arc length in pixels from `source` to `target` (tolerance **`±55.0` px inclusive**).

### Schema Illustration (Synthetic 1-Sheet Toy Structure — Placeholder Numbers Only, Must Include All `"sheet_01"`..`"sheet_08"` in Actual Output)

```json
{
  "sheets": {
    "sheet_01": {
      "net_clusters": [
        ["P1", "P4", "P7"],
        ["P2", "P6"],
        ["P3"],
        ["P5"],
        ["P8"]
      ],
      "connected_pair_paths": [
        {
          "source": "P1",
          "target": "P4",
          "crossover_count": 2,
          "path_length_px": 310.5
        },
        {
          "source": "P1",
          "target": "P7",
          "crossover_count": 5,
          "path_length_px": 495.0
        },
        {
          "source": "P2",
          "target": "P6",
          "crossover_count": 0,
          "path_length_px": 205.0
        },
        {
          "source": "P4",
          "target": "P7",
          "crossover_count": 3,
          "path_length_px": 280.5
        }
      ]
    }
  }
}
```
