# Multi-Plate Root Crossing Topology & Geodesic Lineage Reconstruction

You are given 8 real grayscale agar Petri dish photographs of entangled *Arabidopsis thaliana* seedling root systems in `/workspace/assets/plate_01.png` through `/workspace/assets/plate_08.png`, together with coordinate anchors in `/workspace/assets/queries.json`.

Across the 8 plates (37 seedlings and 209 root branches total), growing primary taproots and first-order lateral roots frequently cross over neighboring seedlings' roots, loop across sibling/parent branches, or traverse bright plastic Petri-dish grid lines on the 2D agar surface. Naive 2D binary skeletonization merges every physical root-over-root X-crossing into a false 4-way graph junction, causing shortest-path routing to jump onto neighboring seedlings' primary trunks, dock prematurely at lateral-over-primary X-crossings, or shortcut closed 2D loops.

Your task is to disambiguate 2D root-over-root X-crossings from genuine biological lateral T/Y-branching junctions and reconstruct the topological lineage and continuous geodesic centerline geometry for all **34 coordinate-anchored query root tips** (`136` coupled values total).

---

## Input Specification (`/workspace/assets/queries.json`)

- **Coordinate convention:** 0-indexed image pixel coordinates `[x, y]`, where `x` increases rightward in `[0, width - 1]` and `y` increases downward in `[0, height - 1]`.
- For each plate key `"plate_01"` through `"plate_08"`, `/workspace/assets/queries.json` provides:
  - `"image_file"`: absolute path `"/workspace/assets/plate_XX.png"`.
  - `"image_size"`: `[width, height]` in pixels.
  - `"collars"`: dictionary mapping left-to-right seedling collar IDs (`"C1"`, `"C2"`, ..., `"CK"`, where `K` is between `2` and `6`) to `[x_c, y_c]` pixel coordinates at the hypocotyl-root base of each seedling.
  - `"query_tips"`: dictionary mapping shuffled query IDs (`"Q1"`, `"Q2"`, ..., `"QM"`) to `[x_q, y_q]` pixel coordinates at distinct distal root apices (note that many primary taproot apices are unqueried and not listed in `"query_tips"`).

---

## Biological & Mathematical Definitions

1. **Primary Taproots (`branching_order = 0`) vs. First-Order Lateral Roots (`branching_order = 1`):**
   - Each seedling collar `C_k` originates **exactly one** primary taproot (`branching_order = 0`), defined as the continuous dominant main axis descending from `C_k` to a deep distal apical meristem tip (`y_tip - y_collar >= 220` px) while maintaining smooth local directional tangent continuity through any 2D root-over-root X-crossings or bright plastic Petri-dish grid lines.
   - A first-order lateral root (`branching_order = 1`) initiates laterally from the side wall of a parent primary taproot at a **3-way T/Y biological branching junction**: the parent primary taproot continues smoothly both upstream and downstream across the junction, whereas the lateral root merges into and terminates at the parent primary centerline rather than continuing straight through out the opposite side. By apical dominance, lateral roots do not initiate from the distal 18 px apical meristem tip of a primary taproot (all *Arabidopsis* roots in these plates have topological branching order `0` or `1`).
   - At a **4-way root-over-root X-crossing** (inter-seedling or intra-seedling, including a lateral root crossing over a primary taproot), two distinct root filaments pass over each other on the agar plane; each filament preserves local tangent continuity across the intersection without changing parent `collar_id` or `branching_order`.

2. **Continuous Euclidean Centerline Arc Lengths (`insertion_depth_px` and `collar_to_tip_px`):**
   - All lengths are defined as continuous 2D Euclidean curve integrals $\int \sqrt{x'(s)^2 + y'(s)^2}\,ds$ (in pixels) evaluated along the smooth biological root centerline (smoothing pixel-grid digitization noise at the root-radius scale $\sigma \approx 1.5\text{--}2.0$ px, equivalent to $\sim 8\text{--}12$ px spline chords). Do **not** report raw unsmoothed 8-connected integer-pixel chain-code sums (`1` and $\sqrt{2}$ steps), which systematically overestimate smooth diagonal curves by $\sim 6\text{--}8\%$ (`+30` to `+50` px).
   - **`insertion_depth_px`**:
     - If `branching_order == 0`: strictly `0.0`.
     - If `branching_order == 1`: the continuous Euclidean arc length (in pixels) along the parent primary taproot centerline from its collar anchor `[x_c, y_c]` down to the orthogonal projection of the lateral root's true 3-way T/Y branching junction onto that parent primary taproot centerline.
   - **`collar_to_tip_px`**:
     - If `branching_order == 0`: the continuous Euclidean arc length (in pixels) along the primary taproot centerline from collar anchor `[x_c, y_c]` to query tip `[x_q, y_q]`.
     - If `branching_order == 1`: `insertion_depth_px` plus the orthogonal junction-to-centerline bridge distance plus the continuous Euclidean arc length (in pixels) along the lateral root centerline from its T/Y branching junction to query tip `[x_q, y_q]`.

---

## Output Format (`/workspace/answer.json`)

Write a single UTF-8 JSON object to `/workspace/answer.json` matching this exact schema (all values below are placeholders; do not include comments or extra keys):

```json
{
  "plates": {
    "plate_01": {
      "Q1": {
        "collar_id": "<collar_id_string_e.g._CX>",
        "branching_order": "<integer_0_or_1>",
        "insertion_depth_px": "<non_negative_float_px>",
        "collar_to_tip_px": "<non_negative_float_px>"
      }
    }
  }
}
```

### Verification & Pass Criteria

- Top-level JSON must be an object containing the single key `"plates"`, mapping the exact 8 plate keys (`"plate_01"` .. `"plate_08"`) to their exact query IDs (`"Q1"` .. `"QM"`) from `/workspace/assets/queries.json`.
- Each query object must contain the exact 4 keys `"collar_id"`, `"branching_order"`, `"insertion_depth_px"`, and `"collar_to_tip_px"` (duplicate, whitespace-padded, missing, or extra keys are rejected).
- `"collar_id"` must be a string matching one of that plate's valid collar keys (`"C1"` .. `"CK"`).
- `"branching_order"` must be a JSON integer `0` or `1` (booleans and strings are rejected).
- `"insertion_depth_px"` and `"collar_to_tip_px"` must be finite non-negative JSON numbers (booleans, strings, `NaN`, and `Infinity` are rejected).
- **Binary pass rule (`reward = 1`, else `0`):** Every one of the 34 query root tips across all 8 plates must simultaneously match `"collar_id"` exactly, match `"branching_order"` exactly, and satisfy both `|pred_insertion_depth_px - gt_insertion_depth_px| <= 14.5` and `|pred_collar_to_tip_px - gt_collar_to_tip_px| <= 14.5` under exact base-10 `Decimal` inclusive comparison.
