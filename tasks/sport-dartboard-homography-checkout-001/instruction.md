# Uncalibrated Multi-Camera Steel-Tip Dartboard Homography, Sub-Centimeter 2D Tip Localization & Order-Independent 501 Double-Out Adjudication

## Objective

In `/workspace`, you are given synchronized, **uncalibrated** multi-camera oblique photographs of **8 three-dart visits** (`visit_01` through `visit_08`, totaling **24 embedded steel-tip darts**) on standard WDF bristle dartboards, together with physical board ring dimensions in millimeters and pre-visit **501** remaining scores in `/workspace/match_state.json`.

For each visit `visit_01` .. `visit_08`, you are provided **3 oblique camera views** (`cam0`, `cam1`, `cam2`), each containing:
- an empty-board reference photograph (`visits/<visit_id>/empty_cam{0,1,2}.jpg`, `1280x720`), and
- the corresponding post-visit photograph with **3 simultaneously embedded steel-tip darts** (`visits/<visit_id>/visit_cam{0,1,2}.jpg`, `1280x720`).

**No pre-labeled pixel keypoints, camera intrinsics, or camera extrinsics are provided.** Across different physical sessions, players periodically rotate the black sisal board inside the outer metal number ring (`20, 1, 18, ...`) to distribute wear, so printed brand logos on the black surround do **not** sit at a fixed sector—sector identities and canonical board axes are defined strictly by the physical **outer metal wire numbers (`1`..`20`)** clipped to the board rim. Moreover, because the cameras view the board from steep oblique angles (~55°–60° tilt) and steel-tip dart shafts protrude 120–160 mm out of the `z = 0` scoring plane, a dart's flight and barrel project far away from its actual steel-needle entry point in any single view.

You must self-calibrate each camera's projective homography onto the `z = 0` dartboard surface directly from the raw imagery, recover the **metric 2D board-plane entry coordinates `[x_mm, y_mm]` (in millimeters)** of all **3 steel-needle entry points** per visit (`<= 4.2 mm` Euclidean error per dart), decode each dart's scoring bed, and adjudicate each visit's outcome under the **simplified, order-independent 501 Double-Out variant** defined below.

## Workspace Layout

- `/workspace/match_state.json` — Contains:
  - `board_geometry_mm`: exact WDF standard bristle board diameters and bed widths in millimeters (`board_diameter = 450.0`, `double_outer_diameter = 340.0`, `double_bed_size = 10.0`, `treble_outer_diameter = 214.0`, `treble_bed_size = 10.0`, `bull_outer_diameter = 34.0`, `bull_inner_diameter = 14.0`).
  - `visits`: ordered list of 8 visit entries (`visit_01` .. `visit_08`), each with `starting_remaining` and 3 camera objects (`camera_id`, `resolution`, `empty_image`, `visit_image`).
- `/workspace/visits/visit_01/` .. `/workspace/visits/visit_08/` — Empty and 3-dart RGB photographs (`empty_cam{0,1,2}.jpg`, `visit_cam{0,1,2}.jpg`).

## Dartboard Coordinate System, Geometry & Order-Independent 501 Double-Out Rules

### 1. Canonical 2D Board-Plane Metric Coordinates (`tip_positions_mm`)

Define the canonical right-handed 2D Cartesian coordinate frame `(x_mm, y_mm)` in millimeters on the `z = 0` bristle scoring plane:
- **Origin `(0.0, 0.0)`**: exact center of the inner bullseye (`DB`).
- **`+y_mm` axis (`0°`, 12 o'clock)**: points radially outward from the bullseye center through the **centerline of sector `20`** (as marked by the outer metal wire number `20`).
- **`+x_mm` axis (`90°` clockwise, 3 o'clock)**: points radially outward from the bullseye center through the **centerline of sector `6`** (`90°` clockwise from `20`; conversely `-x_mm` points toward sector `11` at 9 o'clock, and `-y_mm` points toward sector `3` at 6 o'clock).
- **Scale**: physical millimeters on `z = 0`, so the outer edge of the double ring (`DoubleOuter`) lies on the circle $\sqrt{x_{\text{mm}}^2 + y_{\text{mm}}^2} = R_{\text{do}} = 170.0\text{ mm}$, and a point at radial distance $r\text{ mm}$ and clockwise angle $\theta$ from `+y_mm` (`20` centerline) has coordinates:
  $$x_{\text{mm}} = r \sin\theta, \qquad y_{\text{mm}} = r \cos\theta.$$

For each visit, report `tip_positions_mm` as a 3-element list of `[x_mm, y_mm]` finite numeric pairs sorted in **non-decreasing lexicographical order of `(x_mm, y_mm)`** (i.e., ascending `x_mm`, ties broken by ascending `y_mm`). Under optimal 1-to-1 (`3!`) bipartite matching against the 3 ground-truth tip entry points of that visit, **every matched dart must have Euclidean error $\sqrt{(\hat{x} - x_{\text{gt}})^2 + (\hat{y} - y_{\text{gt}})^2} \le 4.2\text{ mm}$ (inclusive)**.

### 2. Canonical Clockwise Sector Order & Bed Labels

Measured clockwise from `+y_mm` (`0°` centered on sector `20`, each radial sector spanning `18.0°`, so `20` spans `[-9°, +9°)`), the 20 standard sectors are:

`[20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]`

Let $r = \sqrt{x_{\text{mm}}^2 + y_{\text{mm}}^2}$, with $R_{\text{do}} = 170.0\text{ mm}$, $R_{\text{to}} = 107.0\text{ mm}$, $R_{\text{bo}} = 17.0\text{ mm}$, and $R_{\text{bi}} = 7.0\text{ mm}$:
- `"DB"` (Double Bull, **50 pts**, counts as a **double**): $r \le R_{\text{bi}}$
- `"SB"` (Single Bull, **25 pts**, **not** a double): $R_{\text{bi}} < r \le R_{\text{bo}}$
- `"M"` (Miss outside scoring area, **0 pts**): $r > R_{\text{do}}$
- `"D<sec>"` (Double ring, **$2 \times \text{sec}$ pts**, counts as a **double**): $R_{\text{do}} - \text{double\_bed\_size} \le r \le R_{\text{do}}$
- `"T<sec>"` (Treble ring, **$3 \times \text{sec}$ pts**): $R_{\text{to}} - \text{treble\_bed\_size} \le r \le R_{\text{to}}$
- `"S<sec>"` (Single inner or outer bed, **$\text{sec}$ pts**): all other points with $R_{\text{bo}} < r < R_{\text{do}}$.

Report `dart_beds` for each visit as a 3-element list of bed label strings sorted in **standard ASCII lexicographical order** (i.e., Python `sorted(...)`, where `'1'` precedes `'2'`; synthetic examples: `["D10", "S1", "T18"]` or `["S11", "S2", "T15"]`).

### 3. Simplified Order-Independent 501 Double-Out Adjudication

Because only the pre-visit empty board and the post-visit 3-dart board are observed, the sequential throwing order of the 3 darts cannot be observed. Accordingly, instead of sequential WDF Rules §§2.02 and 2.05 (which require the specific dart reducing the remaining score to zero to be a double), this task evaluates a **simplified, order-independent 3-dart Double-Out variant** determined uniquely by `starting_remaining` and the unordered multiset of 3 embedded darts:

Let `visit_total` be the sum of the 3 dart point values, `rem = starting_remaining - visit_total`, and `has_double` be `true` if and only if **at least one** of the 3 darts in `dart_beds` is a double (`"D1"`..`"D20"` or `"DB"` — note `"SB"` is **not** a double):
- `"valid_checkout"`: `rem == 0` **and** `has_double` is `true` -> `ending_remaining = 0`.
- `"bust"`: `rem < 0`, **or** `rem == 1`, **or** (`rem == 0` **and** `has_double` is `false`) -> visit is voided, so `ending_remaining = starting_remaining`.
- `"in_play"`: `rem >= 2` -> `ending_remaining = rem`.

## Output Format

Write your final result to `/workspace/answer.json` as a single JSON object containing only the top-level key `"visits"` mapping the exact 8 visit IDs `"visit_01"` through `"visit_08"`. Each visit object must contain exact keys `"tip_positions_mm"` (3-element list of `[x_mm, y_mm]` pairs sorted by `(x_mm, y_mm)`), `"dart_beds"` (ASCII-sorted 3-string list), `"visit_total"` (JSON integer), `"checkout_outcome"` (`"valid_checkout"`, `"bust"`, or `"in_play"`), and `"ending_remaining"` (JSON integer).

The values shown below are **synthetic placeholders** (illustrating a hypothetical `starting_remaining = 152` visit) and do not correspond to any ground-truth answer:

```json
{
  "visits": {
    "visit_01": {
      "tip_positions_mm": [
        [18.45, 56.80],
        [59.95, 81.90],
        [156.90, -52.10]
      ],
      "dart_beds": ["D10", "S1", "T18"],
      "visit_total": 75,
      "checkout_outcome": "in_play",
      "ending_remaining": 77
    },
    "visit_02": { "...": "..." },
    "visit_03": { "...": "..." },
    "visit_04": { "...": "..." },
    "visit_05": { "...": "..." },
    "visit_06": { "...": "..." },
    "visit_07": { "...": "..." },
    "visit_08": { "...": "..." }
  }
}
```

## Evaluation

Binary pass/fail (`1` or `0`): you pass (`reward = 1`) if and only if `/workspace/answer.json` is valid JSON with no duplicate or whitespace-colliding keys and **all 8/8 visits** satisfy:
1. `tip_positions_mm` is sorted in non-decreasing `(x_mm, y_mm)` order and matches all 3 ground-truth steel-tip board-entry positions within **$\le 4.2\text{ mm}$ inclusive Euclidean error per dart** (`24/24` tips within `<= 4.2 mm`); and
2. `dart_beds` (ASCII-sorted 3-element list, `24/24` beds exact), `visit_total`, `checkout_outcome`, and `ending_remaining` match ground truth exactly.
