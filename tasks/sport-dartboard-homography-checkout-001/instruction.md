# Multi-Camera Steel-Tip Dartboard Homography & Order-Independent 501 Double-Out Adjudication

## Objective

In `/workspace`, you are given synchronized multi-camera oblique photographs of **8 three-dart visits** (`visit_01` through `visit_08`, totaling **24 embedded steel-tip darts**) on standard bristle dartboards, together with board geometry, camera calibration keypoints, and pre-visit **501** remaining scores in `/workspace/match_state.json`.

For each visit `visit_01` .. `visit_08`, you are provided **3 oblique camera views** (`cam0`, `cam1`, `cam2`), each containing:
- an empty-board reference photograph (`visits/<visit_id>/empty_cam{0,1,2}.jpg`, `1280x720`), and
- the corresponding post-visit photograph with **3 simultaneously embedded steel-tip darts** (`visits/<visit_id>/visit_cam{0,1,2}.jpg`, `1280x720`).

Because the cameras view the bristle board from steep oblique angles and steel-tip dart shafts protrude 120–160 mm out of the `z = 0` scoring plane, a dart's flight and barrel project far away from its actual steel needle entry point in any single view. You must projectively rectify the views onto the `z = 0` dartboard surface, localize all **3 steel-needle entry points** per visit, decode each dart's scoring bed, and adjudicate each visit's outcome under the **simplified, order-independent 501 Double-Out variant** defined below.

## Workspace Layout

- `/workspace/match_state.json` — Contains:
  - `board_geometry_mm`: exact WDF standard bristle board diameters and bed widths in millimeters (`board_diameter`, `double_outer_diameter`, `double_bed_size`, `treble_outer_diameter`, `treble_bed_size`, `bull_outer_diameter`, `bull_inner_diameter`).
  - `cardinal_wire_angles_deg_cw_from_12oclock`: exact clockwise azimuth angles $\theta$ (measured from 12 o'clock / $+y$ upward on the canonical dartboard, so $(x_{\text{board}}, y_{\text{board}}) = (r \sin\theta, r \cos\theta)$ with $+x$ toward 3 o'clock) of the 4 radial wire crossings on the `DoubleOuter` ring (`Between5And20` = `-9.0°`, `Between6And10` = `99.0°`, `Between3And19` = `189.0°`, `Between11And14` = `279.0°`).
  - `visits`: ordered list of 8 visit entries (`visit_01` .. `visit_08`), each with `starting_remaining` and 3 camera objects (`empty_image`, `visit_image`, and `calibration_pixels` containing the image `(x, y)` pixel coordinates of the `bull` center and the 4 cardinal `DoubleOuter` wire crossings, with image `x` rightward and `y` downward from top-left).
- `/workspace/visits/visit_01/` .. `/workspace/visits/visit_08/` — Empty and 3-dart RGB photographs (`empty_cam{0,1,2}.jpg`, `visit_cam{0,1,2}.jpg`).

## Dartboard Geometry & Order-Independent 501 Double-Out Rules

### 1. Canonical Clockwise Sector Order & Bed Labels

The 20 radial sectors, each spanning `18.0°` and centered at `0°, 18°, 36°, ..., 342°` clockwise from 12 o'clock (`20` centered at `0°`, bounded by `[-9°, +9°)`), are:

`[20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]`

Let $r$ be a dart needle's radial distance in millimeters from the bull center on the `z = 0` board plane, with $R_{\text{do}} = \text{double\_outer\_diameter} / 2$, $R_{\text{to}} = \text{treble\_outer\_diameter} / 2$, $R_{\text{bo}} = \text{bull\_outer\_diameter} / 2$, and $R_{\text{bi}} = \text{bull\_inner\_diameter} / 2$:
- `"DB"` (Double Bull, **50 pts**, counts as a **double**): $r \le R_{\text{bi}}$
- `"SB"` (Single Bull, **25 pts**, **not** a double): $R_{\text{bi}} < r \le R_{\text{bo}}$
- `"M"` (Miss outside scoring area, **0 pts**): $r > R_{\text{do}}$
- `"D<sec>"` (Double ring, **$2 \times \text{sec}$ pts**, counts as a **double**): $R_{\text{do}} - \text{double\_bed\_size} \le r \le R_{\text{do}}$
- `"T<sec>"` (Treble ring, **$3 \times \text{sec}$ pts**): $R_{\text{to}} - \text{treble\_bed\_size} \le r \le R_{\text{to}}$
- `"S<sec>"` (Single inner or outer bed, **$\text{sec}$ pts**): all other points with $R_{\text{bo}} < r < R_{\text{do}}$.

Report `dart_beds` for each visit as a 3-element list of bed label strings sorted in **standard ASCII lexicographical order** (i.e., Python `sorted(...)`, where `'1'` precedes `'2'`; synthetic examples: `["D10", "S1", "T18"]` or `["S11", "S2", "T15"]`).

### 2. Simplified Order-Independent 501 Double-Out Adjudication

Because only the pre-visit empty board and the post-visit 3-dart board are observed, the sequential throwing order of the 3 darts cannot be observed. Accordingly, instead of sequential WDF Rules §§2.02 and 2.05 (which require the specific dart reducing the remaining score to zero to be a double), this task evaluates a **simplified, order-independent 3-dart Double-Out variant** determined uniquely by `starting_remaining` and the unordered multiset of 3 embedded darts:

Let `visit_total` be the sum of the 3 dart point values, `rem = starting_remaining - visit_total`, and `has_double` be `true` if and only if **at least one** of the 3 darts in `dart_beds` is a double (`"D1"`..`"D20"` or `"DB"` — note `"SB"` is **not** a double):
- `"valid_checkout"`: `rem == 0` **and** `has_double` is `true` -> `ending_remaining = 0`.
- `"bust"`: `rem < 0`, **or** `rem == 1`, **or** (`rem == 0` **and** `has_double` is `false`) -> visit is voided, so `ending_remaining = starting_remaining`.
- `"in_play"`: `rem >= 2` -> `ending_remaining = rem`.

## Output Format

Write your final result to `/workspace/answer.json` as a single JSON object containing only the top-level key `"visits"` mapping the exact 8 visit IDs `"visit_01"` through `"visit_08"`. Each visit object must contain exact keys `"dart_beds"` (ASCII-sorted 3-string list), `"visit_total"` (JSON integer), `"checkout_outcome"` (`"valid_checkout"`, `"bust"`, or `"in_play"`), and `"ending_remaining"` (JSON integer).

The values shown below are **synthetic placeholders** (illustrating a hypothetical `starting_remaining = 152` visit) and do not correspond to any ground-truth answer:

```json
{
  "visits": {
    "visit_01": {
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

Binary pass/fail (`1` or `0`): you pass (`reward = 1`) if and only if `/workspace/answer.json` is valid JSON with no duplicate or whitespace-colliding keys and **all 8/8 visits** match exact `dart_beds` (ASCII-sorted 3-element list, 24/24 darts exact), exact integer `visit_total`, exact `checkout_outcome`, and exact integer `ending_remaining`.
