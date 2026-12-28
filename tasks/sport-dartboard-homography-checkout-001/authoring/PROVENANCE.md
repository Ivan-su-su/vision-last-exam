# Provenance & Asset Audit — `sport-dartboard-homography-checkout-001`

## 1. Matrix Coverage
- **Domain:** `D07 Competitive Sports`
- **Capability:** `III. Super-Decoding` (uncalibrated 3-camera oblique dartboard projective pole-polar self-calibration, wire-number ring orientation decoding, metric 2D steel-tip board-entry localization within `<= 4.2 mm` under 120–160 mm shaft/flight parallax, and order-independent 501 Double-Out adjudication)
- **Modality:** `multi_image` (`48` stripped `1280x720` RGB JPEGs across `8` three-dart visits × `3` cameras × empty/final pairs, `strict_zero_face`)

## 2. Source Dataset & Objective Ground Truth Provenance
- **Dataset:** DartScribe (`geforcefan/dartscribe`)
- **Platform:** Hugging Face Datasets (`https://huggingface.co/datasets/geforcefan/dartscribe`)
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`, attributed in `NOTICE`)
- **Physical Capture & GT Origin:** Real 3-camera oblique vision rig (~55°–60° viewing tilt spaced ~120° in azimuth) recording steel-tip darts embedded in standard WDF bristle dartboards (`double_outer_diameter = 340.0 mm`, `treble_outer_diameter = 214.0 mm`, `bull_outer_diameter = 34.0 mm`, `bull_inner_diameter = 14.0 mm`). Ground-truth 2D board-plane coordinates (`gt_board_positions_norm × 170.0 mm`) and scoring beds originate from DartScribe's sub-pixel multi-view board-wire calibration and human-verified physical throw coordinates (`24` darts across `8` visits). Only physical WDF ring dimensions in millimeters and `starting_remaining` scores are exposed in `/workspace/match_state.json`; all pre-computed camera homographies, wire-crossing pixel coordinates, and wire angles have been stripped so solvers must self-calibrate purely from raw pixels.

## 3. Selected Visits & Anonymized Mapping

| Task Visit ID | Upstream Source Throw Group | Ground-Truth Dart Beds (ASCII-sorted) | Visit Total | Assigned `starting_remaining` | Order-Independent Outcome (`ending_remaining`) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `visit_01` | `throws/0e0b471a-ad79-44f1-9353-c73d969c6acf/2026-10-05T06-41-48-217` | `["S5", "S5", "T20"]` | 70 | 152 | `in_play` (82) |
| `visit_02` | `throws/21cf24e7-76b9-483c-8191-3a586f12b015/2026-10-02T11-47-13-775` | `["DB", "S19", "S7"]` | 76 | 76 | `valid_checkout` (0) |
| `visit_03` | `throws/02797928-9029-4703-b3a3-632a7fd903fa/2026-09-25T18-17-52-786` | `["S19", "S4", "SB"]` | 48 | 49 | `bust` (49, leaves 1) |
| `visit_04` | `throws/0e0b471a-ad79-44f1-9353-c73d969c6acf/2026-10-05T06-41-24-133` | `["S7", "S7", "T7"]` | 35 | 101 | `in_play` (66) |
| `visit_05` | `throws/02797928-9029-4703-b3a3-632a7fd903fa/2026-09-25T18-18-05-507` | `["D16", "M", "M"]` | 32 | 32 | `valid_checkout` (0) |
| `visit_06` | `throws/02797928-9029-4703-b3a3-632a7fd903fa/2026-09-25T18-18-29-651` | `["S12", "S20", "S20"]` | 52 | 46 | `bust` (46, over-score) |
| `visit_07` | `throws/21cf24e7-76b9-483c-8191-3a586f12b015/2026-10-02T11-46-50-091` | `["S20", "S5", "SB"]` | 50 | 50 | `bust` (50, SB is not a double) |
| `visit_08` | `throws/02797928-9029-4703-b3a3-632a7fd903fa/2026-09-25T18-18-17-452` | `["S16", "S16", "S8"]` | 40 | 128 | `in_play` (88) |

## 4. Solvability Reason (`TASK_DESIGN.md §3.2`)
1. **Decisive visual cues:** In each visit's three empty reference images (`visits/<visit_id>/empty_cam{0,1,2}.jpg`), the concentric red/green bullseye, `TrebleOuter` (`214 mm`), and `DoubleOuter` (`340 mm`) sisal rings together with the 20 radial sector colour transitions and the clipped outer metal wire number ring `[20, 1, 18, ..., 5]` define the exact 8-DoF camera-to-board projective homography $H_c$, while the three final-board images (`visits/<visit_id>/visit_cam{0,1,2}.jpg`) capture each steel needle entering the `z = 0` bristle plane from three ~120°-separated azimuths.
2. **Extraction & derivation chain:** Recovering the line at infinity via projective pole-polar conjugacy $\ell_\infty = Q_{\text{outer}} p_{\text{bull}}$ between the `DoubleOuter` conic and the bullseye center (correcting the 60–125 px perspective foreshortening offset of the 2D ellipse center), resolving modulo-`36°` rotational symmetry by fusing multi-view wire-digit occupancy against the asymmetric 1-digit/2-digit WDF sector necklace (necessary because the black sisal board is physically rotated `-108°` inside the clipped number ring in `visit_03, 05, 06, 08`) followed by 8-DoF ECC photometric alignment, and intersecting directional needle-terminus foreground maps with sharp `z = 0` 3-camera geometric intersection maps uniquely recovers all 24 metric `[x_mm, y_mm]` board-plane entry points while cancelling off-plane barrel/flight parallax (`z ≈ 30–160 mm`).
3. **Uniqueness & tolerance justification:** Across all `24` darts, the deterministic reference solver (`solution/solve.sh`) achieves a maximum Euclidean tip localization error of `3.95 mm` (comfortable inside the inclusive `<= 4.2 mm` per-dart tolerance evaluated via exact `decimal.Decimal` squared-distance optimal `3!` bipartite matching) and `24/24` exact scoring beds—including boundary throws (`visit_03` at `7.56 mm` outside the `7.0 mm` inner-bull wire and `visit_04` at `106.5 mm` inside the `107.0 mm` treble wire)—while visual bed-center eyeballing (`1/24` tips `<= 4.2 mm`), 2D ellipse-center affine warps (`0/24` tips), logo-orientation shortcuts (`0/24` tips), and single-camera projections (`0–7/24` tips) all fail (`reward = 0`).

## 5. Privacy, Metadata Hygiene & Reproducible Anti-Shortcut Ablations
- **Face & PII Check (`strict_zero_face`):** All 48 dartboard photographs across all 3 physical board rigs were visually audited; zero human faces, body parts, or personally identifiable text appear in any frame.
- **Metadata Stripping:** Every exported RGB JPEG (`48` files, `1280x720`, total `6.67 MiB`) was rebuilt from raw pixel buffers via Pillow without EXIF, ICC, or comment chunks, and original session UUIDs/timestamps were replaced by shuffled IDs `visit_01`..`visit_08`.
- **Order-Independent Adjudication Well-Posedness:** Because only the empty reference board (`throw-0`) and the final 3-dart board (`throw-3`) are provided in `/workspace`, sequential throwing order is unobservable; `instruction.md` explicitly defines the order-independent 3-dart Double-Out variant (`rem == 0` with at least one double in `{"D1".."D20", "DB"}` yields `"valid_checkout"`), and all output example values in `instruction.md` are synthetic placeholders with zero ground-truth overlap (`TASK_DESIGN.md §4.1`).
- **Reproducible Calibration, Anti-Eyeball & Parallax Ablations (`authoring/ablation_baselines.py`):**
  - Known-bed geometric-center eyeball shortcut (even given all 24 exact ground-truth bed labels, placing each dart at its bed center): `1/24` tips `<= 4.2 mm`, `reward = 0`.
  - Naive 2D outer-ellipse center affine warp (no projective pole-polar $\ell_\infty = Q p_{\text{bull}}$): `0/24` tips `<= 4.2 mm` (`3/24` beds, `reward = 0`).
  - Brand-logo fixed-orientation shortcut (assuming rim `WINMAU` logo sits fixed at sector `20` without wire-number decoding): `0/24` tips `<= 4.2 mm` (`6/24` beds, `reward = 0`).
  - Single-camera foreground connected-component centroid + self-calibrated homography (`cam0` / `cam1` / `cam2`): `0/24`, `0/24`, and `1/24` tips `<= 4.2 mm` (`5/24` beds each, `reward = 0`).
  - Single-camera WITH directional needle-terminus filtering (`cam0` / `cam1` / `cam2`, no multi-view consensus): `7/24`, `4/24`, and `0/24` tips `<= 4.2 mm` (`11/24`, `11/24`, `1/24` beds, `reward = 0`).
  - 3-camera `z = 0` plane-sweep minimum consensus WITHOUT directional needle-terminus filtering: `19/24` tips `<= 4.2 mm` (`21/24` beds, `reward = 0`).
  - Full 3-camera uncalibrated projective pole-polar + wire-ring decoding + ECC + `z = 0` plane-sweep + directional needle-terminus filter (`solution/solve.sh`): `24/24` tips `<= 4.2 mm` (`max_err = 3.95 mm`), `24/24` beds (`8/8` visits, `reward = 1`).

## 6. Frontier Model Self-Evaluation (`TASK_DESIGN.md §2.2`)
- **Model, Environment & Trace:** `Gemini Carbon (High)`, strictly airgapped (`web_search = 0`, Docker `--network=none`, isolated `/workspace` containing only `environment/assets/` and `instruction.md`, zero access to `tests/` or `solution/`). Full scored prediction and verifier report are archived in `authoring/frontier_self_eval.json` (replayed automatically in `authoring/ablation_baselines.py`), and the sanitized tool trace is archived in `authoring/frontier_self_eval_trace.json`.
- **Outcome:** **`reward = 0`** (`valid_format = true`, `exact_visits = 5 / 8`, `tips_within_4p2mm = 21 / 24`, `exact_darts = 23 / 24`).
- **Observed Run Behavior:** The agent successfully self-calibrated all 24 camera homographies via pole-polar initialization, wire-number ring decoding (handling the `-108°` rotated sisal board in `visit_03, 05, 06, 08`), and spider-wire Levenberg-Marquardt refinement (`~0.38 mm` wire RMS), followed by 2D downward needle-tip hotspot fusion and 2-segment piecewise 3D shaft peeling. It solved `5/8` visits completely (`visit_02, 03, 06, 07, 08` with `0.60–2.97 mm` tip errors), but failed on three visits:
  1. `visit_04`: localized the `T7` dart at `[-60.86, -88.17] mm` (`r = 107.14 mm`, `5.1004 mm` error `> 4.2 mm`), crossing outside the `107.0 mm` outer treble wire and misclassifying `"T7"` as `"S7"` (`["S7", "S7", "S7"]`, `visit_total = 21`, `ending_remaining = 80` vs. GT `["S7", "S7", "T7"]`, `visit_total = 35`, `ending_remaining = 66`);
  2. `visit_01`: `5.9346 mm > 4.2 mm` tip error on the barrel-occluded `S5` dart (`[-17.78, 93.80] mm`);
  3. `visit_05`: `7.2244 mm > 4.2 mm` tip error on the foreshortened outer-rim `D16` dart (`[-139.70, -78.43] mm`).
- **Hypothesized Causes:** Under steep ~58° oblique viewing with shadowless 360° LED ring illumination, tight 3-dart clusters (`visit_01` in `S5/T20` and `visit_04` in `S7/T7`) combine mutual two-camera barrel/flight occlusion with 10°–35° collision kinks between the embedded steel needle and protruding tungsten barrel; sequential foreground mask peeling truncated needle-entry pixels on occluded darts, biasing the `z = 0` tip estimate `5.1–7.2 mm` along the remaining unoccluded ray.
