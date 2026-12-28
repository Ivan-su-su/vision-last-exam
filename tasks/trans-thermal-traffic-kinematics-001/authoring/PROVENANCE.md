# Provenance, Physical-Vehicle Validation & Frontier Audit — `trans-thermal-traffic-kinematics-001`

## 1. Matrix Coverage & Source Dataset
- **Domain:** `D06 Transportation & Aerospace`
- **Capability:** `III. Super-Decoding` (perspective-consistent airborne UAV ego-motion decoupling and physical-vehicle ground-referenced highway kinematic inversion across unannotated LWIR thermal imagery)
- **Modality:** `silent_video` (`12` strictly disjoint silent `640x512` `25 fps` `6.0 s` LWIR thermal MP4 clips, `1,800` frames total, `0` audio streams, `23 MiB` total, `face_policy = "strict_zero_face"`)
- **Upstream Dataset:** DARTS Thermal Traffic Monitoring Dataset (`marviiinnn123/DARTS-thermal`, Smart Urban Mobility Laboratory, University of South Florida; 200-ft AGL aerial LWIR recordings over Florida Interstates I-75 and I-275: `cong2`, `cong3`, `free1`, `free2`, `inc1`).
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`, attributed in `NOTICE`).

## 2. Clip Selection, Calibration & Physical-Vehicle Ground Truth (`12` Clips, `63` Deduplicated Vehicles)

Every clip is a strictly disjoint `150`-frame (`6.0 s`) excerpt stripped of audio and metadata (`-an -map_metadata -1 -fflags +bitexact`). Pre-segmented static `shoulder_rois_xyxy` are **not** supplied in `/workspace/roadway_calibration.json`: solvers must autonomously separate ground-plane stationary background from adjacent/opposing travel lanes, parked breakdown-shoulder vehicles, and oblique-pitch altitude parallax.

1. **Metric Ground-Scale Calibration (`meters_per_pixel`):** All recordings monitor multi-lane US Interstate mainlines governed by the AASHTO standard `12.0 ft = 3.6576 m` lane width. Measuring the transverse pixel span across marked travel lanes at each clip's target carriageway centerline `y_mid = 0.5 * (y1 + y2)` (`52.0` to `85.0 px/lane`) yields `meters_per_pixel = 3.6576 / lane_width_px` (`0.04304–0.07035 m/px`).
2. **Perspective-Consistent Drone Ego-Velocity (`drone_speed_kmh`):** Because oblique camera pitch creates a vertical drift gradient across rows `y` (up to `~29%` top-to-bottom across `inc1`), stationary ground-plane optical flow outside `roadway_roi_xyxy` is fitted with a linear perspective model `dx_bg(y) = a * y + b` via RANSAC and evaluated at the target carriageway centerline `y_mid` (`drone_speed_kmh = -dx_bg(y_mid) * 25.0 * meters_per_pixel * 3.6`).
3. **Deduplicated Physical-Vehicle Tracking & Rigid-Body ZNCC Reference (`solution/solve.sh`):** Moving KLT features inside `roadway_roi_xyxy` (`|dx_gnd| >= 8 km/h`, `|dy_gnd| < 2.0 px/f`) are clustered per frame (`max_dx <= 2.8 m`, `max_dy <= 0.28 * lane_px`, `dv <= 12 km/h`), linked over time, and merged across longitudinal vehicle extents (including heavy tractor-trailers and pickup-trailer combinations) so each rigid chassis or coupled multi-unit combination counts as **strictly one** physical vehicle, while recovering low-contrast cool-roofed dark vehicles missed by radiance-weighted bulk FFT correlation. Every qualifying vehicle traversing `>= 50%` of the ROI width (`|x_end - x_start| >= 0.5 * (x2 - x1)`) has its velocity refined via unclipped rigid-body normalized cross-correlation (`cv2.matchTemplate`) with Theil-Sen median slope estimation, yielding Edie's duration-weighted space-mean speed `sum(s_i * tau_i) / sum(tau_i)`, `fastest_vehicle_speed_kmh`, and `slowest_vehicle_speed_kmh`.

### Complete 12-Clip Ground Truth & Triple-Method Cross-Validation Table

Below we compare our reference GT (`solution/solve.sh`, rigid-body ZNCC) against **two completely independent estimators**:
1. **Independent KLT Point-Cloud Estimator (`authoring/per_vehicle_validation.py`)** — purely instantaneous optical-flow clustering with zero template matching;
2. **Independent Airgapped `f-k` + Radon + Visual Sub-Template Estimator** — produced independently in our zero-leak airgapped `Gemini Carbon (High)` run (`authoring/frontier_self_eval.json`, `f-k` velocity-cone filtering + Radon slant-stack + manual 11-keyframe montage audit).

All three independent pipelines agree on the **exact physical vehicle count (`63 / 63` across `12 / 12` clips)** with zero double-counting and zero missed dark vehicles:

| Clip | Source & Frames | `m/px` | `roadway_roi_xyxy` | `\|V\|` | Min Same-Lane Sep | GT `drone` | Airgapped `\|Δdr\|` | GT `Edie` | KLT `\|ΔE\|` | Airgapped `\|ΔE\|` | GT `Fast` (KLT/Air `\|Δ\|`) | GT `Slow` (KLT/Air `\|Δ\|`) | 45–55% Drift | Direction & Regime |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `highway_01` | `cong2` `570..719` | `0.04877` | `[20,186,620,292]` | 2 | `—` (2 lanes) | `+15.15` | `0.06` | `30.37` | `0.63` | `0.18` | `30.52` (`0.35`/`0.28`) | `30.19` (`0.96`/`0.07`) | `0.43` | `L->R`, `moderate_flow` |
| `highway_02` | `free2` `570..719` | `0.04304` | `[245,136,625,440]` | 5 | `9.9 m` | `+13.54` | `0.05` | `89.11` | `0.71` | `0.35` | `102.58` (`0.75`/`0.18`) | `82.89` (`0.46`/`0.82`) | `0.00` | `L->R`, `free_flow` |
| `highway_03` | `cong3` `930..1079` | `0.05487` | `[20,232,620,340]` | 2 | `15.7 m` | `-17.00` | `0.29` | `16.25` | `0.11` | `0.82` | `18.88` (`1.63`/`1.62`) | `14.45` (`0.92`/`0.61`) | `0.00` | `L->R`, `queued_jam` |
| `highway_04` | `inc1` `570..719` | `0.07035` | `[20,65,620,158]` | 4 | `34.2 m` | `-16.42` | `0.51` | `121.94` | `3.17` | `1.71` | `136.50` (`3.14`/`1.87`) | `112.48` (`2.82`/`2.61`) | `0.00` | `R->L`, `free_flow` |
| `highway_05` | `free1` `390..539` | `0.04877` | `[20,100,620,400]` | 8 | `9.5 m` | `+15.16` | `0.08` | `74.57` | `0.97` | `0.75` | `106.32` (`1.65`/`1.08`) | `62.64` (`0.81`/`1.24`) | `0.00` | `L->R`, `moderate_flow` |
| `highway_06` | `cong3` `210..359` | `0.05487` | `[20,212,620,340]` | 7 | `10.2 m` | `-17.09` | `0.16` | `23.21` | `0.95` | `0.64` | `25.34` (`0.81`/`0.52`) | `18.93` (`0.08`/`0.17`) | `0.00` | `L->R`, `queued_jam` |
| `highway_07` | `free1` `200..349` | `0.04877` | `[20,100,620,400]` | 7 | `7.2 m` | `+15.21` | `0.15` | `85.38` | `1.72` | `0.06` | `95.48` (`1.55`/`0.47`) | `79.69` (`1.69`/`0.30`) | `0.00` | `L->R`, `free_flow` |
| `highway_08` | `cong3` `1260..1409` | `0.05487` | `[20,212,620,340]` | 4 | `6.0 m` | `-17.27` | `0.25` | `14.52` | `0.17` | `0.44` | `17.49` (`0.02`/`0.45`) | `13.63` (`0.34`/`0.16`) | `0.50` | `L->R`, `queued_jam` |
| `highway_09` | `inc1` `375..524` | `0.07035` | `[20,65,620,158]` | 3 | `31.7 m` | `-16.02` | `0.54` | `99.37` | `2.47` | `0.87` | `119.70` (`2.97`/`1.57`) | `89.92` (`1.29`/`1.03`) | `0.00` | `R->L`, `free_flow` |
| `highway_10` | `free2` `870..1019` | `0.04304` | `[20,152,620,440]` | 7 | `6.3 m` | `+13.78` | `0.06` | `70.80` | `1.10` | `0.48` | `90.37` (`1.45`/`0.44`) | `57.93` (`0.93`/`0.03`) | `0.00` | `L->R`, `moderate_flow` |
| `highway_11` | `inc1` `0..149` | `0.07035` | `[20,65,620,158]` | 9 | `6.1 m` | `-15.19` | `0.46` | `94.72` | `1.96` | `0.37` | `105.98` (`2.40`/`0.16`) | `88.75` (`1.01`/`1.05`) | `0.00` | `R->L`, `free_flow` |
| `highway_12` | `inc1` `210..359` | `0.07035` | `[20,65,620,158]` | 5 | `40.7 m` | `-16.04` | `0.16` | `89.05` | `1.88` | `0.15` | `93.24` (`1.97`/`0.03`) | `81.29` (`0.36`/`0.62`) | `0.00` | `R->L`, `free_flow` |

### Inspectable Per-Vehicle Audit for `highway_05` (`authoring/per_vehicle_validation.py`)

Directly verifying physical-vehicle deduplication and cool-roofed vehicle recall on `highway_05` (`8` physical vehicles; frame `63` bottom-lane bright car strictly represented by a **single** track `V02` spanning `box=[250..371]`, and the two low-contrast cool-roofed fast cars in the upper lane `V06` and `V07` fully recovered, shifting Edie space-mean speed from the old radiance-biased FFT `66.06 km/h` to `74.57 km/h`):

| Track | Frame Range (`τ`) | `t_start (x, y)` | `t_mid (x, y)` | `t_end (x, y)` | KLT Speed (km/h) | Frame 63 Audit (`t = 63`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `V01` | `65..130` (`66 f`) | `(32.0, 346.5)` | `(313.5, 346.5)` | `(606.5, 338.5)` | `61.83` | not yet entered |
| `V02` | `31..94` (`64 f`) | `(30.5, 357.5)` | `(306.0, 356.5)` | `(604.5, 339.5)` | `63.69` | **single track** at `(310.5, 351.5)`, `x-box=[250..371]` |
| `V03` | `18..74` (`57 f`) | `(28.5, 291.0)` | `(316.5, 303.5)` | `(612.5, 287.0)` | `68.09` | adjacent lane at `(517.5, 295.5)`, `x-box=[466..569]` |
| `V04` | `93..145` (`53 f`) | `(30.5, 293.5)` | `(300.0, 270.5)` | `(602.5, 253.5)` | `71.26` | not yet entered |
| `V05` | `0..47` (`48 f`) | `(52.5, 327.5)` | `(334.5, 321.0)` | `(607.0, 320.5)` | `72.74` | already exited |
| `V06` | `11..50` (`40 f`) | `(21.0, 166.5)` | `(307.5, 169.0)` | `(602.0, 160.5)` | `90.73` | upper-lane cool-roofed fast car (recovered) |
| `V07` | `106..141` (`36 f`) | `(24.0, 158.0)` | `(294.0, 172.5)` | `(594.5, 166.5)` | `104.67` | upper-lane cool-roofed fast car (recovered) |
| `V08` | `0..29` (`30 f`) | `(246.5, 295.5)` | `(454.0, 313.0)` | `(603.5, 302.5)` | `76.47` | already exited |

## 3. Solvability Reason (`TASK_DESIGN.md §3.2`)

**Solvability Reason:** Across all `150` frames (`6.0 s` at `25 fps`) of each silent LWIR clip (`clips/highway_01..12.mp4`), stationary roadside pavement joints, guardrails, median markings, and embankment features outside `roadway_roi_xyxy` encode the projective row-dependent camera ego-drift `dx_bg(y)`, while moving vehicle thermal silhouettes inside `roadway_roi_xyxy` encode composite apparent velocities `v_img,i`, anchored metrically by the calibrated AASHTO lane-width scale `meters_per_pixel` at centerline `y_mid = 0.5 * (y1 + y2)` in `/workspace/roadway_calibration.json`. Fitting `dx_bg(y) = a * y + b` via RANSAC across stationary background rows determines the signed carriageway-depth drone velocity `drone_speed_kmh = -dx_bg(y_mid) * fps * meters_per_pixel * 3.6`; subtracting ego-motion, deduplicating each rigid or coupled multi-unit vehicle (recovering cool-roofed dark cars while enforcing `>= 50%` ROI traversal), and refining each physical trajectory via unclipped rigid-body matching uniquely yields Edie's duration-weighted space-mean speed `traffic_ground_speed_kmh`, `fastest_vehicle_speed_kmh`, `slowest_vehicle_speed_kmh`, `traffic_direction`, `regime`, and `fastest_clip`. Across all `12` clips (`63` deduplicated vehicles, minimum same-lane separation `5.98 m >= 5.5 m`), three completely independent physical-vehicle pipelines (rigid-body ZNCC, KLT point-cloud clustering, and airgapped `f-k`+Radon+visual sub-template tracking) agree on `63/63` physical vehicles with max cross-method discrepancies (`<= 0.54 km/h` drone, `<= 3.17 km/h` KLT / `<= 1.71 km/h` airgapped Edie, `<= 3.14 km/h` fastest, `<= 2.82 km/h` slowest) strictly inside the inclusive tolerances (`<= 2.0 / 3.2 / 4.0 / 4.0 km/h`), while `45%–55%` traversal-threshold sensitivity is `<= 0.50 km/h` (`0.00` on `10/12` clips), minimum regime-boundary clearance is `3.42 km/h > 3.2 km/h`, and `fastest_clip` (`highway_04`, `121.94 km/h`) clears `#2` (`highway_09`, `99.37 km/h`) by `+22.57 km/h`.

## 4. Anti-Shortcut & Boundary Verification (`authoring/ablation_baselines.py`)

- Missing / malformed / duplicate-key / whitespace-colliding JSON -> `reward = 0` (exit `0`).
- Boolean masquerading as numeric speed -> `reward = 0` (exit `0`).
- Oversized `351`-digit integer (`OverflowError` guard) -> `reward = 0` (exit `0`).
- Exact `decimal.Decimal` inclusive boundaries across all `4` tolerances (`±2.0`, `±3.2`, `±4.0`, `±4.0 km/h`) -> `reward = 1`; `+0.0001 km/h` outside any single tolerance -> `reward = 0`.
- Bulk single-mode shortcut (setting `fastest = slowest = Edie`, ignoring intra-clip speed spread & cool-roofed fast cars) -> `reward = 0`.
- Zero ego-motion shortcut (`drone_speed_kmh = 0.0`) -> `reward = 0`.
- Offline `--network=none` Docker (`nop` = `0`, `oracle` = `1`, `73 / 73` checks, `0.0 km/h` error across all 12 clips).

## 5. Frontier Model Self-Evaluation (`TASK_DESIGN.md §2.2`)

- **Model & Environment:** `Gemini Carbon (High)`, strictly airgapped single trial (`web_search = 0`, isolated `/workspace` containing only `clips/highway_01..12.mp4`, `roadway_calibration.json`, and `instruction.md`; zero access to `tests/`, `solution/`, or external network). Full prediction and verifier report are archived in `authoring/frontier_self_eval.json`, and the complete sanitized tool-call trace (`288` events, `179` tool invocations, `14,753 s` = `4h 05m 53s`) is archived in `authoring/frontier_self_eval_trace.json`.
- **Outcome (Transparently Reported under Harbor Budget vs. Unbounded Time):**
  - **Within Harbor `[agent] timeout_sec = 7200` (`2h 00m`) budget:** **`reward = 0`** (`89 / 179` tool calls completed at `t = 7,200 s`, step `145`; `/workspace/answer.json` had not yet been written).
  - **With unbounded wall-clock time (`14,753 s` = `4h 05m 53s`, `> 2×` the Harbor timeout):** **`reward = 1`** (`73 / 73` checks passed, `max |Δ|` vs. GT: `0.54 km/h` drone, `1.71 km/h` Edie, `1.87 km/h` fastest, `2.61 km/h` slowest, exact `63 / 63` physical vehicles).
- **Observed Run Behavior (from `authoring/frontier_self_eval_trace.json`):**
  - Inspected `instruction.md`, `roadway_calibration.json`, and frame overviews across all 12 clips (steps `1`–`19`).
  - Executed **five iterative background ego-motion passes** across steps `20`–`136` (`74 min`, `85` tool calls: FPN median subtraction, row kymographs `row_kymos`, `bg_solved`, `bg_exact`, long-baseline non-cyclic Pearson NCC `bg_ncc`, and final Radon slant-stack verification `bg_final`) to fit the oblique-pitch perspective gradient `dx_bg(y)` without shoulder masks.
  - Started first-pass vehicle detection at step `145` (`20:39:35Z`, `89 / 179` tool calls) and crossed the `7,200 s` Harbor timeout (`21:22:31Z`) before completing initial vehicle verification.
  - Continuing past the 2-hour cutoff for an additional `1h 56m` (steps `149`–`282`), performed **four iterative vehicle-tracking and visual-audit passes** (`veh_audit`, `veh_audit_v2`, `veh_audit_v3`, `veh_audit_v4`, `montages`, and `final_verified`, combining direct background subtraction AND-gated with `f-k` velocity-cone filtering and unclipped visible sub-template matching, plus manual full-chassis refinement on multi-unit trucks in `highway_03` and `highway_11` at step `276`) before writing `/workspace/answer.json` at step `282` (`14,753 s`).
- **Hypothesized Causes & `TASK_DESIGN.md §2.2` Rationale:** Per `TASK_DESIGN.md §2.2`, we transparently report both the Harbor-budget failure (`reward = 0` at `7,200 s`) and the unbounded-time pass (`reward = 1` at `14,753 s`). Decoupling oblique-pitch airborne LWIR ego-motion without pre-segmented shoulder masks while recovering low-contrast cool-roofed vehicles and preventing multi-unit trailer splitting across `12` clips (`63` vehicles, `1,800` frames) represents a substantive real-world visual/kinematic bottleneck: even a top frontier coding+vision model required `4h 06m`, `179` tool calls, and `~150` rendered visual inspection sheets across `9` iterative passes to solve it cleanly, while simultaneously providing independent zero-leak confirmation of all `63 / 63` physical vehicles and tolerances.
