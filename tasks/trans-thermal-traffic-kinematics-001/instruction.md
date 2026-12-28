You are given six silent `6.0`-second (`150` frames at `25 fps`, `640x512`) aerial Long-Wave Infrared (LWIR) thermal drone videos patrolling parallel to multi-lane US interstate highways (`highway_01` through `highway_06`):

- Silent thermal clips: `/workspace/clips/highway_01.mp4` through `/workspace/clips/highway_06.mp4`
- Per-clip spatial ROIs and metric ground scale: `/workspace/roadway_calibration.json`
- Required output file: `/workspace/answer.json`

### Physical & Kinematic Definitions

1. **Coordinate Frame & Calibration (`/workspace/roadway_calibration.json`):**
   - Pixel coordinates `(x, y)` have origin `(0, 0)` at the top-left corner, `+x` increasing rightwards (`0..639`) and `+y` increasing downwards (`0..511`), aligned horizontally with the highway axis.
   - For each clip `highway_01`..`highway_06`, `/workspace/roadway_calibration.json` provides:
     - `meters_per_pixel`: calibrated ground-plane scale factor `s` (in `m/px`) for the target carriageway;
     - `roadway_roi_xyxy = [x1, y1, x2, y2]`: the active target multi-lane highway carriageway bounding box;
     - `shoulder_rois_xyxy`: static roadside shoulder/guardrail/median strips (outside active moving traffic lanes) showing fixed ground features.

2. **Airborne Drone Ground-Track Ego-Velocity (`drone_speed_kmh`):**
   - Each clip was captured from a patrolling UAV cruising horizontally along the highway. Because the drone itself is moving over the ground, static highway features (guardrails, lane dashes, pavement joints) drift horizontally across the image at mean velocity `dx_bg` (in `px/frame`).
   - Define the **signed** drone ground-track ego-velocity `drone_speed_kmh` (in `km/h`) as:
     `drone_speed_kmh = -dx_bg * fps * meters_per_pixel * 3.6`
     - Positive (`> 0`): the drone flies left-to-right over the ground (stationary ground features drift leftward in the image, `dx_bg < 0`).
     - Negative (`< 0`): the drone flies right-to-left over the ground (stationary ground features drift rightward in the image, `dx_bg > 0`).

3. **Ground-Referenced Carriageway Space-Mean Traffic Speed (`traffic_ground_speed_kmh`) & Direction (`traffic_direction`):**
   - Let `v_img` (in `px/frame`) denote the **full-clip space-mean apparent horizontal image-plane velocity** of all moving vehicles traversing `roadway_roi_xyxy` across the `150`-frame (`6.0 s`) window—defined over the 2D carriageway space-time domain (`roadway_roi_xyxy × [0, 149]`) as the aggregate horizontal displacement rate across all active lanes (rather than a single-frame instantaneous spot speed or a single fastest/slowest lane extremum; both bulk moving-silhouette spatiotemporal cross-correlation and Edie trajectory-duration-weighted per-vehicle space-mean estimators target this same carriageway space-mean velocity and agree well within the `±6.0 km/h` pass tolerance).
   - Subtracting the drone's apparent background drift `dx_bg` yields the ground-referenced signed carriageway space-mean horizontal velocity in `px/frame`:
     `v_gnd = v_img - dx_bg`.
   - Report:
     - `traffic_ground_speed_kmh = |v_gnd| * fps * meters_per_pixel * 3.6` (non-negative speed in `km/h`);
     - `traffic_direction`: `"left_to_right"` if `v_gnd > 0`, or `"right_to_left"` if `v_gnd < 0`.

4. **Traffic Flow Regime (`regime`) & Ascending Speed Order (`ascending_speed_order`):**
   - Classify each clip's `traffic_ground_speed_kmh` into one of three regimes:
     - `"queued_jam"` if `traffic_ground_speed_kmh < 26.0`
     - `"moderate_flow"` if `26.0 <= traffic_ground_speed_kmh < 75.0`
     - `"free_flow"` if `traffic_ground_speed_kmh >= 75.0`
   - Report `ascending_speed_order` as a duplicate-free permutation of `["highway_01", ..., "highway_06"]` ordered from **lowest `traffic_ground_speed_kmh` to highest `traffic_ground_speed_kmh`**.

### Output Schema & Binary Pass Criteria

Write UTF-8 JSON (without duplicate or whitespace-colliding keys, `<= 256 KiB`) to `/workspace/answer.json` matching this exact schema:

```json
{
  "clips": {
    "highway_01": {
      "drone_speed_kmh": <number>,
      "traffic_ground_speed_kmh": <number>,
      "traffic_direction": "<left_to_right|right_to_left>",
      "regime": "<queued_jam|moderate_flow|free_flow>"
    },
    "highway_02": {
      "drone_speed_kmh": <number>,
      "traffic_ground_speed_kmh": <number>,
      "traffic_direction": "<left_to_right|right_to_left>",
      "regime": "<queued_jam|moderate_flow|free_flow>"
    },
    "highway_03": {
      "drone_speed_kmh": <number>,
      "traffic_ground_speed_kmh": <number>,
      "traffic_direction": "<left_to_right|right_to_left>",
      "regime": "<queued_jam|moderate_flow|free_flow>"
    },
    "highway_04": {
      "drone_speed_kmh": <number>,
      "traffic_ground_speed_kmh": <number>,
      "traffic_direction": "<left_to_right|right_to_left>",
      "regime": "<queued_jam|moderate_flow|free_flow>"
    },
    "highway_05": {
      "drone_speed_kmh": <number>,
      "traffic_ground_speed_kmh": <number>,
      "traffic_direction": "<left_to_right|right_to_left>",
      "regime": "<queued_jam|moderate_flow|free_flow>"
    },
    "highway_06": {
      "drone_speed_kmh": <number>,
      "traffic_ground_speed_kmh": <number>,
      "traffic_direction": "<left_to_right|right_to_left>",
      "regime": "<queued_jam|moderate_flow|free_flow>"
    }
  },
  "ascending_speed_order": ["<clip_id>", "<clip_id>", "<clip_id>", "<clip_id>", "<clip_id>", "<clip_id>"]
}
```

Scoring is strictly binary (`{0, 1}`). Your submission scores `1` if and only if **all** of the following hold simultaneously (evaluated on unrounded floating-point comparisons with inclusive boundaries):
- For every clip `highway_01`..`highway_06`:
  - `|drone_speed_kmh - gt_drone_speed_kmh| <= 4.0` km/h;
  - `|traffic_ground_speed_kmh - gt_traffic_ground_speed_kmh| <= 6.0` km/h;
  - `traffic_direction` matches ground truth (`6 / 6` exact);
  - `regime` matches ground truth (`6 / 6` exact);
- `ascending_speed_order` matches the exact ground-truth ascending `traffic_ground_speed_kmh` permutation.
