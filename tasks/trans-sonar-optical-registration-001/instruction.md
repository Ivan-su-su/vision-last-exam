You are given synchronized underwater Remotely Operated Vehicle (ROV) opti-acoustic sensor observations across seven distinct underwater stations (`station_01` through `station_07`):

- Seven calibrated rectified underwater stereo optical camera pairs (`640x480` RGB): `/workspace/optical/station_01_left.png`, `/workspace/optical/station_01_right.png` through `/workspace/optical/station_07_left.png`, `/workspace/optical/station_07_right.png`
- Seven shuffled forward-looking multibeam acoustic imaging sonar scans (`512x512` 8-bit grayscale polar images): `/workspace/sonar/sonar_A.png` through `/workspace/sonar/sonar_G.png`
- Sensor intrinsics, rigid-body ROV extrinsics, and sonar polar geometry: `/workspace/rov_calibration.json`
- Required output file: `/workspace/answer.json`

### Sensor Geometry & Physical Definitions

1. **Calibrated Underwater Stereo & ROV Extrinsics (`/workspace/rov_calibration.json`):**
   - Both left and right optical cameras follow an undistorted pinhole model (`640x480`, `fx = fy = 600.0 px`, `cx = 320.0 px`, `cy = 240.0 px`) with horizontal stereo baseline `B = 0.12 m` (disparity `d = u_left - u_right > 0`, depth `Z_C = fx * B / d`).
   - Rigid-body homogeneous transforms `T_body_from_cam_left` ($T^B_{C_L}$) and `T_body_from_sonar` ($T^B_S$) map 3D coordinates from the left camera optical frame ($+X_C$ right, $+Y_C$ down, $+Z_C$ forward) and sonar frame ($+X_S$ forward, $+Y_S$ azimuth-positive, $+Z_S$ elevation) into the shared ROV body frame (`T_sonar_from_cam_left = inv(T_body_from_sonar) @ T_body_from_cam_left`).

2. **Polar Multibeam Sonar Coordinate Frame (`512x512`):**
   - Each sonar scan `sonar_A.png`..`sonar_G.png` is an 8-bit grayscale polar intensity image (`0..255`) with horizontal field of view `80.0°` (`[-40°, +40°]`), vertical beam aperture `40.0°` (`[-20°, +20°]`), and maximum range `R_max = 10.0 m`.
   - Row index `row in {0..511}` maps linearly to metric slant range:
     `r(row) = (row / 511.0) * 10.0` (in meters, where `r = sqrt(X_S^2 + Y_S^2 + Z_S^2)`).
   - Column index `col in {0..511}` maps linearly to azimuth bearing:
     `bearing_deg(col) = -40.0 + (col / 511.0) * 80.0` (in degrees, where `bearing_deg = atan2(Y_S, X_S) * 180 / pi`).

3. **Bijective Cross-Modal Registration (`matched_sonar`) & Mid-to-Far-Field Acoustic Reflector Centroid (`range_m`, `bearing_deg`):**
   - Each optical stereo station `station_01`..`station_07` corresponds bijectively (1-to-1) to exactly one acoustic sonar scan in `{"sonar_A", "sonar_B", "sonar_C", "sonar_D", "sonar_E", "sonar_F", "sonar_G"}`. Across all seven stations, `matched_sonar` must be a duplicate-free permutation of `sonar_A`..`sonar_G`.
   - On each station's matched sonar scan, select all strong mid-to-far-field structural acoustic return pixels satisfying:
     `intensity(row, col) >= 160` AND `4.5 <= r(row) <= 9.8` (meters).
   - Compute the intensity-weighted acoustic reflector centroid in the ROV sonar frame:
     - `range_m = sum(intensity * r(row)) / sum(intensity)` (in meters)
     - `bearing_deg = sum(intensity * bearing_deg(col)) / sum(intensity)` (in degrees, `[-40, +40]`)

### Output Schema & Binary Pass Criteria

Write UTF-8 JSON (without duplicate or whitespace-colliding keys, `<= 256 KiB`) to `/workspace/answer.json` matching this exact schema:

```json
{
  "stations": {
    "station_01": {
      "matched_sonar": "<sonar_A|sonar_B|sonar_C|sonar_D|sonar_E|sonar_F|sonar_G>",
      "range_m": <number>,
      "bearing_deg": <number>
    },
    "station_02": {
      "matched_sonar": "<sonar_A|sonar_B|sonar_C|sonar_D|sonar_E|sonar_F|sonar_G>",
      "range_m": <number>,
      "bearing_deg": <number>
    },
    "station_03": {
      "matched_sonar": "<sonar_A|sonar_B|sonar_C|sonar_D|sonar_E|sonar_F|sonar_G>",
      "range_m": <number>,
      "bearing_deg": <number>
    },
    "station_04": {
      "matched_sonar": "<sonar_A|sonar_B|sonar_C|sonar_D|sonar_E|sonar_F|sonar_G>",
      "range_m": <number>,
      "bearing_deg": <number>
    },
    "station_05": {
      "matched_sonar": "<sonar_A|sonar_B|sonar_C|sonar_D|sonar_E|sonar_F|sonar_G>",
      "range_m": <number>,
      "bearing_deg": <number>
    },
    "station_06": {
      "matched_sonar": "<sonar_A|sonar_B|sonar_C|sonar_D|sonar_E|sonar_F|sonar_G>",
      "range_m": <number>,
      "bearing_deg": <number>
    },
    "station_07": {
      "matched_sonar": "<sonar_A|sonar_B|sonar_C|sonar_D|sonar_E|sonar_F|sonar_G>",
      "range_m": <number>,
      "bearing_deg": <number>
    }
  }
}
```

Scoring is strictly binary (`{0, 1}`). Your submission scores `1` if and only if **all** of the following hold simultaneously (evaluated on unrounded floating-point comparisons with inclusive boundaries):
- All `7 / 7` stations `station_01`..`station_07` are present with exact `matched_sonar` (forming a duplicate-free 1-to-1 bijection over `sonar_A`..`sonar_G`);
- For every station: `|range_m - gt_range_m| <= 0.35` meters;
- For every station: `|bearing_deg - gt_bearing_deg| <= 4.0` degrees.
