# Data Provenance & Construction Log — `forensics-prnu-sensor-attribution-001`

## Upstream Source
- **Platform:** HuggingFace Datasets (`unibuc-cs/PRNU`)
- **License:** `CC-BY-SA-4.0` (verified in dataset card YAML `license: cc-by-sa-4.0`).
- **Source Cameras:** 5 distinct physical CMOS sensors (`camera_2`, `camera_3`, `camera_5`, `camera_6`, `camera_8`), each providing disjoint `view_1` (gallery) and `view_2` (questioned evidence) `1920 × 1080` captures of the same university laboratory room.
- **Face / Privacy Policy:** `strict_zero_face` (fixed physical sensor ROI `[32:928, 92:988]` = `896 × 896` excludes the far-right wall calendar portraits; all 10 exported evidence PNGs and representative gallery PNGs were visually inspected and verified free of human faces and PII).

## Sensor Anonymization & Evidence Schedule
Every image was cropped to the identical physical sensor ROI `[32:928, 92:988]` (`896 × 896`), extracted on the pure 8-bit green Bayer channel (`L`-mode monochrome PNG to eliminate any RGB white-balance shortcuts), and stripped of all PNG metadata chunks (`70` lossless PNGs, **`15.90 MiB`** total):

- **Gallery (`12` `view_1` captures per sensor = `60` images):**
  - `sensor_A` ← `camera_2/view_1`
  - `sensor_B` ← `camera_3/view_1`
  - `sensor_C` ← `camera_5/view_1`
  - `sensor_D` ← `camera_6/view_1`
  - `sensor_E` ← `camera_8/view_1`

- **Questioned Evidence (`10` `view_2` captures = `2` per sensor, covering all four clockwise rotations `0°, 90°, 180°, 270°`):**

| Evidence | True Sensor | Source File (`view_2`) | Clockwise Rotation | Oracle PCE (Top-1) | Best Impostor PCE (Top-2) | Dominance Ratio |
|---|---|---|---:|---:|---:|---:|
| `ev_01` | `sensor_C` | `camera_5/view_2/capture_000040.png` | `90°` | `65.5` | `8.6` | `7.7×` |
| `ev_02` | `sensor_A` | `camera_2/view_2/capture_20250206_140028.png` | `180°` | `28.8` | `5.3` | `5.4×` |
| `ev_03` | `sensor_E` | `camera_8/view_2/capture_000000.png` | `270°` | `20.2` | `3.8` | `5.4×` |
| `ev_04` | `sensor_B` | `camera_3/view_2/capture_000040.png` | `0°` | `98.8` | `8.1` | `12.2×` |
| `ev_05` | `sensor_D` | `camera_6/view_2/capture_000033.png` | `180°` | `38.0` | `6.0` | `6.3×` |
| `ev_06` | `sensor_A` | `camera_2/view_2/capture_20250206_135916.png` | `90°` | `28.5` | `9.9` | `2.9×` |
| `ev_07` | `sensor_C` | `camera_5/view_2/capture_000000.png` | `270°` | `34.2` | `2.9` | `11.9×` |
| `ev_08` | `sensor_B` | `camera_3/view_2/capture_000000.png` | `90°` | `37.3` | `2.6` | `14.6×` |
| `ev_09` | `sensor_E` | `camera_8/view_2/capture_000040.png` | `0°` | `15.3` | `2.3` | `6.6×` |
| `ev_10` | `sensor_D` | `camera_6/view_2/capture_000025.png` | `180°` | `22.1` | `3.0` | `7.3×` |

## Anti-Shortcut Verification Summary
- **Reference PRNU Wavelet Oracle:** **10 / 10 exact joint `(sensor_id, rotation_deg)` hits** (`PCE = 15.3..98.8` true vs `2.3..9.9` best impostor across all 20 hypotheses).
- **Intensity-Histogram Nearest-Neighbor Baseline:** fails (`reward = 0`).
- **Low-Frequency Raw-Pixel Cosine Similarity Baseline:** fails (`reward = 0`).
- **0°-Only Rotation-Blind Baseline & Constant/Malformed/Duplicate/Bool Payloads:** all score `reward = 0`.
