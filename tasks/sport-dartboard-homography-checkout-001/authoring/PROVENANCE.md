# Provenance & Asset Audit — `sport-dartboard-homography-checkout-001`

## Source Dataset
- **Dataset:** DartScribe (`geforcefan/dartscribe`)
- **Platform:** Hugging Face Datasets (`https://huggingface.co/datasets/geforcefan/dartscribe`)
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`)
- **Physical Capture:** Real 3-camera oblique vision rig recording steel-tip darts embedded in standard WDF bristle dartboards (`double_outer_diameter = 340.0 mm`, `treble_outer_diameter = 214.0 mm`, `bull_outer_diameter = 34.0 mm`, `bull_inner_diameter = 14.0 mm`) with sub-pixel board wire-crossing calibration and verified throw coordinates.

## Selected Visits & Anonymized Mapping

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

## Privacy, Metadata Hygiene & Anti-Shortcut Audit
- **Face & PII Check (`strict_zero_face`):** Exported dartboard photographs across all 3 physical board rigs were visually audited via image inspection; zero human faces, body parts, or personally identifiable text appear in any frame.
- **Metadata Stripping:** Every exported RGB JPEG (`48` files, `1280x720`, total `6.67 MiB`) was rebuilt from raw pixel buffers via Pillow without EXIF, ICC, or comment chunks, and original session UUIDs/timestamps were replaced by non-trivially shuffled IDs `visit_01`..`visit_08`.
- **Order-Independent Adjudication Well-Posedness:** Because only the empty reference board (`throw-0`) and the final 3-dart board (`throw-3`) are provided in `/workspace` (preserving simultaneous 3-dart flight-over-needle cluster interference), individual dart throwing order is unobservable. `instruction.md` therefore explicitly defines a simplified, order-independent 3-dart Double-Out variant determined solely by `starting_remaining` and the unordered multiset of 3 embedded darts (`rem == 0` with at least one double in `{"D1".."D20", "DB"}` yields `"valid_checkout"`).
- **Reproducible Parallax & Multi-View Ablations (`authoring/ablation_baselines.py`):**
  - Single-camera foreground connected-component centroid + 5-point homography (`cam0` / `cam1` / `cam2` individually): `5/24`, `5/24`, and `5/24` darts (`0/8` visits, `reward = 0`), failing due to 120–160 mm 3D shaft/flight parallax.
  - Single-camera board-plane warped foreground blob peaks (`cam0` / `cam1` / `cam2`): `5/24`, `5/24`, and `1/24` darts (`0/8` visits, `reward = 0`).
  - Single-camera even *with* directional needle-terminus filtering (`cam0` / `cam1` / `cam2`, no multi-view consensus): `9/24`, `10/24`, and `2/24` darts (`<= 1/8` visits, `reward = 0`).
  - 3-camera `z = 0` plane-sweep minimum consensus *without* directional needle-terminus filtering: `21/24` darts (`6/8` visits, `reward = 0`).
  - Full 3-camera `z = 0` plane-sweep consensus + directional needle-terminus filter (`solution/solve.sh`): `24/24` darts (`8/8` visits, `reward = 1`).
