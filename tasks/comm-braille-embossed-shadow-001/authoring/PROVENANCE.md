# Data Provenance & Construction Log — `comm-braille-embossed-shadow-001`

## Upstream Source
- **Platform:** HuggingFace Datasets (`BrailleLens/Annotated_braille_page_dataset`)
- **License:** `CC-BY-4.0` (verified in dataset card YAML `license: cc-by-4.0` and `README.md`).
- **Source Files:** `High quality dataset/pg-{1,3,4,7,8,11}.{jpeg,json}` (`960 × 1280` unprinted interpoint embossed Braille pages with LabelMe per-cell 6-dot annotations).
- **Face / Privacy Policy:** `strict_zero_face` (all 6 cropped plates visually inspected; pure unprinted white-on-white embossed paper with zero printed ink text, zero page margins, and zero human imagery).

## Selected Embossed Plates
6 isolated single-line embossed Braille regions from 6 distinct pages were extracted after applying subtle full-page physical skew rotations (`-2.0°` to `+2.1°`) prior to cropping (eliminating rotation border artifacts) and re-encoded as stripped lossless RGB PNGs (`0.10 MiB` total):

| Plate | Source Page & Row | Applied Skew | Dimensions | Active Cells | Raised Dots | Ground-Truth Decoded Text |
|---|---|---:|---|---:|---:|---|
| `plate_01` | `pg-1.jpeg` (row 6) | `-2.0°` | `387 × 102` | 13 | 40 | `there happily.` |
| `plate_02` | `pg-3.jpeg` (row 5) | `+1.8°` | `414 × 102` | 14 | 41 | `tissue papers?"` |
| `plate_03` | `pg-4.jpeg` (row 12) | `-1.6°` | `477 × 86` | 15 | 39 | `^then baby rabbit` |
| `plate_04` | `pg-7.jpeg` (row 8) | `+2.1°` | `384 × 100` | 12 | 38 | `will help you"` |
| `plate_05` | `pg-8.jpeg` (row 2) | `+2.0°` | `368 × 98` | 12 | 38 | `the treetops.` |
| `plate_06` | `pg-11.jpeg` (row 12) | `+1.9°` | `401 × 102` | 13 | 40 | `live together"` |

## Verification & Anti-Shortcut Summary
- **Reference Photometric-Dipole + Skew-Rectified Lattice Oracle:** `6 / 6` exact `cell_count` (79 / 79 cells), `0` max `raised_dot_count` error (236 / 236 dots), and **`0` Levenshtein edits (`CER = 0.0000`)** across all 6 plates.
- **No-Deskew Ablation (`0°` assumed):** fails `6 / 6` plates (`reward = 0`).
- **Reversed-Polarity Dipole Ablation** (matching concave rear interpoint dimples instead of convex front bumps): fails `6 / 6` plates (`reward = 0`).
- **Raw Grayscale Thresholding Ablation** (ignoring grazing-light shadow-dipole physics): fails `6 / 6` plates (`reward = 0`).
