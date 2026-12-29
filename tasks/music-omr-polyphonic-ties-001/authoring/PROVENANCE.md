# Provenance — `music-omr-polyphonic-ties-001`

## Executive Summary
- **Slot & Novelty:** `D09 Music & Acoustics` x `II. Hyper-Capacity` x `multi_image` (`0` multi-image/OMR tasks in `v0.1`; all 12 `v0.1` `music-*` tasks are `III. Super-Decoding` videos).
- **Pinned Docker:** `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`).
- **Objective GT:** `MUSCIMA++ v2.0` (`hdl:11372/LRT-2372`) + aligned `CVC-MUSCIMA` 8-bit scans (`CC-BY-NC-SA-4.0`, `10` scores x `10` writers, `1,720` notes, `79` tied chains, `49` carry-overs, `149` chords, `0` sidecars).
- **Solvability:** Native `8.17 MiB` PNGs (`3458x1598..3489x2528`) preserve clefs (`G/F/C`), key/clef changes, barlines, ties vs. `157` slurs, and rhythm (`24` ticks/quarter). Zero-shared-code second estimator reconciles `10/10` `1-to-1` (`0` shifts at `+-15%`; slur conflation adds `+47` false chains `>>2.5x` tol).
- **Eval:** Random `<=1.9e-191`, Otsu/Adaptive `0/10`. Airgapped `Gemini Carbon (High)` completed with `reward = 0` (`2/10` exact, `58/79` chains, `6,896s`, `web_search=0`).

---

## 1. Source Datasets & Open Redistributable License

1. **Human Music Notation Graph Annotations (`MUSCIMA++ v2.0`):**
   - **Title:** *MUSCIMA++: A Dataset of Handwritten Music Notation for Symbol Detection and Music Notation Graph Reconstruction* (Version 2.0)
   - **Authors:** Jan Hajič jr., Pavel Pecina (ÚFAL, Charles University, Prague), and Alexander Pacha (TU Wien / OMR-Research)
   - **Persistent Handle & Archive:** LINDAT/CLARIAH-CZ `http://hdl.handle.net/11372/LRT-2372`; official v2.0 archive `MUSCIMA-pp_v2.0.zip` (`https://github.com/OMR-Research/muscima-pp/releases/download/v2.0/MUSCIMA-pp_v2.0.zip`, `11,080,517` bytes, SHA-256 `ae759b01f5b76074a0deceb60e7d7d6443845466988022bfd5258a94c45b1b26`).
   - **License:** Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (`CC-BY-NC-SA-4.0`).
2. **Aligned 8-Bit Grayscale Handwritten Manuscript Scans (`CVC-MUSCIMA`):**
   - **Title:** *CVC-MUSCIMA Database of Handwritten Music Score Images* (`CVCMUSCIMA_MCA.zip` grayscale aligned subset, `1,768,594,089` bytes)
   - **Authors:** Alicia Fornés, Anjan Dutta, Albert Gordo, and Josep Lladós (Computer Vision Center, Universitat Autònoma de Barcelona), aligned 1:1 with `MUSCIMA++` by Alexander Pacha.
   - **License:** `CC-BY-NC-SA-4.0`.

---

## 2. Deterministic Rule-Based Cohort Selection & Ground Truth (`TASK_DESIGN.md §3.1`)

- **Zero Sample Reverse-Filtering:** Across all 20 compositions (`N-01`..`N-20`) in `MUSCIMA++ v2.0`, graph-clean copies (`0` malformed tie/staff links and `0` horizontal U-stem beam merges `dx > 45 px`) matching the composition's 7-writer notehead median (`+-3`) were ranked across compositions with `>= 2` consensus tied chains by `(multi_staff_or_chordal_polyphony, median_tied_chains, median_shared_stem_chords, median_noteheads)`, selecting **10 distinct musical compositions copied by 10 distinct human writers** (`70` staves, `1,720` non-grace noteheads, `79` tied pitch-duration chains up to `5` tied notes & `4` crossed barlines, `49` in-measure accidental carry-over notes, `149` shared-stem chords, and `157` legato slurs).
- **Pinned Docker Verification (`Rule #10`):** `solution/solve.sh`, `authoring/independent_second_estimator_audit.py` (tested with both `--assets-dir` on `environment/assets` and `--workspace`), and `authoring/ablation_baselines.py` were all executed inside `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`).

---

## 3. Solvability Reason (`TASK_DESIGN.md §3.2`)

1. **Information source:** The 10 native-resolution lossless 8-bit grayscale scans (`/workspace/score_01.png`..`/workspace/score_10.png`, `3458x1598` to `3489x2528` px, `8.17 MiB` total, zero auxiliary sidecar files) preserve full staff lines, printed clefs (`G-clef`, `F-clef`, Alto `C-clef` on line 3, Tenor `C-clef` on line 2 from top, including mid-staff clef changes), key signatures (up to `4` flats / `2` sharps, including mid-staff key changes), inline accidentals, barlines, vertical chord stems, beams/flags/dots/tuplets, and curved ties vs. phrasing slurs.
2. **Extraction & derivation:** Tracking each staff's active clef and key signature left-to-right, mapping every non-grace notehead's vertical position relative to the 5 local staff lines (and leger lines), applying octave-specific inline accidentals across subsequent same-line/space notes within the same measure while resetting inline accidentals at every barline, chaining consecutive same-pitch tied noteheads (excluding multi-pitch slurs) while summing exact integer durations at `24` ticks per quarter-note beat, and counting single vertical stems bearing `>= 2` vertically stacked non-grace noteheads (`max_dx <= 45 px`) uniquely recovers all graded outputs.
3. **Uniqueness & tolerance:** `authoring/independent_second_estimator_audit.py` (using flanking horizontal-median grayscale staff-line subtraction + subpixel ink centroids + piecewise-linear staff curves + Disjoint-Set Union-Find, sharing zero extraction code with the primary MuNG graph transducer) reconciles `79/79` tied chains, `49/49` accidental carry-overs, and `149/149` chord stems `1-to-1` (`0` discrete changes across `+-15%` hyperparameter perturbations), while the `+-1` chord-count tolerance absorbs borderline double-stem pen touches and 2-note slur-vs-tie conflation induces `+47` false chains (`>> 2.5x` tolerance).

---

## 4. Raw & Sanitized Asset SHA-256 Inventory (`8.17 MiB` Total)

All 10 images were stripped of all embedded EXIF/XMP/PNG text chunks at native 1:1 pixel coordinates and randomly shuffled (`seed = 20261229`):

| Asset | Source Document (`Writer / Score`) | Grayscale Archive Path | Raw Grayscale PNG SHA-256 | `MUSCIMA++ v2.0` XML SHA-256 | Sanitized PNG SHA-256 | Resolution | Staves / Notes | Chains / Carry / Chords |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `score_01.png` | `CVC-MUSCIMA_W-28_N-08_D-ideal` | `.../grayscale/w-28/p008.png` | `93be4b9fba8b6e04b6c37fa51cb91df0fda4401a5fc874d56d187a7eac20dd65` | `23f1c73e23aecfb71e4456badc3562136c39cbb8ffbdbd1a034fdddaf8493ce6` | `96588d46b29fbb9c80ffff1f6fb279e1cf572ef6eb575716b721044b4ec988c0` | `3483x1690` | `6 / 171` | `8 / 0 / 1` |
| `score_02.png` | `CVC-MUSCIMA_W-35_N-05_D-ideal` | `.../grayscale/w-35/p005.png` | `c9ea85784518fe89bff22970039048c78ad912d21ae83f03e8655f27e431ef64` | `29fe60ae12e346a52cf4c0612c95bc017afd150ef72209c259102443fce50e85` | `a7851bc389cce513012cd4bc14a1d22424f03ef0ed5f028bcdc13c2205b712f5` | `3458x1941` | `7 / 160` | `4 / 5 / 0` |
| `score_03.png` | `CVC-MUSCIMA_W-18_N-20_D-ideal` | `.../grayscale/w-18/p020.png` | `3979a6f89a4945bfa10a7544df5e5d488660741a12a9223cccbb4e44bde3f4f5` | `2b7bf06d01b8190a31005485b0da68f2a8d80e61c0d617ba2d568d787280dfb8` | `50652b80dd35ae3f6fad3c5cc267136e4ef5a767152dffb119b343c48b761ae3` | `3479x2262` | `8 / 274` | `3 / 9 / 51` |
| `score_04.png` | `CVC-MUSCIMA_W-04_N-12_D-ideal` | `.../grayscale/w-04/p012.png` | `3b00c32cde67008a1abbd9f7471a4f34e0ffb5b5f141ff07f56b1cd6c537bacf` | `e24335701a21788fd813a498a0d71bd065548e1834f9db72767d6c8554063cc1` | `0561e0e99bc606d8527cc3dc669d3d9d9850ff7802fb2eb3fdf7ab38a589aaf2` | `3489x2293` | `8 / 188` | `18 / 2 / 0` |
| `score_05.png` | `CVC-MUSCIMA_W-12_N-19_D-ideal` | `.../grayscale/w-12/p019.png` | `59fb04e7d5fa07fdf6cfde38ea1277a4c9cd0f6de43b3a8322a6c8c524761ec6` | `d0f143bf206a4a1b6dfe40d4640dfddf4d4b4fab0509b5c2b2400486ecb779e8` | `6d7d9a4b1963bb3fec6ac40590d33edf9a29388c6e3ee4e3a49653c0301e227b` | `3487x1710` | `6 / 134` | `13 / 1 / 22` |
| `score_06.png` | `CVC-MUSCIMA_W-16_N-17_D-ideal` | `.../grayscale/w-16/p017.png` | `2683d459a465b2ac0d1cda81c046102ba579042e96a09607a88b233043b2625e` | `69dbda7c2d24862d1ee7a7ce2c1c5d2ba8ae7295b09e8675b040ff743ce8ffc9` | `c3ab605bc1813073f9aa6d8f6ee65891360d2542ba615d2f9ca513d91844ee09` | `3483x2502` | `9 / 189` | `2 / 0 / 38` |
| `score_07.png` | `CVC-MUSCIMA_W-31_N-01_D-ideal` | `.../grayscale/w-31/p001.png` | `96db8ca7479af4b07b64aeb1cd48094334a25a49f930f6cbddb1811e7650df02` | `97a83218a58953dc000741f9a12ba01d7010c6094c65342ddd3902152e960820` | `f583aa2ca3cf7973e302cdb3c6d1e41dc7ceb24618ba36707048b66512a1da8a` | `3476x1598` | `5 / 157` | `3 / 14 / 0` |
| `score_08.png` | `CVC-MUSCIMA_W-24_N-18_D-ideal` | `.../grayscale/w-24/p018.png` | `dcb2ff5de80d8a11cabeb28926b308a8a8b7b0c91bea592cf903ed99dde3cf59` | `a9dae2c08aabe43d2e0c9521c0a83ab9eee19d72a30275d5d29babf713c54a17` | `f66302fe4fde679106f986b34e45c7314e0e630584c2b8e94ced11b218601e5a` | `3487x2528` | `9 / 188` | `12 / 2 / 37` |
| `score_09.png` | `CVC-MUSCIMA_W-50_N-04_D-ideal` | `.../grayscale/w-50/p004.png` | `033d48864e5993e9b6e5d7095f29a2c00d3a18af92b496ab107909c436e8478f` | `07f91cd4445e5fef2e600f4600c4949e7c7a6730040350a50a56fd659198ec63` | `fa31a69dd77ce291238f03515bc3bd308eb33c21a48490806641e164520ab9cd` | `3458x1796` | `6 / 152` | `7 / 15 / 0` |
| `score_10.png` | `CVC-MUSCIMA_W-09_N-06_D-ideal` | `.../grayscale/w-09/p006.png` | `94137fa5caf285e51a3b1eb5cdd6c651ea0329d08094a916685b9bf7938646f0` | `52a692f3bde600a10d3d3b32c5b8bb4671792ddc52b9d972bac609d5482f3c96` | `c2ec54aee6cef4ed5cab46956ae71e00673583c17b2be652bb54c64cf33f2977` | `3485x1784` | `6 / 107` | `9 / 1 / 0` |

---

## 5. Classical CV & Anti-Shortcut Ablation Summary (`authoring/ablation_baselines.py`)

Verified inside `vle-pinned-cv413:latest`:
- **Discrete random-guess probability:** `P_random <= 1.89e-191 << 0.05`.
- **Zero non-image sidecars:** `environment/assets/` contains exclusively `score_01.png`..`score_10.png`.
- **Blind 0-image & Classical CV Baselines A/B (Otsu + staff opening; Adaptive Gaussian + morphology):** `reward = 0` (`0/10` scores exact).
- **Exact Decimal boundaries:** `+1`/`-1` chord counts pass (`reward = 1`); `+2` chord count, `1.0` float token, `+-1` tick error, or `1` missed carry-over score `reward = 0`.

## 6. Frontier Model Self-Evaluation (`authoring/frontier_self_eval.json`)
- **Observed:** Airgapped `Gemini Carbon (High)` (`vle-pinned-cv413:latest`, `--network=none`, `web_search=0`) ran `6,896s` (`165` steps, `35` Python runs + `76` crop reads), wrote valid JSON, and scored `reward = 0` (`2/10` exact: `score_02/06`; `10/10` chords ok, `7/10` carry-overs exact, `58/79` chains). Errors: 1-step pitch drift (`score_01/04/09`), 2-note slur-vs-tie conflation (`+4` false `score_05`, `+3` `score_10`), mid-staff `Bass/Tenor-C/Alto-C` carry-overs (`score_07`), and missed dots (`score_08/04`).
- **Hypothesized:** Curved staves, voice-crossing slur/tie arcs, and movable `C`-clef measure resets defeat VLM + heuristic OMR across `1,720` noteheads.
