# Provenance — `geo-planetary-boulder-apron-001`

## Executive Summary
- **Slot & Novelty:** `D05 Civil & Earth Sciences` x `II. Hyper-Capacity` x `multi_image` (`0` planetary boulder-field segmentation / SFD / dispersion tasks in `v0.1` or PRs; `2,378` boulders across `10` panels).
- **Pinned Docker:** `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`).
- **Objective GT:** Hand-mapped QGIS polygons from `BOULDERING` (`CC-BY-4.0`, DOI `10.5281/zenodo.14250874`, Prieur et al. 2024; LROC NAC & HiRISE `Public Domain` + analogs; `10` bit-exact `500x500` PNGs, `1.43 MiB`, `0` sidecars, `strict_zero_face`).
- **Solvability:** `solve.sh` & zero-`cv2` `independent_second_estimator_audit.py` reconcile `2,378/2,378` boulders `1-to-1` (`reward=1`, `<=0.191x` tol vs. GT, `0` flips & `<=0.125x` tol at `+-15%`, min `S_10` swap `2.78x` tol).
- **Eval:** Random `<=8.1e-43`; Otsu/Adaptive/DoG `0/10`. Airgapped `Gemini Carbon (High)` (`2,096s`, `web_search=0`) scored **`reward = 0`** (`0/10` exact; `count 2/10`, `packing 3/10`, `IQR 5/10`, `R 2/10`, `dipole 1/10`).

---

## 1. Authoritative Human-Annotated Source & Permissive Open License

- **Dataset Title:** *BOULDERING — Pre-processed planetary images and boulder labels collected during the BOULDERING Marie Skłodowska-Curie Global Fellowship*
- **Authors:** Nils C. Prieur, Brian Amaro, Emiliano Gonzalez, and Mathieu G. A. Lapôtre (University of Oslo & Stanford University)
- **Primary Zenodo DOI:** `https://doi.org/10.5281/zenodo.14250874`
- **Public Mirror Repository:** `https://huggingface.co/datasets/berkimren/planetary-boulders-yoloseg`
- **License:** **`CC-BY-4.0`** (Creative Commons Attribution 4.0 International; underlying orbital spacecraft strips from NASA/GSFC/ASU Lunar Reconnaissance Orbiter Narrow Angle Camera `LROC NAC` and NASA/JPL/UArizona Mars Reconnaissance Orbiter `MRO HiRISE` are US Government `Public Domain`).
- **100% Manual Human QGIS Ground Truth (`0` CV/SAM Pseudo-Labels):** Individual boulder footprints were manually digitized in QGIS by planetary geomorphologists across Lunar, Martian, and terrestrial analog boulder fields, outlining the physical rock body while excluding detached anti-solar cast shadows, impact micro-craters, flat Martian albedo blotches, and in-situ jointed bedrock slabs.
- **Zero-Face Policy (`strict_zero_face`):** Visually verified `10/10` at `1:1` zoom (overhead planetary orbital and volcanic/glacial regolith terrain only; `0` human faces).

---

## 2. Deterministic Non-Reverse-Filtered Cohort Selection & Pinned Docker Verification

- **Deterministic Selection Rule (`0` reverse-filtering):** From the held-out (`val` + `test`) splits of `BOULDERING`, taking the single highest-annotation-byte tile per distinct orbital strip / field site across all terrestrial planetary-analog sites, complete Mars HiRISE strips (`ESP_028537_2270_RED`, excluding partially labeled `ESP_017355`/`ESP_025650`), and the top 12 Lunar LROC NAC strips (`>= 109,952` label bytes), we retained every panel above the human SFD completeness threshold ($N_{\text{interior}}(A \ge 30\text{ px}^2) \ge 50$ and sub-cutoff rolloff fraction $N_{\text{sub30}} / (N_{\ge 30} + N_{\text{sub30}}) \le 0.16$), yielding exact `10` panels (`6` Lunar LROC NAC, `1` Mars MRO HiRISE, `3` Earth volcanic/glacial analogs; `2,378` graded interior boulders across `59..567` boulders/panel).
- **Lossless PNG Chunk Sanitization (`100%` Bit-Exact Pixels):** Ancillary PNG metadata chunks (`tEXt`, `zTXt`, `iTXt`, `eXIf`, `tIME`, `pHYs`) were stripped directly from the PNG chunk stream (`IHDR`/`IDAT`/`IEND` retained, `1.43 MiB` total), preserving **100% bit-exact decoded `500x500` 8-bit grayscale pixel arrays** in both `Pillow` and `OpenCV`, and deterministically shuffled (`seed = 20260507`) into `site_01.png`..`site_10.png`.
- **Pinned Docker Verification:** `solution/solve.sh`, `authoring/independent_second_estimator_audit.py`, and `authoring/ablation_baselines.py` were executed inside `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`) on both `environment/assets` and `/workspace`.

---

## 3. Solvability Reason (`TASK_DESIGN.md §3.2`)

1. **Information source:** The 10 native `500x500` 8-bit grayscale overhead panels (`/workspace/site_01.png`..`/workspace/site_10.png`, `1.43 MiB`, `0` sidecars) preserve every detached boulder's sunlit slope, rock-body termination, and anti-solar cast-shadow dipole across vacuum-lit Lunar regolith, dusty Martian plains, jointed granitic bedrock with perched glacial erratics, and interlocking volcanic dome clasts.
2. **Extraction & derivation:** Segmenting detached positive-relief boulder footprints $M_k \in \{0,1\}^{500\times 500}$ (excluding detached exterior cast shadows, inverted-dipole micro-craters, flat albedo spots, and jointed bedrock slabs), filtering graded interior boulders (`0` pixels in the `2 px` outer border frame and $A_i \ge 30\text{ px}^2$), integrating interior union packing $\phi = \frac{1}{250000}\sum M_{\text{int}}$, computing equivalent-diameter spread $\operatorname{IQR}(2\sqrt{A_i/\pi})$, evaluating Clark–Evans nearest-neighbor dispersion $R = \bar{r}_{\text{obs}} / (0.5 / \sqrt{N/250000})$, and measuring $7\times 7$-elliptical-collar sunlit-to-shadow contrast $\operatorname{mean}_i[Q_{75}(I[M_i=1]) - Q_{25}(I[C_i])]$ (`BORDER_CONSTANT=0`) uniquely determines all graded fields.
3. **Uniqueness & tolerance:** `authoring/independent_second_estimator_audit.py` (zero-`cv2` pure vector Ramer–Douglas–Peucker + analytic ray-casting + Shoelace/Pick area + Green's-theorem line-integral centroids + Euclidean segment-distance collar) reconciles `2,378/2,378` graded interior boulders `1-to-1` (`max <= 0.191x` tol vs. GT, raw-pixel dipole vs. null Welch $t = 32.65, p = 1.14 \times 10^{-207}$, `0` discrete count or cohort-set flips and `<= 0.125x` max tol shift under `+-15%` perturbation), while every directed $S_{10}$ pairwise swap misses GT by `>= 2.782x` tol (`>= 2.5x`) and all 3 `cohort_summary` set thresholds sit `>= 1.02x..4.36x` tol from the nearest panel.

---

## 4. Raw & Sanitized Asset SHA-256 Inventory (`1.43 MiB` Total)

| Asset | Regime & Upstream Held-Out Tile (`10.5281/zenodo.14250874`) | Raw & Clean `.png` SHA-256 (`100%` Bit-Exact) | QGIS Label `.txt` SHA-256 | `N` / `pack` / `IQR` / `CE_R` / `dipole` |
| :--- | :--- | :--- | :--- | :---: |
| `site_01.png` | `Moon_LROC` `val/M121118602_01471_image` | `114c839564de8f2a7d36ab2dcb6929e541d149e905d8f90d2c2c1303c0d99ddc` | `3fce0c4fe90461054dcfe11c17a286b67270605af67f37ffb656a1bdb49011c0` | `172 / 0.0588 / 4.06 / 0.975 / 58.69` |
| `site_02.png` | `Moon_LROC` `val/M110797848_00850_image` | `0e19180fd1c11b03e70cdc592ed749b2f100b48cd055e4a6e956153c3038e035` | `40458685d9fac7aa42a1d37ec612e669789d1b57c3bae12e49dcf6b026a2afc7` | `225 / 0.0687 / 3.95 / 0.909 / 53.58` |
| `site_03.png` | `Moon_LROC` `val/M186654867_1701_image` | `8410991771cdf0b3f8060590c92d6fb36232ac41fb4e6aa8624b794f9012cf05` | `b43270293f22a723f7c2e540b2346e66062d8b8171de27b212c712e87c5df877` | `246 / 0.0789 / 3.09 / 0.980 / 40.05` |
| `site_04.png` | `Moon_LROC` `val/M139694087LE_1004_image` | `3a3911238d22be64a244ec064c48e813d7d4c4dd9648a190e22ab5f189fdc5ca` | `f6f6a57e2c9b9dda26f38cfdf9ee16036f1e6c71cf18bf174c067e23b157d816` | `338 / 0.1765 / 4.80 / 0.954 / 23.60` |
| `site_05.png` | `Earth_Analog` `val/courtright-reservoir-sept2022-morning_0443_image` | `d4195d716c7adcb228901f2d89a70cc3df0ea44032bd87371bb92ae350626937` | `f176d3b4d3a3f4257c25158389d9f83e6a6ec10b423fbca9f77944922f32c574` | `59 / 0.1314 / 16.09 / 0.757 / 80.51` |
| `site_06.png` | `Earth_Analog` `test/stonegarden_2139_image` | `df546288eebc0de132fc0496421ac3c624c15d5a3e093c08e2c5848827d8af6e` | `cf49a0171f4af652c14beaeb63ea88a34983826b00453bee5905145b1f847fba` | `181 / 0.2334 / 10.80 / 1.032 / 76.54` |
| `site_07.png` | `Moon_LROC` `val/M1221383405_2063_image` | `240fe9bbfc842268f3f19e771606900a32d43900f26128c218569f084290292e` | `452e187637aba4dd4c8304598fbd20b2c81623b6513636d629e6ace727bb6d80` | `218 / 0.0802 / 4.62 / 1.065 / 37.22` |
| `site_08.png` | `Moon_LROC` `val/M152424055_01988_image` | `859d8703122768c511ec2ce78c9f2b31a81a2d503c2d1c33fb99d2b9525fd920` | `b9430a969bc3a4ca2aa7e6716c32db1339c3f8f22b6a1cae7592bd56293c54bc` | `196 / 0.0716 / 4.07 / 0.910 / 43.53` |
| `site_09.png` | `Earth_Analog` `test/southdeadman_2920_image` | `47ca4ebcc4d9559af94229befa55da14bf14a59bdd545dac5e149a471a22e067` | `b5e7c4331bd48805a667e17bf7c5d3b7371706091c9effa9b7a23062c65d563f` | `567 / 0.6207 / 9.79 / 1.200 / 160.54` |
| `site_10.png` | `Mars_HiRISE` `test/ESP_028537_2270_RED_03105_image` | `912643ef6a2fd9bb5e4913e99bcb1393bed8a87a802392b4586dc84ad7016fe9` | `db0fbe443b88b06ea8ecde321996b54f1145dac31b8028649b294745bd1b3c66` | `176 / 0.0835 / 4.29 / 1.098 / 61.30` |

---

## 5. Classical CV Segmentation Ablations (`authoring/ablation_baselines.py`)

Verified inside `vle-pinned-cv413:latest`:
- **Random-guess probability:** `P_discrete_sets = 9.31e-10 << 0.05` (`P_joint <= 1e-44`).
- **Blind Constant, Global Otsu + MorphOpen, Gaussian Adaptive Threshold, and Multi-Scale DoG Blob Detector baselines:** all score `reward = 0` (`0/10` panels pass all metrics; crater-vs-boulder relief inversion, detached vacuum cast shadows, jointed bedrock fractures, and interlocking multi-faceted volcanic clasts collapse classical OpenCV segmenters).
- **Global $S_{10}$ uniqueness:** Every directed pairwise panel swap misses GT by `>= 2.782x` tolerance (`>= 2.5x`).

---

## 6. Frontier Model Self-Evaluation (`Gemini Carbon (High)`)

- **Observed (`authoring/frontier_self_eval.json`, `reward = 0`, `0/10` exact):** Airgapped `Gemini Carbon (High)` (`--network=none`, `web_search=0`, `2,096s`, `114` steps, `30` crop reads + `29` Python runs) used 2D shadow-vector cross-correlation, geodesic growth, and H-maxima watershed (`total=2,562` vs. `2,378`), failing `10/10` panels (`count 2/10` [crater/hummock FPs `site_01`: `306/172`, `site_10`: `298/176`], `packing 3/10` [erased granite erratics `site_05`: `0.0186/0.1314`], `IQR 5/10`, `R 2/10`, `dipole 1/10`, merged clasts `site_09`: `318/567`).
- **Hypothesized:** Relief dipole inversion, bedrock joints, and clast contact defeat CV + VLM budgets.
