# Provenance & Ground-Truth Audit — `bio-stomata-aperture-complex-001`

## Executive Summary
- **Matrix & Source:** `D03` × `II. Hyper-Capacity` × `multi_image` (`0` `D03 × II × multi_image` tasks in `v0.1`); *StomataSeg* (*Sorghum bicolor* `test.json`), Zenodo [`10.5281/zenodo.18216859`](https://doi.org/10.5281/zenodo.18216859), **`CC-BY-4.0`**.
- **Pinned Docker:** `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`).
- **Solvability & GT:** Human polygons (`complex`, `guard cell`, `pore`) on 12 anonymized 5-MP micrographs (`670` unclipped complexes in $[0, W)\times[0, H_{\mathrm{fov}})$, `236` open pores; lossless JPEG `APP0..15`/`COM` stripped, bit-exact RGB). Zero-shared-code 4x Jordan-lattice Estimator #2 reconciles `670/670` & `236/236` (`reward=1`, `0.024x` tol; `±15%` `0` flips; `S_12` swap `2.61x`; raw-pixel pore dip Welch `p=1.5e-64`).
- **Blind Self-Eval:** Airgapped `Gemini Carbon (High)` (`6,851s`, `101` calls, `web_search=0`) scored **`reward=0`** (`1/12` exact [`8.3%`], `27/60` subchecks; `micrograph_01` `5/5`, `10/12` axes).

## 1. Deterministic Cohort Selection & Lossless Sanitization

From the 33 human-annotated 5-MP micrographs in `original_images/test/test.json` (Zenodo `10.5281/zenodo.18216859`), candidates were filtered strictly by objective annotation integrity:
1. Paired compartment completeness (`|N_complex - N_guard| <= 1`) and minimum pairwise complex centroid spacing `>= 40 px` (eliminating duplicate overlapping complex polygons).
2. Minimum `>= 44` unclipped complexes inside the active tissue FOV $[0, W) \times [0, H_{\mathrm{fov}})$ ($H_{\mathrm{fov}} = 1896$ on `2592×1944`, $H_{\mathrm{fov}} = 1997$ on `2560×2048`, immediately above the opaque bottom light-gray footer strip) at `4.0 px` border clearance with `100%` discrete count invariance across `[1.6, 4.8] px` (covering `4.0 px ± 15% = [3.4, 4.6] px`) on both `unclipped_stomata_count` and `open_pore_stomata_count` (sub-10-$\mathrm{px}^2$ stray clicks `< 15 px²` ignored; minimum genuine open pore area is `44.34 px²`).
3. Deterministic 12-micrograph selection: all **8** qualified open-pore micrographs plus the **top-1** highest-density closed-pore control micrograph (`open = 0`) from each of the **4** *Sorghum* genotypes (`R931945-2-2`, `SC237-14E`, `QL12`, `TX7000`), ordered deterministically by ascending raw JPEG SHA-256 into `micrograph_01.jpg`..`micrograph_12.jpg`.
4. All JPEG `APP0..APP15` (`0xFFE0..0xFFEF`) and `COM` (`0xFFFE`) segments were stripped losslessly without touching `DQT`/`DHT`/`SOF0`/`SOS` DCT scan data (`9.60 MiB` total; bit-exact decoded RGB arrays verified in OpenCV and Pillow).

## 2. Asset SHA-256 Manifest

| Asset ID | Upstream `test.json` Filename | Resolution | Raw Zenodo SHA-256 | Sanitized Asset SHA-256 | Uncl / Open |
|---|---|---:|---|---|---:|
| `micrograph_01.jpg` | `SC237-14E_R1_L18_AD_M.jpg` | `2592x1944` | `059ed6ce971a48bdf51f9655616266e4aa0a0e18705978fe2c44d09ecf1c380c` | `d169b932a7f8b4fd1da421480c5408b6313fe79663c341c1655439992508a783` | `54 / 0` |
| `micrograph_02.jpg` | `Tx7000_R2_12_AB_O.jpg` | `2560x2048` | `53023a193f35d6520e601e8be31dd2dc6d49dca9700b8c72cf76aecf2e87515e` | `9bc4a2e2c29b1d8bf89dedbf795105166d7217f086cbd333709ec95b6449a329` | `64 / 54` |
| `micrograph_03.jpg` | `R931945-2-2_R3_6_AB_T.jpg` | `2592x1944` | `53c5dfd88798c4d85545a5fe459a7427016a951f00b1141b501f8633dea39705` | `9fc1f0b2d3b3c91194de1e35d1f7deaf1bc959f71a2910064ed08b99ad60a967` | `55 / 1` |
| `micrograph_04.jpg` | `R931945-2-2_R3_15_AB_C.jpg` | `2560x2048` | `65efde9550f97c52e40a0fce3bca4f9384d0e4ac237259a7dc065482e26cacc0` | `7fa94b68ce37d3fef1c71ea33e255bacd151d87e732cbb605c620e056215a2b1` | `78 / 0` |
| `micrograph_05.jpg` | `SC237-14E_R3_L11_AB_O.jpg` | `2592x1944` | `85e5b599edadd34129a71c447785f611805d35694211dc40c7bbc63f657bd6d6` | `daf958a7b1a83148c9d323ea4c0dacb2ae0324969d56e9e797a011e767b4cde5` | `47 / 43` |
| `micrograph_06.jpg` | `SC237-14E_R2_L11_AB_O.jpg` | `2592x1944` | `864dd6f74c2121f1ec3ec74b3cbafac8e03524149591f084f33f055e2dbe49a4` | `46e935fdb004256e2281bd4fadffffb9ebdebdbc17c3a86e6ed436e460612f61` | `45 / 36` |
| `micrograph_07.jpg` | `SC170-6-8_R3_L11_AB_O.jpg` | `2592x1944` | `b627377d106e4441009542adc0affa5b3b761403ad11b1ba11e64839012aa15f` | `1d1906278b49f95ed1dee9326e81df9375eac4edc8e750b8a61f23dfe8984520` | `53 / 26` |
| `micrograph_08.jpg` | `R931945-2-2_R2_13_AB_C.jpg` | `2560x2048` | `bc5eb9cf1fd9ff5fc77a05acdbbf9b47d10f11f402782c096803880c50682811` | `09d19e9b05578c87476383c71f024ed993dc8fc23fa146800e9a309e3c06dd5e` | `45 / 34` |
| `micrograph_09.jpg` | `R931945-2-2_R2_FL_AD_B.jpg` | `2592x1944` | `c392b2580aee0d4e24430f71878fcc5925ab1d9acf768aa24f1e4a95149ee098` | `ac3c440563b7d0222e0c65630f7d0538de3bef1edae336d9449f8a5f041cc1de` | `57 / 6` |
| `micrograph_10.jpg` | `QL12_R1_FL_AD_T.jpg` | `2592x1944` | `c547ca9cf2bd608cfc89118546e4badc3da9fd9f539766e42047075c2a6b4d1f` | `2f656661721de334ff84c26d4647d7140740c29481c8eaeb9bc1aa1c2ed876cf` | `50 / 0` |
| `micrograph_11.jpg` | `SC237-14E_R3_FL_AB_M.jpg` | `2592x1944` | `f5a068f72c4f77e82da99fc6789ec8050f6bf604735fde08616311f50585c3ee` | `4758a066df0cf933a2979e412b6f70f883a7e1a2cda45469533cdf6f70f1b778` | `78 / 36` |
| `micrograph_12.jpg` | `TX7000_R3_FL_AB_T.jpg` | `2592x1944` | `fb410610621753b994f1145a94fd6779e4c48e15b95184a7303221c2a2b1ff8b` | `99330c3dd8a1e120730bbaa2f406f210a9c0f03de9fbe3569473833f47e431f5` | `44 / 0` |

## 3. Ground-Truth Construction & Tolerances

- **Estimator #1 (Exact Continuous Polygon Geometry):** Computes planar signed shoelace area $A = \frac{1}{2}|\sum (x_k y_{k+1} - x_{k+1} y_k)|$ for `complex area`, `guard cell area`, and `pore area`, plus exact second-moment planar inertia tensor $(I_{xx}, I_{yy}, I_{xy})$ major-axis orientation $\theta_i \in [0^\circ, 180^\circ)$ for each unclipped guard-cell apparatus, aggregated via $2\theta$ axial circular mean ($R_2 = 0.973..0.992$).
- **Grading Tolerances (60 entries across 12 micrographs, all-or-nothing binary reward):**
  - `unclipped_stomata_count`: `±max(3, 0.06 * gt)` inclusive.
  - `open_pore_stomata_count`: `±max(2, 0.08 * gt)` inclusive.
  - `median_guard_to_complex_ratio`: `±0.04` inclusive.
  - `mean_open_pore_to_complex_pct`: `±max(0.45, 0.12 * gt)` inclusive.
  - `dominant_stomatal_axis_deg`: $180^\circ$-periodic wraparound error $\min(|\hat{\theta}-\theta|, 180^\circ - |\hat{\theta}-\theta|) \le 4.5^\circ$ inclusive.

## 4. Independent Second-Estimator, Raw-Pixel & Perturbation Audit

Executed in `vle-pinned-cv413:latest` via `authoring/independent_second_estimator_audit.py`:
- **Estimator #2 (4x Jordan ray-casting subpixel lattice integration + 2D subpixel interior covariance major-axis estimation):** Shares zero code with `solve.sh`; reconciles `670/670` unclipped complexes and `236/236` open pores (`0` count discrepancy, `max_shift <= 0.25x` tolerance, `reward = 1`).
- **Direct Raw-Pixel Optical Verification:** Raw decoded RGB/grayscale pixels verify the sharp tissue-to-footer boundary at $H_{\mathrm{fov}} \in \{1896, 1997\}$, confirm significant central-slit optical reflectance dip on open pores vs. bright refractive closed guard-cell contact seams across all unclipped complexes (Welch $p < 10^{-60}$), and show pure-pixel Sobel structure-tensor slit orientation within `0.7°` median (`1.9°` max) of `dominant_stomatal_axis_deg`.
- **`±15%` Perturbation Stability:** Across `±15%` perturbations of border margins (`[3.4, 4.6] px`), compartment association & pore-area thresholds, subpixel lattice phase (`0.5 ± 15%`), and raster scales `{3x, 4x, 5x}`, discrete counts shift on `0/24` outputs and continuous metrics shift `<= 0.25x` tolerance.
- **Global Mathematical Uniqueness:** All 66 `S_12` transpositions fail with minimum directed swap margin `2.607x` tolerance (`>= 2.5x`); orthogonal $+90^\circ$, chirality $180^\circ-\theta$, and `guard==complex` shortcuts all score `reward = 0`.

## 5. Classical CV Ablation Baselines, Frontier Blind Trial & Verifier Robustness

Executed in `vle-pinned-cv413:latest` via `authoring/ablation_baselines.py` and airgapped Harbor blind evaluation (`authoring/frontier_self_eval.json`, `authoring/frontier_self_eval_trace.json`):
- **Classical CV Baselines:** Zero-image biological prior (`0/12`, `14/60`), Global Otsu + connected components (`0/12`, `11/60`), Adaptive Gaussian + morphological ellipse fitting (`0/12`, `15/60`), and Multi-scale DoG + dark-slit thresholding (`0/12`, `6/60`) all score `reward = 0` (`P_random = 3.53e-65 << 0.05`).
- **Completed Airgapped `Gemini Carbon (High)` Blind Self-Evaluation (`reward = 0`):** Finished cleanly in `6,851 s` (`114.2 min < 120 min`, `165` steps, `101` tool calls: `26` `docker exec` runs + `63` high-res visual crop reads, `web_search=0`), writing schema-valid `/workspace/answer.json` and scoring **`reward = 0` (`1/12` micrographs exact [`8.3%`], `27/60` subchecks)**.
  - *Observed unambiguous spec signal:* Solved `micrograph_01` 100% end-to-end (`5/5` metrics: `uncl=53/54` [`0.31x` tol], `open=0/0`, `G/C=0.4658/0.4802`, `P/C=0.0/0.0`, `axis=86.19°/86.50°` [`0.31°` err]), passed `10/12` `dominant_stomatal_axis_deg` checks (`0.12°–3.11°` err) and `6/12` `open_pore_stomata_count` checks, and hit exact complex count on `micrograph_05` (`47/47`).
  - *Observed vs. Hypothesized failure modes:* As hypothesized for dense multi-compartment grass epidermis, undulating cork-silica bodies and paired pavement cell walls triggered false-positive complex counts (`micrograph_10` `132/50` [`27.33x` tol], `micrograph_12` `94/44` [`16.67x`], `micrograph_09` `106/57` [`14.33x`]) while epicuticular wax/mesophyll clutter caused under-counting on `micrograph_02` (`50/64` [`3.65x`]); narrow open slits were missed on `micrograph_07` (`0/26` [`12.50x`]) & `micrograph_09` (`0/6` [`3.00x`]) while refractive closed guard-cell lips were over-counted as open on `micrograph_06/08/11` (`2.78x–3.82x`) and open lumen area % was underestimated (`micrograph_02/05` `3.28x–3.77x`); and faint lateral subsidiary walls failed `8/12` `G/C` ratios (up to `3.44x` tol on `micrograph_03`).
- **Verifier Robustness:** `tests/evaluate.py` enforces `<= 2 MiB`, `<= 64`-char numeric tokens, `|d.adjusted()| <= 200`, `NaN`/`Inf`/surrogate/duplicate-key/bool/float-as-int rejection (`11/11` `check_verifier_robustness.py`), and exact `Decimal` $0^\circ/180^\circ$ wraparound seam grading.

## 6. Verification Checklist
- **Dataset & License:** Zenodo `10.5281/zenodo.18216859` (*StomataSeg*), `CC-BY-4.0`, `NOTICE` attribution, `strict_zero_face`, lossless JPEG `APP0..APP15`/`COM` stripped (`9.60 MiB`, `0` sidecars).
- **Reproducibility:** Oracle `solve.sh` -> `reward=1`; Estimator #2 -> `reward=1` (`0.0244x` tol, `±15%` `0` flips); 4 CV baselines -> `reward=0`; `check_verifier_robustness.py` `11/11`.
- **Completed Blind Trial:** Airgapped `Gemini Carbon (High)` (`authoring/frontier_self_eval.json`) -> **`reward=0`** (`1/12` exact [`8.3%`], `27/60` subchecks, `micrograph_01` `5/5`, `10/12` axes).
