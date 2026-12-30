# Provenance, Solvability & Verification Evidence — `bio-root-crossing-topology-001`

## Executive Summary
- **Matrix & Novelty:** `D03 Life Sciences & Agri-Food` × `II. Hyper-Capacity` × `multi_image` (`0` tasks in `v0.1`; `8` *Arabidopsis* plates, `37` seedlings, `209` branches, `34` crossed/lateral query tips = `136` fields; `P_random = 1.90e-33`).
- **Solvability:** Queried roots in `plate_01.png`–`plate_08.png` show continuous dark tubular contrast (`8–12 px` primary, `5–7 px` lateral). 1D grid-line opening + Hessian/Steger ridge graphs separate 4-way X-crossings from 3-way T/Y junctions, matching RSML GT `34/34` discretely and within `<= 6.21 px` and `<= 6.08 px` (`0.419x` of `±14.5 px` tol; `+1 px` shift invariant).
- **Provenance & Baselines:** SmartRoot `.rsml` tracings (`300 DPI`) from Bouché et al. (*Sci. Rep.* 6:29042, 2016; Zenodo `10.5281/zenodo.50831`, `CC0-1.0`). 0-image = `reward 0` (`0/8` plates, `8/34` queries); naive 2D skeleton = `reward 0` (`0/8` plates, `7/34` queries); airgapped `Gemini Carbon (High)` = `reward 0` (`3/8` plates exact = `37.5%`, `24/34` queries exact = `70.6%`).

---

## 2. Detailed Solvability Reason

Across `/workspace/assets/plate_01.png` .. `plate_08.png` (`37` seedlings, `209` root branches), every queried root filament exhibits continuous dark tubular contrast (`8–12 px` primary taproot diameter, `5–7 px` first-order lateral root diameter) against the lighter agar background from its indexed hypocotyl-root collar anchor (`C1`..`CK` in `/workspace/assets/queries.json`) to its unoccluded distal apex (`Q1`..`QM`, separated by `>= 7.0 px` from neighboring filaments). Suppressing narrow (`< 9 px`) bright plastic Petri-dish grid lines via 1D grayscale morphological opening, discovering unqueried deep primary taproot apices (`y - y_collar >= 240 px`) directly from image ridge terminals, and solving a curvature-regularized directed centerline graph search with opposite-side continuation probing resolves 4-way root-over-root X-crossings (primary-over-primary, lateral-over-primary, and intra-seedling loops) from genuine 3-way T/Y lateral branching junctions (`branching_order = 1` vs. `0`), uniquely recovering `collar_id`, `branching_order`, `insertion_depth_px`, and continuous Euclidean centerline `collar_to_tip_px`. Across all `34` queried tips (`68` continuous lengths, `136` coupled fields), two independent pure-image estimators—`solution/solve_topology.py` (Sobel-Hessian directional NMS + Gaussian polyline smoothing) and `authoring/independent_estimator.py` (Steger analytical subpixel Taylor zero-crossing + quadratic Savitzky-Golay curve integration)—match SmartRoot RSML ground truth `34 / 34` (`100%`) discretely and within `<= 6.21 px` and `<= 6.08 px` (`<= 0.4193x` of the `+/-14.5 px` = `1.23 mm` at `300 DPI` tolerance), remaining `100%` invariant (`0` discrete swaps, `max_err = 6.08–6.21 px`) under `+1 px` image shift perturbation.

---

## 3. Ground Truth & Upstream Media Provenance (`CC0-1.0`)

- **Upstream Archive:** Zenodo Record `50831` — *Root phenotyping data* (`https://doi.org/10.5281/zenodo.50831`, `https://zenodo.org/records/50831`)
- **Publication:** Bouché F, D'Aloia M, Tocquin P, Lobet G, Detry N, Périlleux C (2016), *"Integrating roots into a whole plant network of flowering time genes in Arabidopsis thaliana,"* *Scientific Reports*, 6, 29042.
- **License:** Creative Commons Zero v1.0 Universal (`CC0-1.0`).
- **Capture & Ground-Truth Protocol:** Agar Petri dishes photographed with a Canon EOS 1100D + Canon EF 50mm f/1.8 lens (`02-processed_images.zip`) and traced by plant physiologists in SmartRoot (Lobet et al., 2011) into paired `.rsml` hierarchical polyline trees (`300 DPI` / `118.1102 px/cm` in `root_architecture_data.csv`).
- **Sanitization & Coordinate Sync:** Each asset `plate_01.png` .. `plate_08.png` is an exact `1:1` unscaled rectangular crop `[x0, y0, w, h]` isolating a contiguous SmartRoot-traced seedling cohort (`0` partially clipped polylines, `0` untraced edge seedlings, `0` marker ink/stamps), saved as a fresh 8-bit grayscale PNG (`IHDR`/`IDAT`/`IEND` only, `0` EXIF/XMP/tEXt chunks) with all RSML `(x, y)` coordinates translated by `(-x0, -y0)`.

### Upstream Auxiliary Files
- `readme.md` — SHA-256: `7f29e657301472292c6125e9ad591fb833ddb8b79b5dceb629e295828e684862`
- `root_architecture_data.csv` — SHA-256: `4eccc18960416fec7c6ee3c33bdf4177ad14265492b381c6b097c24920edf177`

### Byte-Exact Asset & Upstream Archive SHA-256 Table

| Sanitized Asset | Sanitized SHA-256 | Crop `[x0, y0, w, h]` | Upstream TIF (`02-processed_images.zip`) | Upstream TIF SHA-256 | Paired Upstream RSML | Upstream RSML SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `environment/assets/plate_01.png` | `397f285358d03145eee911ccbb453bd726d02cd32664e76ec0b12d976793d14b` | `[108, 45, 796, 750]` | `02-processed_images/2015_02_12_N554451-3.tif` | `91b0041feb26a7700cceba2b1acb9dcd8ad9c1bdb519c8c095f4d787e4262ee4` | `02-processed_images/2015_02_12_N554451-3.rsml` | `5e53839bfe83ab3690e9bdeaee428b513681d39f71510b6ea534d34d760a1977` |
| `environment/assets/plate_02.png` | `2c3a9f2ca9ddc930184ebdbd082a3e5f03b699b26f041381b2383605dfde0a92` | `[200, 225, 746, 670]` | `02-processed_images/2015_02_12_Nipt357-1.tif` | `b12695e15cf845dcafa48a1e7df8d9faf1ad54d4edc90229b982721442525e70` | `02-processed_images/2015_02_12_Nipt357-1.rsml` | `ef6c84b60b055c0ae1b910859170345c8e97b61a181c3eb33583a0ae5a5d2335` |
| `environment/assets/plate_03.png` | `de2c86f54472ce0b6f176b05130d36674cbb36baad4f62e31da94758e6d30e4e` | `[55, 210, 235, 645]` | `02-processed_images/2015_02_12_N686901-1.tif` | `6a12e6554dbdd47a2368448fcc67d52606f9dc3cd193c8f207bd06e3c5c51adc` | `02-processed_images/2015_02_12_N686901-1.rsml` | `7c1dcaaac5967a324ad0519a9788830f9eb63edc83f33d659c2ab2b5cf4350b8` |
| `environment/assets/plate_04.png` | `28768d38f8a148fb8315dc12b7779e3a45f1f2a1246ac9ecc3891a2ee637a732` | `[70, 55, 650, 660]` | `02-processed_images/2015_02_12-WT_N656888-1.tif` | `b0d5fe71373a05e525fa084e804faf038d03c893b5648c7a7e07eb5de88a47a4` | `02-processed_images/2015_02_12-WT_N656888-1.rsml` | `4be4ffa8d05041a58398967aaebc403287655d701850b18461617ae19323d707` |
| `environment/assets/plate_05.png` | `79215a6f7c42862022827b8e334a3bd83138eb780c839c6396a6b618b85e7c88` | `[312, 60, 236, 710]` | `02-processed_images/2015_02_12-WT_N661168-3.tif` | `023eaed5f4c8ea0072168dd2d383ba45e7d4e67e4a06b2d1a4522376066c1685` | `02-processed_images/2015_02_12-WT_N661168-3.rsml` | `722271d2afc3f4a2bec854873dd28c977c9b195458e833e27a4de05d9314f674` |
| `environment/assets/plate_06.png` | `5f94e7632ca3953e0c3e791998e55dd706653a6c249a3760ac6584f4b9c12d9f` | `[42, 35, 794, 720]` | `02-processed_images/2015_02_12-WT_N6223-2.tif` | `b3cd23808709e8777660858515cb1b14db70fd2cfa637f9287944c7e7288ad27` | `02-processed_images/2015_02_12-WT_N6223-2.rsml` | `dbc3560a71225585e67d47014f5f831d000207cd7b585c480091f0b6eb8af509` |
| `environment/assets/plate_07.png` | `d208b0de00c681967aba92b2a830dbb1fb495b3be01dac9b9755e5abb35f5d52` | `[105, 115, 735, 660]` | `02-processed_images/2015_02_12_Nipt33-3.tif` | `8c583d782691217b67b9ad9dd53f560b4538b4185f0f26800f8a6b383b324fdb` | `02-processed_images/2015_02_12_Nipt33-3.rsml` | `7929b14bd786ab2a081c93279e25b59187b41fde59f0f797bdb52762765e2fe2` |
| `environment/assets/plate_08.png` | `2b1034cf3b89d4b4a66d321ee1eed98072db751861c99e9471bc1b1e7920695d` | `[135, 165, 795, 655]` | `02-processed_images/2015_02_12_N661576-2.tif` | `dfc952b8bea701b519eb457826867b97fe8f3339333a3d1b0464426c6c1ea624` | `02-processed_images/2015_02_12_N661576-2.rsml` | `69c489baac214e1ce269e623b60693ff5bd79d15e6c2fba8257a359ec5c80f88` |
| `environment/assets/queries.json` | `817f577ac59e8a61de4e0fe1e82d71d94524d567fc67b715770b53c04ed56b60` | `N/A` | Collar & query tip coordinates translated by `[-x0, -y0]` | `N/A` | `N/A` | `N/A` |

---

## 4. Ablation Baselines & Independent Second Estimator Verification (`vle-pinned-cv413:latest`)

- **Pinned Solver Environment:** `python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`.
- **Analytic Discrete Random-Guess Upper Bound:** `1.902e-33` (`<< 1e-20`).
- **Blind Text-Only Heuristic Baseline (`0` images read):** `reward = 0` (`0 / 8` plates exact, `8 / 34` = `23.5%` queries matched).
- **Naive Classical-CV 2D Binary Skeletonization + Dijkstra Baseline:** `reward = 0` (`0 / 8` plates exact, `7 / 34` = `20.6%` queries matched).
- **Independent 2nd Estimator (`authoring/independent_estimator.py`, Steger Subpixel Taylor + Savitzky-Golay):** `34 / 34` (`100%`) discrete match, `max |estimator_2 - gt| = 6.08 px <= 0.4193 * 14.5 px` (`<= 0.45 * tolerance`), `+1 px` shift perturbation `0` swaps (`max_err = 6.08 px`).

---

## 5. Airgapped Frontier Blind Self-Evaluation (`Gemini Carbon (High)`)

- **Model:** `Gemini Carbon (High)` (`gemini-4-carbon-high`)
- **Container & Isolation:** `blind-pr424` (`vle-pinned-cv413:latest`, `--network=none`, `Mounts = []`, containing strictly `/workspace/instruction.md` and `/workspace/assets/{plate_01.png..plate_08.png, queries.json}`; `web_search = 0`, zero host task/GT/solution exposure).
- **Artifacts Committed:** `authoring/frontier_self_eval.json` and PII-scrubbed `authoring/frontier_self_eval_trace.json` (`85` transcript steps).

### Observed Run Behavior & Anti-Stacking Breakdown (`TASK_DESIGN.md §§2.2–2.3`)
- **Execution Telemetry:** `1117.0 s` wall time across `20` planner turns and `63` tool calls (`15` `run_command` executions building iterative OpenCV/SciPy ridge-graph solvers inside `/tmp`, `48` `read_file` visual inspections of raw plates and self-rendered diagnostic overlays).
- **Verifier Outcome:** Wrote schema-valid UTF-8 `/workspace/answer.json` (`valid_format = true`) scoring **`reward = 0`**.
- **Per-Plate & Per-Query Accuracy Disclosure:**
  - **Plates Exact (`100%` of queries on plate valid):** **`3 / 8` plates (`37.5%`)** — `plate_05` (`2/2`), `plate_07` (`6/6`), and `plate_08` (`4/4`) passed `100%`, confirming unambiguous prompt and geometric solvability, while **5 / 8 plates failed**: `plate_01` (`2/5`), `plate_02` (`2/4`), `plate_03` (`2/4`), `plate_04` (`3/4`), and `plate_06` (`3/5`).
  - **Queries Exact (all 4 coupled fields within `±14.5 px`):** **`24 / 34` queries (`70.59%`)** — `31 / 34` `collar_id` (`91.2%`), `32 / 34` `branching_order` (`94.1%`), `30 / 34` `insertion_depth_px` (`88.2%`), and `27 / 34` `collar_to_tip_px` (`79.4%`).
- **Representative Failure Modes Across the 5 Failed Plates:**
  1. **Bright Petri-Dish Grid Line + Lateral Bridge (`plate_01.Q2` & `Q5`):** Bright vertical dish grid line (`x ~ 710`) severed `C6`'s right primary taproot, causing `C5 -> C6` inter-seedling `collar_id` swaps (`171.01 px` and `185.27 px` errors).
  2. **Unanchored Primary Taproot Discovery in 43-Root Entangled Cohort (`plate_02.Q4`):** Without unqueried primary apices pre-listed in `query_tips`, `C1`'s primary taproot (`order = 0`) was misclassified as a lateral branch (`order = 1, insertion_depth_px = 275.03 px`).
  3. **Primary-over-Primary & Lateral-over-Primary 4-Way X-Crossings (`plate_03.Q3` & `Q4`):** Swapped `C2 -> C1` across the distal `C1 x C2` primary X-crossing on `Q3` (`25.17 px`) and docked prematurely at a lower crossing on `Q4` (`18.85 px` insertion error).
  4. **Intra-Seedling Closed-Loop Detours & Premature Docking (`plate_04.Q1`, `plate_06.Q2` & `Q5`):** Over-integrated across `C5`'s 8-crossing lateral bundle on `plate_04.Q1` (`215.08 px` error) and docked `22.35 px` below `C6`'s true upper T/Y insertion across an intra-seedling loop on `plate_06.Q2`.
