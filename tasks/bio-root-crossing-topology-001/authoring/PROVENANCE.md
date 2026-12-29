# Provenance, Solvability & Verification Evidence — `bio-root-crossing-topology-001`

## 1. Executive Summary (`TASK_DESIGN.md §§1–4`)
- **Matrix & Novelty:** `D03 Life Sciences & Agri-Food` × `II. Hyper-Capacity` × `multi_image` (`0` tasks in `D03 × II × multi_image` in `v0.1`; contrasts with static insect crops `bio-bioscan-cryptic-001` and 6-cell video `bio-cell-tracking-001` via 2D root crossing topology and geodesic lineage across `8` *Arabidopsis* plates, `44` seedlings, `225` branches, `58` query tips).
- **Solvability Reason:** In `plate_01.png`–`plate_08.png`, every queried root shows continuous dark tubular contrast (`8–12 px` primary, `5–7 px` lateral) from its collar (`C1`–`CK`) to its apex (`Q1`–`QM`). Multi-scale Hessian/Steger centerline extraction + curvature-regularized directed graph search separates 4-way X-crossings (near-zero turning on both roots) from 3-way T/Y lateral junctions (`branching_order = 1` vs. `0`), uniquely recovering `collar_id`, `branching_order`, `insertion_depth_px`, and `collar_to_tip_px` (alternative junctions differ by `>= 51.0 px >= 2.55x` the `±20.0 px` tolerance; two independent estimators match RSML GT `58/58` discretely and within `<= 6.78 px <= 0.339x` tolerance).
- **Objective GT & Baselines:** Published SmartRoot `.rsml` physiologist tracings (`300 DPI`) from Bouché et al. (*Sci. Rep.* 6:29042, 2016; Zenodo `10.5281/zenodo.50831`, `CC0-1.0`), `1:1` unscaled crops translating RSML by `(-x0, -y0)`. Blind text-only (`0` images) = `reward 0` (`26/58`); airgapped `Gemini Carbon (High)` (`web_search = 0`) = `reward 0` (`57/58`, `plate_01.Q1` X-crossing swap `67.18 px = 3.36x` tol).

---

## 2. Detailed Solvability Reason

Across `/workspace/assets/plate_01.png` .. `plate_08.png`, every queried root filament exhibits continuous dark tubular contrast (`8–12 px` primary taproot diameter, `5–7 px` first-order lateral root diameter) against the lighter agar background from its indexed hypocotyl-root collar anchor (`C1`..`CK` in `/workspace/assets/queries.json`) to its unoccluded distal apex (`Q1`..`QM`). Extracting multi-scale dark tubular centerlines (e.g., via Hessian ridge enhancement or Steger analytical subpixel valley crests) and solving a curvature-regularized directed graph search resolves 4-way root-over-root X-crossings—where both intersecting filaments continue smoothly along near-zero turning angles—from genuine 3-way T/Y lateral branching junctions where a child lateral root terminates at a continuous parent primary taproot wall (`branching_order = 1` vs. `0` for the primary taproot apex), uniquely recovering parent `collar_id`, `branching_order`, `insertion_depth_px`, and smoothed Euclidean centerline `collar_to_tip_px`. Global uniqueness is guaranteed because every queried tip is separated by `>= 7.0 px` from neighboring filaments at its apex and every alternative topological docking junction on the same collar differs by `>= 51.0 px` (`>= 2.55x` the `+/-20.0 px` tolerance) or changes discrete `(collar_id, branching_order)`. Across all 58 queried tips (116 continuous lengths), two independent image-only estimators (Sobel-Hessian directional NMS + Gaussian polyline smoothing vs. Steger analytical subpixel Taylor zero-crossing + Savitzky-Golay polynomial smoothing) match expert SmartRoot RSML ground truth identically on `100%` of discrete labels and within `<= 6.39 px` and `<= 6.78 px` (`<= 0.339x` tolerance), well inside the `+/-20.0 px` (`1.69 mm` at `300 DPI`) pass threshold while naive 2D binary skeletonization fails on `47 / 58` queries (`reward = 0`).

---

## 3. Ground Truth & Upstream Media Provenance (`CC0-1.0`)

- **Upstream Archive:** Zenodo Record `50831` — *Root phenotyping data* (`https://doi.org/10.5281/zenodo.50831`, `https://zenodo.org/records/50831`)
- **Publication:** Bouché F, D'Aloia M, Tocquin P, Lobet G, Detry N, Périlleux C (2016), *"Integrating roots into a whole plant network of flowering time genes in Arabidopsis thaliana,"* *Scientific Reports*, 6, 29042.
- **License:** Creative Commons Zero v1.0 Universal (`CC0-1.0`).
- **Capture & Ground-Truth Protocol:** Agar Petri dishes photographed with a Canon EOS 1100D + Canon EF 50mm f/1.8 lens, contrast-standardized in ImageJ (`02-processed_images.zip`), and traced by plant physiologists in SmartRoot (Lobet et al., 2011) into paired Root System Markup Language (`.rsml`) hierarchical polyline trees (`300 DPI` / `118.1102 px/cm` batch export in `root_architecture_data.csv`).
- **Sanitization & Coordinate Sync:** Each asset `plate_01.png` .. `plate_08.png` is an exact `1:1` unscaled rectangular crop `[x0, y0, w, h]` isolating the contiguous SmartRoot-traced seedlings while removing handwritten genotype ink at the bottom of the Petri dish and plastic border stamps, saved as a fresh 8-bit grayscale PNG with zero EXIF/XMP/PNG-text chunks. All RSML `(x, y)` coordinates were translated identically by `(-x0, -y0)` and verified via full-resolution visual overlays.

### Upstream Auxiliary Files
- `readme.md` — SHA-256: `7f29e657301472292c6125e9ad591fb833ddb8b79b5dceb629e295828e684862`
- `root_architecture_data.csv` — SHA-256: `4eccc18960416fec7c6ee3c33bdf4177ad14265492b381c6b097c24920edf177`

### Byte-Exact Asset & Upstream Archive SHA-256 Table

| Sanitized Asset | Sanitized SHA-256 | Crop `[x0, y0, w, h]` | Upstream TIF (`02-processed_images.zip`) | Upstream TIF SHA-256 | Paired Upstream RSML | Upstream RSML SHA-256 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `environment/assets/plate_01.png` | `397f285358d03145eee911ccbb453bd726d02cd32664e76ec0b12d976793d14b` | `[108, 45, 796, 750]` | `02-processed_images/2015_02_12_N554451-3.tif` | `91b0041feb26a7700cceba2b1acb9dcd8ad9c1bdb519c8c095f4d787e4262ee4` | `02-processed_images/2015_02_12_N554451-3.rsml` | `5e53839bfe83ab3690e9bdeaee428b513681d39f71510b6ea534d34d760a1977` |
| `environment/assets/plate_02.png` | `f76e7c89a6ae45243b5443afb3e037c6d798f4c939c1767d63401e203ddaf5c2` | `[45, 55, 660, 680]` | `02-processed_images/2015_02_12-WT_N655591-2.tif` | `7f2438bb6179b19ed6e76baba79306b5141cbd9c360458ff230b352dedbae5e2` | `02-processed_images/2015_02_12-WT_N655591-2.rsml` | `b2f5baa3a449b7291b40ad07f4cd12fb0ebc85cf4c55297f8cd22961db27d6be` |
| `environment/assets/plate_03.png` | `99d79a0551d10e680b176270e24eff08abb0164df1ed2ade73efd352a53d7e2a` | `[112, 120, 740, 690]` | `02-processed_images/2015_02_12_Nipt32-2.tif` | `ea494d28bc1f546848814dd3e275d158b177e98fe168123f6e82fc0751489162` | `02-processed_images/2015_02_12_Nipt32-2.rsml` | `1ad49d40b2d52293479a1a6f475a0afd31f3482d01ba39e0386f6ff682985549` |
| `environment/assets/plate_04.png` | `28768d38f8a148fb8315dc12b7779e3a45f1f2a1246ac9ecc3891a2ee637a732` | `[70, 55, 650, 660]` | `02-processed_images/2015_02_12-WT_N656888-1.tif` | `b0d5fe71373a05e525fa084e804faf038d03c893b5648c7a7e07eb5de88a47a4` | `02-processed_images/2015_02_12-WT_N656888-1.rsml` | `4be4ffa8d05041a58398967aaebc403287655d701850b18461617ae19323d707` |
| `environment/assets/plate_05.png` | `a6ae162db49a1501853fac6142fc08cf56173bad5f44ee43d046e444e6a648e4` | `[52, 145, 790, 720]` | `02-processed_images/2015_02_12_N661168-2.tif` | `44450ffbde494a45d480ca929dccb871319d95457971a3d4989f3891676a49d3` | `02-processed_images/2015_02_12_N661168-2.rsml` | `d812fe6cb6d4e367d7a1d586bec7d0afc5df31de49ade412ec02510baf1f6599` |
| `environment/assets/plate_06.png` | `5f94e7632ca3953e0c3e791998e55dd706653a6c249a3760ac6584f4b9c12d9f` | `[42, 35, 794, 720]` | `02-processed_images/2015_02_12-WT_N6223-2.tif` | `b3cd23808709e8777660858515cb1b14db70fd2cfa637f9287944c7e7288ad27` | `02-processed_images/2015_02_12-WT_N6223-2.rsml` | `dbc3560a71225585e67d47014f5f831d000207cd7b585c480091f0b6eb8af509` |
| `environment/assets/plate_07.png` | `2b1034cf3b89d4b4a66d321ee1eed98072db751861c99e9471bc1b1e7920695d` | `[135, 165, 795, 655]` | `02-processed_images/2015_02_12_N661576-2.tif` | `dfc952b8bea701b519eb457826867b97fe8f3339333a3d1b0464426c6c1ea624` | `02-processed_images/2015_02_12_N661576-2.rsml` | `69c489baac214e1ce269e623b60693ff5bd79d15e6c2fba8257a359ec5c80f88` |
| `environment/assets/plate_08.png` | `d208b0de00c681967aba92b2a830dbb1fb495b3be01dac9b9755e5abb35f5d52` | `[105, 115, 735, 660]` | `02-processed_images/2015_02_12_Nipt33-3.tif` | `8c583d782691217b67b9ad9dd53f560b4538b4185f0f26800f8a6b383b324fdb` | `02-processed_images/2015_02_12_Nipt33-3.rsml` | `7929b14bd786ab2a081c93279e25b59187b41fde59f0f797bdb52762765e2fe2` |
| `environment/assets/queries.json` | `4c78a0e2236b7a7c76a2c8125c3bf439f38ea87e31672012a58dc5b8d3d8939c` | `N/A` | Collar & query tip coordinates translated by `[-x0, -y0]` | `N/A` | `N/A` | `N/A` |

---

## 4. Ablation Baselines & Independent Second Estimator Verification

- **Analytic Discrete Random-Guess Baseline:** `5.055e-61` (`< 0.01%`)
- **Blind Text-Only Heuristic Baseline (0 images read):** `reward = 0` (`26 / 58` queries matched)
- **Naive Classical-CV 2D Binary Skeletonization + Dijkstra Baseline:** `reward = 0` (`11 / 58` queries matched; fails `47 / 58` queries under strict 4-field check across all 8 plates, including 3 inter-seedling `collar_id` swaps at X-crossings and `30–60 px` loop-shortcut / pixel-staircase errors)
- **Independent 2nd Estimator (`authoring/independent_estimator.py`, Steger Analytical Subpixel Taylor Zero-Crossing + Savitzky-Golay Polynomial Curve Integration):** `100%` discrete agreement (`58 / 58` `collar_id` and `58 / 58` `branching_order`), `max |estimator_2 - gt| = 6.78 px <= 0.3390 * 20.0 px` (`<= 0.35 * tolerance`).

---

## 5. Airgapped Frontier Blind Self-Evaluation (`Gemini Carbon (High)`)

- **Model:** `Gemini Carbon (High)` (`gemini-4-carbon-high`)
- **Container & Isolation:** `blind-bio-root-crossing-topology-001` (`--network=none`, `Mounts = []`, containing strictly `/workspace/instruction.md` and `/workspace/assets/{plate_01.png..plate_08.png, queries.json}`; `search_web = 0`, `read_board = 0`, zero host task/GT/solution reads).
- **Artifacts Committed:** `authoring/frontier_self_eval.json` and PII-scrubbed `authoring/frontier_self_eval_trace.json` (`156` transcript steps).

### Observed Run Behavior
- **Execution Telemetry:** `4698.0 s` (`78.30 min`) wall time across `51` planner turns and `79` tool calls (`28` `run_command`, `37` `read_file` on self-rendered diagnostic overlays, `13` `swarm_wait`, `1` `post_message`; `287,715` input tokens, `141,767` output tokens).
- **Verifier Outcome:** Wrote schema-valid UTF-8 `/workspace/answer.json` (`valid_format = true`) scoring **`reward = 0`**.
- **Sub-Item Breakdown:** Matched `57 / 58` queries across the 8 plates (`plate_02`..`plate_08`: `49 / 49` `100%`; `plate_01`: `8 / 9`), achieving `58 / 58` exact `branching_order` matches, `58 / 58` `insertion_depth_px` within `+/-20.0 px` (`median = 0.00 px`, `max = 9.33 px`), `57 / 58` `collar_id` matches, and `57 / 58` `collar_to_tip_px` within `+/-20.0 px` (`median = 5.36 px`, `95th percentile = 12.93 px`), confirming unambiguous end-to-end solvability of all prompt definitions.
- **Decisive Failure Item (`plate_01.Q1`):** Predicted `{"collar_id": "C6", "branching_order": 0, "insertion_depth_px": 0.0, "collar_to_tip_px": 517.51}` vs. SmartRoot RSML GT `{"collar_id": "C5", "branching_order": 0, "insertion_depth_px": 0.0, "collar_to_tip_px": 584.69}` — both a discrete inter-seedling `collar_id` lineage swap (`"C6"` vs. `"C5"`) and a continuous geodesic arc-length error of **`67.18 px`** (**`3.359x`** the `20.0 px` tolerance).

### Hypothesized Visual / Capacity Bottleneck
- On `plate_01`, seedling `C6` originates at `(653.1, 110.9)` and its true primary taproot descends along the right margin directly across a bright vertical Petri-dish plastic grid line (`x ~ 710, y ~ 310..430`) before continuing as a thick dark unqueried distal taproot apex to `(766.5, 665.4)`, while one of `C6`'s short upper left-pointing lateral branches contacts `C5`'s adjacent descending primary trunk near `(618, 298)`.
- Two compounding visual and hyper-capacity factors appear to account for the error: (1) local background estimation using a `23 px` morphological closing filter suppressed `C6`'s mid-trunk valley response where it crossed the bright vertical dish grid line, severing `C6`'s true bottom-right primary apex from its collar component so 1-to-1 primary assignment routed `C6` sideways across its lateral contact bridge onto `C5`'s lower trunk (`Q1`); and (2) under multi-plate visual auditing load (`37` diagnostic overlay `read_file` checks across `8` plates, `44` seedlings, and `225` root branches), visual inspection of `ov6_plate_01.png` missed both that two primary taproot traces (`C5` cyan and `C6` lime-green) had been superposed onto the same lower root filament ending at `Q1` and that `C6`'s actual dark distal primary taproot at `(766.5, 665.4)` lay completely untraced beside `Q1`.
