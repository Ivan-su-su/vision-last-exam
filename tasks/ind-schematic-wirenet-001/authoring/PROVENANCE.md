# Provenance & Verification Dossier — `ind-schematic-wirenet-001`

## Executive Summary
- **Slot & Novelty:** `D04 Industrial Engineering` x `II. Hyper-Capacity` x `multi_image` (`0` tasks in `D04 x II. Hyper-Capacity` in `v0.1`; closest `v0.1` tasks `ind-pcb-defect-001` and `art-origami-crease-001` do not test multi-bus netlist routing, shallow diagonal flip-flop `X`-latch extraction, or solder-dot junction vs. un-dotted 4-way `+` wire-crossover disambiguation).
- **Source & Deterministic Cohort (`2,776` Crossings + `873` Solder Dots, `0` Reverse-Filtering):** 1966 NASA Manned Spacecraft Center / MIT Instrumentation Laboratory **Block II Apollo Guidance Computer (`AGC`) `MIL-D-70327` microfilm logic schematics** (`https://klabs.org/history/ech/agc_schematics/agc_schematics.zip`, **U.S. Government Public Domain**, `17 U.S.C. § 105`). All distinct Block II AGC logic modules (`A01`..`A24`) were ranked strictly in descending order of un-dotted orthogonal wire crossings counted from Mike Stewart's `virtualagc/agc_hardware` KiCad `.sch` schematics (`MIT License`), selecting the top `1` sheet per distinct module across the top `8` modules (`A21, A04, A03, A05, A06, A15, A23, A02`: `2,776` un-dotted wire crossings, `873` filled solder-dot junctions, and `41` shallow `8.6°..22°` cross-coupled NOR flip-flop `X`-latches at native `2760x2188`–`2802x2230` scan resolution; `16.68 MiB` lossless 8-bit PNGs, `0` sidecars).
- **Lean `TASK_DESIGN.md §2.3` Schema (`net_clusters` ONLY, `384` Probes, `174` Clusters):** Each sheet anchors `48` wire probes (`P1`..`P48`, `384` probes total across `174` ground-truth wire-net equivalence classes, `255` intra-net probe pairs, and `25` diagonal flip-flop latch probes) directly on straight conducting wire interiors. Scoring grades **exclusively** exact electrical drawn-wire equivalence partitions (`net_clusters`), eliminating derived summary fields (`crossover_count`, `path_length_px`) so `reward = 0` reflects genuine connection-tracing difficulty alone.
- **Dual Pure-Pixel Estimators & Hardware/1:1 Visual Ground Truth:** Two genuinely independent pure-pixel solvers—`solution/solve.sh` (`Estimator A`: `51x51` morphological closing background subtraction + two-pass Bartlett box-filter ridge cascade + Zhang-Suen parallel thinning + Rutovitz crossing-number `X`-latch separation + 4-quadrant EDT solder-dot test) and `authoring/independent_second_estimator_audit.py` (`Estimator B`: `55x55` morphological black-top-hat + `1D` Gaussian `sigma=1.95` anisotropic smoothing + Guo-Hall parallel thinning + `15x15` circular Mexican-Hat disc/annulus matched filter)—agree **`8/8` sheets (`100.000%`, `174/174` clusters, `384/384` probes)** across clean assets, `(+1, +1) px` spatial shift, and `sigma = 0.28 px` Gaussian blur (`reward = 1`), score `reward = 0` on blank black and blank white images, and are cross-verified at `1:1` raw pixel zoom and against `virtualagc/agc_simulation` hardware Verilog netlists.
- **Baselines & Airgapped Dual-Model Blind Evaluations:** Random guess `P_random = 4.09e-359` (`B_48^8 = 2.45e358`); 0-image coordinate proximity `0/8`; global Otsu + 2D skeleton `0/8` (`F1 <= 0.0636`); Adaptive Gaussian + 2D skeleton `0/8` (`F1 <= 0.0647`); local Black-Hat + 2D skeleton `0/8` (`F1 <= 0.0648`). Both strictly airgapped (`--network=none`, `web_search = 0`, full Python/OpenCV + multi-scale visual crop inspection) frontier blind runs scored **`reward = 0`**:
  - **`Gemini Carbon (High)`** (`108.5 min`, `354` steps, `197` tool calls): **`reward = 0`** (`3/8` sheets exact, failing `5/8` sheets; `160/174` clusters [`92.0%`], `247/255` pairs, `F1 = 0.9482`).
  - **`Gemini Neon (High)`** (`69.5 min`, `373` steps, `167` tool calls): **`reward = 0`** (`5/8` sheets exact, failing `3/8` sheets; `165/174` clusters [`94.8%`], `252/255` pairs, `F1 = 0.9637`).

---

## 1. Source Dataset & Open License

1. **Primary Archival Microfilm Schematics (Shipped in `environment/assets/`):**
   - **Title:** 1966 NASA Manned Spacecraft Center / MIT Instrumentation Laboratory Block II Apollo Guidance Computer (`AGC`) Electrical Logic Schematics (`MIL-D-70327` Aperture-Card Microfilm Series `A01`–`A24`)
   - **Originating Agency / Contractor:** National Aeronautics and Space Administration (`NASA MSC`, Contract `NAS 9-4065`) and MIT Instrumentation Laboratory, Cambridge, Massachusetts (`1966`)
   - **Archival URL:** `https://klabs.org/history/ech/agc_schematics/agc_schematics.zip` (NASA Office of Logic Design / Virtual AGC Project)
   - **License:** **U.S. Government Public Domain** (`17 U.S.C. § 105`; unrestricted public-domain archival release)
2. **Offline Cohort-Ranking & Hardware Netlist Reference (Authoring Verification Only — Not Distributed in `environment/assets/`):**
   - **Repositories:** `virtualagc/agc_hardware` (KiCad `.sch` Block II AGC hardware schematics) and `virtualagc/agc_simulation` (gate-level Verilog modules passing the Apollo Aurora-12 Self-Check), authored by Mike Stewart (`MIT License`).

---

## 2. Deterministic Rule-Based Cohort Selection & Hardware-Verified Ground Truth (`TASK_DESIGN.md §3.1`)

- **Zero Sample Reverse-Filtering:** Prior to any model evaluation, every Block II AGC logic module (`A01`..`A24`) was ranked strictly in descending order of un-dotted orthogonal wire crossings from `virtualagc/agc_hardware`, taking the single highest-crossing sheet from each of the top `8` distinct modules:
  `A21` (`a21-1.jpg`, `734` crossings, `105` dots), `A04` (`a04-2.jpg`, `442` crossings, `139` dots), `A03` (`a03-2.jpg`, `384` crossings, `133` dots), `A05` (`a05-2.jpg`, `323` crossings, `107` dots), `A06` (`a06-2.jpg`, `317` crossings, `80` dots), `A15` (`a15-2.jpg`, `238` crossings, `114` dots), `A23` (`a23-2.jpg`, `179` crossings, `96` dots), and `A02` (`a02-3.jpg`, `159` crossings, `99` dots) — totaling **`2,776` un-dotted wire crossings** and **`873` filled solder-dot junctions** (`9.2x` higher crossing density than `CGHD`).
- **Sanitization (`authoring/build_assets_and_gt.py`):** Each scan was preserved at `100%` native microfilm pixel dimensions (`2760x2188` to `2802x2230` px), converted to lossless 8-bit grayscale PNG (`16.68 MiB` total `<= 30.00 MiB`), stripped of all EXIF/XMP/PNG metadata chunks, masked strictly outside active circuit traces to local paper reflectance (`78th` percentile) over outer drafting borders, MIT IL title/revision stamps, MIL-spec notes, and unconnected `SPARE PINS` / `FAP` legend tables, and deterministically shuffled into `sheet_01.png`..`sheet_08.png`.
- **Probe Placement & Ground-Truth Equivalence Classes (`48` Probes × `8` Sheets = `384` Probes):** On each sheet, `48` probes (`P1`..`P48`, deterministically permuted IDs) are placed strictly on straight interior conducting wire segments (`>= 175.4 px` minimum intra-net Euclidean probe separation; `174` ground-truth clusters comprising `3-pin` multi-drop crossbar nets, `2-pin` long-span multi-bend nets, diagonal cross-coupled NOR flip-flop `X`-latch nets, and `2` genuine `1-pin` singletons). Every cluster in `tests/gt.json` is verified by `6-way` pure-pixel invariance (`EstA == EstB` across `clean`, `shift(+1,+1)`, and `blur(0.28)`), hardware schematic/Verilog cross-checking, and `1:1` raw-pixel visual inspection across all `384` probes.

---

## 3. Solvability & Dual Pure-Pixel Estimator Verification (`TASK_DESIGN.md §3.2`)

1. **Decisive visual evidence:** Every sanitized scan `/workspace/sheet_01.png`..`sheet_08.png` (`2760x2188`–`2802x2230` px, `0` sidecar files) resolves drawn dark conducting lines (`~3–5 px` stroke width, `12–16 px` minimum parallel-bus pitch), closed D-shield NOR logic-gate outlines (hollow-bubble `o` output gates, solid-wedge expander gates, and `►` input arrowheads), stadium/oval backplane pin connectors `(101)`..`(471)`, small signal-port bubbles `o`, filled circular solder dots `•` (`~9–11 px` diameter, EDT radius `>= 4.25 px`), and un-dotted `4-way` `+` / diagonal `X` non-connecting crossovers.
2. **Extraction & derivation chain:** Starting strictly from raw grayscale pixels and the `48` `(x, y)` probe coordinates per sheet in `instruction.md`, normalizing uneven microfilm illumination, halting propagation at closed logic-gate/connector symbol outlines while ignoring non-conducting printed text mnemonics, separating horizontal, vertical, and shallow diagonal (`8.6°..22°`) flip-flop latch layers across un-dotted `+`/`X` crossovers, and uniting branches strictly at `L`-corners, `T`-junctions, and centered filled circular solder dots `•` uniquely partitions `P1`..`P48` into exact discrete equivalence classes `net_clusters` (zero continuous float tolerances required).
3. **Independent pure-pixel verification:** Both `solution/solve.sh` (`Estimator A`) and `authoring/independent_second_estimator_audit.py` (`Estimator B`) independently achieve `reward = 1` (`8/8` sheets exact, `174/174` clusters) on `sheet_01.png`..`sheet_08.png`, remain `100%` invariant under `(+1, +1) px` spatial translation (`reward = 1`, `174/174` clusters) and `sigma = 0.28 px` Gaussian blur (`reward = 1`, `174/174` clusters), and return `reward = 0` (`0/8` sheets) on uniform blank black (`0`) and blank white (`255`) images.

---

## 4. Raw & Sanitized Asset SHA-256 Inventory (`16.68 MiB` Total)

| Asset | AGC Scan (`Module`) | Hardware Sub-Schematic | Raw Scan SHA-256 | Sanitized PNG SHA-256 | Resolution | Bytes | Crossings | Solder Dots | GT Clusters (`Pairs` / `Diag Probes`) |
| :--- | :--- | :--- | :--- | :--- | :---: | ---: | :---: | :---: | :---: |
| `sheet_01.png` | `a03-2.jpg` (`A03`) | `sq_register/a03_2.sch` | `c2419a8adc5962d67bdfd347f89ba7d3d09026bf175defcf9c3eb82de3c1a796` | `b602e675c04c2eae706ce2548590c32e76a0712479f27c52349f03437937ae38` | `2802x2230` | `2,366,578` | `384` | `133` | `21` (`33` / `0`) |
| `sheet_02.png` | `a06-2.jpg` (`A06`) | `crosspoint_ii/a06_2.sch` | `4e8bfc0c0564ce6c967374ef6ee488ed615c810b65355a4d627aa838c38b1aa3` | `236626784771271ceb026a47eeca0deaff68563d84c63b061831777a8144e14d` | `2766x2194` | `2,207,581` | `317` | `80` | `22` (`31` / `1`) |
| `sheet_03.png` | `a23-2.jpg` (`A23`) | `inout_vi/a23_2.sch` | `d249b1703f1f47fb49259c9b75b21aa2aabf3c5c3c304a9c193e6a19262c0949` | `2d760113437709fdec80850e7088b4813b69f02e46d89689426bfd6c3195756f` | `2765x2195` | `2,090,057` | `179` | `96` | `22` (`32` / `5`) |
| `sheet_04.png` | `a04-2.jpg` (`A04`) | `stage_branch/a04_2.sch` | `8285b9b8970f5aed27af64a2e40733dea719cf2812689d4a1bc315cf0922c9fe` | `7af6b365eb2e873b4ce22f3aef6e890b69ef00add93f9bfea17802550ac0736f` | `2760x2200` | `2,298,758` | `442` | `139` | `22` (`31` / `0`) |
| `sheet_05.png` | `a21-1.jpg` (`A21`) | `counter_cell_ii/a21_1.sch` | `437d423771bf0a744d9bde4bf43f8df0202fc45f42e2eae3b911317d96beab19` | `9e9fbf208c787303626afb3672b1b9578021e77b9cef87e9bb5ae2ead8bf20ff` | `2790x2230` | `1,965,215` | `734` | `105` | `22` (`32` / `0`) |
| `sheet_06.png` | `a02-3.jpg` (`A02`) | `timer/a02_3.sch` | `e43a74f4fa0bc84f7c1d5db38237ffabbfe8c8fa0c407c30651a66a3719a4c05` | `2b44c7d42683ef0f432068a553895aa75a4513046603f7c572dd486d4675692d` | `2766x2206` | `2,090,622` | `159` | `99` | `22` (`32` / `16`) |
| `sheet_07.png` | `a15-2.jpg` (`A15`) | `rupt_service/a15_2.sch` | `94d17448c1c251541b896086504ae9ec555b3a444ae14f9f409faf0b6fa017bf` | `323dc2e3f1589c630fe6e47ca701172f99a2a37320d0e2bd88a74fcf0377cb74` | `2760x2206` | `2,222,627` | `238` | `114` | `22` (`31` / `3`) |
| `sheet_08.png` | `a05-2.jpg` (`A05`) | `crosspoint_nqi/a05_2.sch` | `86166ba7705015895606492940a6700aedd9397620233b09d44df60fb05bbb31` | `f4f85f1c90c4dd695746fa207b6a4b462ac69d51e374263690b9762af0e3e21e` | `2760x2188` | `2,251,511` | `323` | `107` | `21` (`33` / `0`) |

---

## 5. Classical CV & Anti-Shortcut Ablation Summary (`authoring/ablation_baselines.py`)

Verified via `python3 authoring/ablation_baselines.py` and `scripts/check_verifier_robustness.py` (`10/10` probes):
- **Discrete random-guess probability:** Bell number `B_48 = 628,919,796,303,118,415,420,210,454,071,849,537,746,015,761` partitions per sheet -> `B_48^8 = 2.45e358` states (`log10 = 358.39`) -> `P_random = 4.09e-359 << 0.05`.
- **Zero sidecar files:** `environment/assets/` contains exclusively `sheet_01.png`..`sheet_08.png`.
- **0-image coordinate-proximity & degenerate partition baselines (`radius in {0, 60, 140, 240, 360, 520, 750, 5000} px`):** `reward = 0` (`0/8` sheets exact across all radii).
- **Global Otsu threshold + morphological close (`k in {1, 3}`) + 2D binary skeleton connected components:** `reward = 0` (`0/8` sheets exact, `pairwise_f1 <= 0.0636`; un-dotted 4-way `+` crossovers and logic-gate backplates short-circuit distinct buses into giant connected components).
- **Adaptive Gaussian threshold (`C in {6, 12, 18}`) + 2D binary skeleton connected components:** `reward = 0` (`0/8` sheets exact, `pairwise_f1 <= 0.0647`).
- **Local `51x51` Morphological Black-Hat (`thr in {28, 42, 58}`) + 2D binary skeleton connected components (without crossover/solder-dot & symbol barrier disambiguation):** `reward = 0` (`0/8` sheets exact, `pairwise_f1 <= 0.0648`).
- **Strict JSON verifier security checks:** Empty/missing file, duplicate top-level & nested keys, whitespace-padded/colliding keys, `NaN`/`Infinity`, unpaired UTF-16 surrogates (`\ud800`), extra keys, and non-canonical probe sorting all exit `0` with `reward = 0`.

---

## 6. Airgapped Dual-Model Frontier Self-Evaluation (`TASK_DESIGN.md §2.2`)

Both blind runs executed in strictly isolated, airgapped (`--network=none`, `web_search = 0`, zero out-of-workspace reads) Docker workspaces containing **only** `instruction.md` and `sheet_01.png`..`sheet_08.png`, with full Python 3.11 (`OpenCV`, `NumPy`, `SciPy`, `Pillow`) and multi-scale visual crop inspection (`read_file`) enabled:

| Sheet (`AGC Module`, Crossings / Dots) | GT Clusters (`Pairs`) | `Gemini Carbon (High)` Exact? | `Carbon` Clusters (`Pairwise P / R / F1`) | `Gemini Neon (High)` Exact? | `Neon` Clusters (`Pairwise P / R / F1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`sheet_01`** (`A03`, `384` xov / `133` dots) | `21` (`33`) | **PASS** | `21/21` (`1.0000 / 1.0000 / 1.0000`) | **PASS** | `21/21` (`1.0000 / 1.0000 / 1.0000`) |
| **`sheet_02`** (`A06`, `317` xov / `80` dots) | `22` (`31`) | **PASS** | `22/22` (`1.0000 / 1.0000 / 1.0000`) | **PASS** | `22/22` (`1.0000 / 1.0000 / 1.0000`) |
| **`sheet_03`** (`A23`, `179` xov / `96` dots) | `22` (`32`) | **FAIL** | `18/22` (`0.8000 / 1.0000 / 0.8889`) | **FAIL** | `17/22` (`0.7895 / 0.9375 / 0.8571`) |
| **`sheet_04`** (`A04`, `442` xov / `139` dots) | `22` (`31`) | **FAIL** | `20/22` (`0.9394 / 1.0000 / 0.9688`) | **PASS** | `22/22` (`1.0000 / 1.0000 / 1.0000`) |
| **`sheet_05`** (`A21`, `734` xov / `105` dots) | `22` (`32`) | **FAIL** | `21/22` (`1.0000 / 0.9375 / 0.9677`) | **PASS** | `22/22` (`1.0000 / 1.0000 / 1.0000`) |
| **`sheet_06`** (`A02`, `159` xov / `99` dots) | `22` (`32`) | **FAIL** | `16/22` (`0.7568 / 0.8750 / 0.8116`) | **FAIL** | `19/22` (`0.8000 / 1.0000 / 0.8889`) |
| **`sheet_07`** (`A15`, `238` xov / `114` dots) | `22` (`31`) | **FAIL** | `21/22` (`1.0000 / 0.9355 / 0.9667`) | **PASS** | `22/22` (`1.0000 / 1.0000 / 1.0000`) |
| **`sheet_08`** (`A05`, `323` xov / `107` dots) | `21` (`33`) | **PASS** | `21/21` (`1.0000 / 1.0000 / 1.0000`) | **FAIL** | `20/21` (`1.0000 / 0.9697 / 0.9846`) |
| **Overall (`384` Probes, `174` Clusters)** | **`174` (`255`)** | **`reward = 0` (`3/8`)** | **`160/174` (`0.9286 / 0.9686 / 0.9482`)** | **`reward = 0` (`5/8`)** | **`165/174` (`0.9403 / 0.9882 / 0.9637`)** |

### Observed Failure Modes & Independent Cross-Verification
- **`Gemini Carbon (High)` (`108.5 min`, `354` steps, `197` tool calls: `53` Python/OpenCV container runs + `89` `read_file` crop inspections)** failed **5 of 8 sheets (`3/8` exact, `reward = 0`)**:
  - `sheet_03` (`18/22`): Falsely merged parallel crossbar pairs `["P20", "P30"]` + `["P22", "P8"]` and `["P37", "P44"]` + `["P39", "P9"]` across un-dotted 4-way `+` crossings near `(345) CCH14`.
  - `sheet_04` (`20/22`): Falsely merged singleton `["P32"]` into `["P17", "P30"]` across an un-dotted crossbar intersection (solved `22/22` by `Neon`).
  - `sheet_05` (`21/22`): Severed `P25=(808, 1894)` from the `734`-crossing vertical/horizontal bus `["P24", "P25", "P41"]` (solved `22/22` by `Neon`).
  - `sheet_06` (`16/22`): Mis-routed `6` clusters across `16` shallow diagonal cross-coupled NOR flip-flop `X`-latch probes and un-dotted crossings below `(363) ODDSET/` (4 of which were solved exactly by `Neon`, and the remaining 2 verified at `1:1` raw pixels).
  - `sheet_07` (`21/22`): Severed `P42=(290, 430)` from multi-drop net `["P35", "P42", "P44"]` (solved `22/22` by `Neon`).
- **`Gemini Neon (High)` (`69.5 min`, `373` steps, `167` tool calls: `71` Python/OpenCV container runs + `72` `read_file` crop inspections)** failed **3 of 8 sheets (`5/8` exact, `reward = 0`)**:
  - `sheet_03` (`17/22`): Exhibited the same two un-dotted crossbar merges near `(345) CCH14` plus falsely severing `P26` from `["P16", "P26", "P5"]` at the `T`-junction `20 px` left of oval `(362)` (where `Carbon` correctly recovered `["P16", "P26", "P5"]`).
  - `sheet_06` (`19/22`): Falsely merged `["P11", "P31"]`, `["P15", "P2"]`, and singleton `["P29"]` into a 5-probe cluster across un-dotted crossings below `(363) ODDSET/`.
  - `sheet_08` (`20/21`): Falsely severed `["P15", "P3"]` at the `T`-junction `10 px` left of backplane oval `(309) FETCH0/` (solved `21/21` by `Carbon`).
- **Mutual Solvability Proof:** Across `Neon` and `Carbon`, `6` of the `8` sheets (`sheet_01`, `sheet_02`, `sheet_04`, `sheet_05`, `sheet_07`, `sheet_08`) were solved `100%` identically to `tests/gt.json` by at least one airgapped blind model, and every remaining cluster on `sheet_03` and `sheet_06` was confirmed at `1:1` raw pixel resolution—proving `100%` unambiguous ground truth alongside genuine `Hyper-Capacity` connection-tracing difficulty.
