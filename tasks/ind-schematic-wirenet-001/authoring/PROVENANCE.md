# Provenance & Verification Dossier — `ind-schematic-wirenet-001`

## Executive Summary
- **Slot & Novelty:** `D04 Industrial Engineering` x `II. Hyper-Capacity` x `multi_image` (`0` tasks in `v0.1`; closest `v0.1` `ind-pcb-defect-001` & `art-origami-crease-001` lack junction-vs-crossover disambiguation and multi-bus netlist routing).
- **Source & Objective GT:** DFKI `CGHD` v14 (`10.5281/zenodo.14042961`, `CC-BY-4.0`); top-8 distinct circuits selected by crossover count (`302` crossovers, zero reverse-filtering). GT comes from human-curated stroke masks + refined polygons (`0` sidecars).
- **Solvability & Margin:** Savitzky-Golay vs. RDP (`eps=2.0 px`) agree `8/8` on clusters, `30/30` on crossovers, and within `13.7 px` (`0.25x` of `+-55.0 px` tol).
- **Baselines & Airgapped Eval:** Random `1.16e-29`, 0-image proximity `0`, Otsu/Adaptive 2D-skeleton `0/8`. Airgapped `Gemini Carbon (High)` (`24.8m`, `62` calls, `web_search=0`) scored **`reward=0`** (`4/8` exact; failed `sheet_01/05/06/08` via `14 px` parallel-bus track slips & ribbon corner parity inversion).

## 1. Source Dataset & Open License

- **Dataset Title:** A Public Ground-Truth Dataset for Handwritten Circuit Diagram Images (`CGHD` / `GTDB-HD`, Version 14)
- **Authors / Institution:** Felix Thoma, Johannes Bayer, Yakun Li, Amit Kumar Roy, Shabi Haider, and Andreas Dengel (German Research Center for Artificial Intelligence — DFKI GmbH)
- **Persistent Identifier:** `DOI: 10.5281/zenodo.14042961` (Concept DOI `10.5281/zenodo.6385813`, `https://zenodo.org/records/14042961`)
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`)

## 2. Objective Rule-Based Cohort Selection & Ground Truth Provenance (`TASK_DESIGN.md §3.1`)

- **Zero Sample Reverse-Filtering:** The 8 schematic sheets (`sheet_01.png` through `sheet_08.png`) were selected deterministically prior to any model evaluation by ranking distinct circuits (`CX`) in `cghd-zenodo-14.zip` possessing paired raw photographs, human-curated binary stroke segmentation maps (`segmentation/`), and refined instance polygon annotations (`instances/`) strictly in descending order of annotated wire-crossover count and taking the top 8 distinct circuits (`C248, C211, C240, C247, C243, C249, C246, C209`, spanning `16` to `96` crossovers per sheet and `302` total non-connecting 4-way crossovers across 4 distinct human drafters).
- **Independent Objective Ground Truth:** Ground-truth drawn-wire equivalence classes (`net_clusters`), non-connecting wire-crossover counts (`crossover_count`), and conducting centerline Euclidean arc lengths (`path_length_px`) across all `64` terminal probes (`30` connected intra-net paths, `151` traversed crossovers) are derived directly from DFKI's human-curated binary stroke masks and non-overlapping component/junction/crossover instance polygons:
  1. Component symbol polygons (`integrated_circuit`, `resistor`, `capacitor`, `transistor`, `diode`, `switch`, `gnd`, `terminal`, logic gates, etc.) and text annotations form explicit non-conducting boundaries.
  2. Verified 4-port `crossover` polygons connect strictly opposite perimeter wire entries (`port 0 <-> port 2`, `port 1 <-> port 3`) while incrementing `crossover_count` by `1` per traversal; `junction` polygons connect all meeting wire branches.
  3. Only untainted wire nets with zero touch to any non-4-port/ambiguous crossover boundary and `>= 36 px` inter-probe spacing were sampled, using varied cluster partition shapes (`1`-pin singletons, `2`-pin pairs, and `3`-pin multi-drop buses) so no fixed cluster-cardinality prior exists.

## 3. Solvability Reason (`TASK_DESIGN.md §3.2`)

1. **Information source:** The 8 lossless RGB photographs (`sheet_01.png`..`sheet_08.png`, `1280x862` to `1600x1600` px, `12.08 MiB` total, zero auxiliary sidecar files) depict high-contrast freehand ink circuit traces where every terminal probe `P1`..`P8` is anchored by exact `(x, y)` pixel coordinates on a clear wire lead (`>= 8 px` from neighboring traces) and every wire intersection is visually distinguishable as either a filled solder-dot / 3-way `T`-junction or an un-dotted 4-way `+` / bridge-hop non-connecting crossover.
2. **Extraction & derivation:** Starting from each sheet's 8 probe coordinates, separating foreground ink strokes from ruled/squared notebook grid lines and cast shadows, terminating trace propagation at electrical symbol boundaries, connecting branches at `T`-junctions and filled solder dots while passing straight across un-dotted 4-way `+` crossovers and bridge hops uniquely partitions `P1`..`P8` into `net_clusters`, counts traversed crossovers along each shortest intra-net path, and integrates smooth centerline Euclidean arc length `path_length_px`.
3. **Uniqueness & tolerance:** Two independent centerline curve estimators (Savitzky-Golay polynomial centerline integration vs. Ramer-Douglas-Peucker `eps = 2.0 px` piecewise-linear simplification in `authoring/independent_second_estimator_audit.py`) yield 100% identical `net_clusters` (`8/8`) and `crossover_count`s (`30/30`) with a maximum arc-length discrepancy of `13.7 px` (`0.25x` of the `±55.0 px` pass tolerance), ensuring tolerances (`±1` crossover, `±55.0 px` length) comfortably absorb freehand stroke-width jitter while remaining far tighter than illegal `90°` crossover shortcut turns or `15–25 px` parallel-bus track slips.

## 4. Raw & Sanitized Asset SHA-256 Inventory (`12.08 MiB` Total)

All 8 images were EXIF-orientation normalized, uniformly scaled (`max(W, H) <= 1600`), stripped of all EXIF/XMP/PNG text chunks (`sheet_03.png` also masks a stray `6.8%` left-margin desk corner outside the notebook sheet), and randomly shuffled:

| Asset | Source Sample | Archive Image Path | Raw Image SHA-256 | Stroke Mask SHA-256 | Instance JSON SHA-256 | Sanitized PNG SHA-256 | Resolution | Annotated Crossovers |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `sheet_01.png` | `C243_D1_P2` (`drafter_21`) | `drafter_21/images/C243_D1_P2.jpg` | `ab651a43d2ed6be96d5bfebfe8ad401f412cd01cc6ef6e203cb589d88a95d96b` | `2e1356e684b8f1016c1fb031301bdc083271f1ac8818710728c889b9ff6c4534` | `5143a9bbc98254be3c1e8efab3f079a2abe2283b60a02b138bf3b58a71a324b5` | `e3c91493714bcc4a720293397d82960516819f4b7bf95e0d1bd9c612df39046f` | `1600x1200` | `21` |
| `sheet_02.png` | `C248_D2_P4` (`drafter_21`) | `drafter_21/images/C248_D2_P4.jpg` | `7dfced3bce7ede61255652a7dc994d5aabc498a7ba032c7ddc1ca08f141f797e` | `3c227887fd19db8aa56529c04f4399a6a85e8aa935c61b14ea3d33683a54d8c2` | `40e3805f693dce89ccabe157bd9a4bc6adb0b9867fdfc14d69f6b18fa62bd066` | `10ae82aa20192d5a9a3c83c39820afa41343edc63a776c9dee2fc499ee69816d` | `1600x1200` | `96` |
| `sheet_03.png` | `C246_D2_P3` (`drafter_21`) | `drafter_21/images/C246_D2_P3.jpg` | `5f8e90805325a391c05cbe58396ef4c95c8d68dc38526230618d382dc8360641` | `ab556fe5a94db499d905fa8d5d9dea85e27923e4423ebc6243694dd4a4d7e32e` | `b3c370efbb53f523b3f997f5ca43a9cb92791338874db971b35e3ff2e194eba3` | `4e42c20ba2814fe2317b199bfd452d6eda05093d42b7ca5ff4f869c08feb002a` | `1600x1200` | `17` |
| `sheet_04.png` | `C249_D2_P3` (`drafter_21`) | `drafter_21/images/C249_D2_P3.jpg` | `d73082f5fc3cc5de9ef6ec23db6512c70cc5036f1e820adc23916d6c59977184` | `99345b4ed83d0ea4d52b495a93040fe6ca48b89ace8f355fb72a0e6560761de6` | `152a9b36b7b9183b431c8c1c1c1594b7372ac56808a90678eee6434072cf251e` | `ff092cce8dd5a2c0f444b47cb3ac4dd3488141a85ec4cc8d51d2d0ae766f5a66` | `1600x1200` | `19` |
| `sheet_05.png` | `C209_D2_P3` (`drafter_18`) | `drafter_18/images/C209_D2_P3.jpg` | `beff18dd4d8411f1d9f1382fde0a062713bae8bded3b773ebbfc60024cce364a` | `66b19f470357745ded2ff60a7ad6b40ff641f3a938a74bfebae57a2ebc6d6a11` | `d00096b93f034a143125ab710bca8b7ab8a4076bb19ad5930ff21aa56a33019e` | `2bdc2a1ae58fa1ad6e353dd45182fa5dc78e5410f163ef4ce3617de7f066a6c5` | `1280x871` | `16` |
| `sheet_06.png` | `C211_D1_P1` (`drafter_18`) | `drafter_18/images/C211_D1_P1.jpg` | `803640f2b5b8991bb86cb015ea45ecbcf4f900740734ca7a23ac10367ee0cc7b` | `cf132ab64d4a679973dac408c5c8b5341c7b965aa1b05c9f8967ecf06ae0db82` | `045f3c6f119cfa070f2be9e5ac470514ff74a3a1b0fe9ea04636598b09ff1181` | `37d88fc8b832531fdd8f3572d4d34c1d772353e3e4860e62dbef6b52b74fc3f6` | `1280x862` | `56` |
| `sheet_07.png` | `C240_D1_P4` (`drafter_20`) | `drafter_20/images/C240_D1_P4.jpeg` | `d7e26439d1266b40b9fae28e85a2e20028baab89f2094022b83649ec7dea2b1a` | `04335616bd39136732ba917de5b4c87a288a29830c8e266fe1577613a8e0f5cb` | `b30c32c67ced7fdc1a84e19a29c22bb444758adec4d8b488d7b5f9f5f05ea459` | `1841d14554ae3f9aafe1f7e675614a131310837cc59e47935e10cdb93568103d` | `1600x1600` | `46` |
| `sheet_08.png` | `C247_D2_P3` (`drafter_21`) | `drafter_21/images/C247_D2_P3.jpg` | `17b46b4a041634ec931da87cbedf6a343551cbcdb6e28f9ca2372182acd22017` | `d381f222791286fe778a64efaf1261fc2ff1057f71b986f4f34f2bff6ee136cf` | `bdf28ee59a58b37aefa1c02219ceae7e02d2ac3faa872a13317bb8640417503a` | `75af4e33354fdec96f59dd1a2e752ff1c39e1724200ab1b1c7fe79b2cbb7a414` | `1600x1200` | `31` |

## 5. Classical CV & Anti-Shortcut Ablation Summary (`authoring/ablation_baselines.py`)

Verified via `python3 authoring/ablation_baselines.py`:
- **Discrete random-guess probability:** Bell number `B_8 = 4,140` partitions per sheet -> `B_8^8 = 8.63e28` states -> `P_random = 1.16e-29 << 0.05`.
- **Zero sidecar files:** `environment/assets/` contains exclusively `sheet_01.png`..`sheet_08.png`.
- **0-image coordinate-proximity baseline (`radius in {80..600} px`):** `reward = 0` (`0/8` sheets exact across all radii).
- **Otsu global threshold + 2D binary skeleton connected components:** `reward = 0` (`0/8` sheets exact; notebook grid lines and un-dotted 4-way `+` crossovers short-circuit distinct buses).
- **Adaptive Gaussian threshold (`C in {6, 12, 18}`) + 2D binary skeleton:** `reward = 0` (`0/8` sheets exact; 2D pixel connectivity conflates non-connecting 4-way crossovers with electrical junctions).

## 6. Frontier Model Self-Evaluation (`TASK_DESIGN.md §2.2`)

- **Model Tested:** `Gemini Carbon (High)` (`gemini-4-carbon-high`)
- **Execution Mode:** Strictly airgapped (`--network=none`) Harbor Docker container (`web_search = 0`, `24.8 min`, `94` steps, `62` tool calls: `17` container Python executions + `44` multi-scale `1x`–`4x` visual crop inspections)
- **Outcome:** **`reward = 0`** (valid JSON schema, `4/8` sheets exact, `23/30` connected-pair crossover/length checks matched)
- **Observed Run Behavior:**
  - The model wrote sheet-adapted chromatic ink extraction scripts (`R - 0.5(G+B)`, `B - R`, local background-subtracted darkness) and rendered `44` multi-scale `1x`–`4x` zoomed visual crops.
  - It solved **4 of 8 sheets 100% exactly** (`sheet_02` with 5 pairs & 20 crossovers, `sheet_03` with 4 pairs & 16 crossovers, `sheet_04` with 2 pairs & 8 crossovers, and `sheet_07` with 5 pairs & 37 crossovers, achieving centerline arc-length errors of `0.1–25.1 px` against the `±55.0 px` tolerance), confirming unambiguous prompt rules and ground-truth alignment.
  - It failed on **4 of 8 sheets** (`7/30` connected pairs missed):
    1. `sheet_01`: Inverted 3-wire ribbon-bus corner parity across two `90°` turns between `AT89C51` `P1.0` (`P5`) and `LCD1` pin `5` `RW` (`P8`, `8` crossovers, `1478.2 px`), misassigning `P8` to unprobed pin `P1.1`.
    2. `sheet_05`: Missed the vertical collector/bias rail connecting `P1` to `P5` across two intermediate `T`-junctions and `1` crossover (`588.9 px`).
    3. `sheet_06`: Slipped `14 px` laterally between adjacent `ATmega328` right-side `GND` (`P2`) and `+5V` pins, falsely pairing `["P2", "P6"]` while severing the 3-pin `GND` net `["P2", "P3", "P4"]` and `+5V` net `["P6", "P7"]`.
    4. `sheet_08`: Slipped `14 px` laterally between parallel leads `P1.0` (routing to `J3` pin `2`) and `P1.1` (`P2`, routing below `J3` across `2` crossovers into `J4` pin `2` = `P6`, `1052.3 px`).
- **Hypothesized Visual & Hyper-Capacity Bottleneck:**
  - Freehand multi-bus industrial schematics combine dense `12–18 px` parallel ribbon leads rounding multiple `90°` corners (which invert inner/outer track order at opposing bends) with `302` non-connecting 4-way `+` crossovers on ruled/grid paper, defeating both 2D pixel-connectivity scripts (`0/8` sheets) and `4x` visual crop stitching across `1,000–2,400 px` traces.
