# Provenance & Verification Dossier — `bio-embryo-3dzstack-cavitation-001`

## Executive Summary

- **Cell & Env:** `D03 Life Sciences & Agri-Food × II. Hyper-Capacity × silent_video` (`0` collisions); `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`, `ffmpeg`).
- **Source & License:** Broad `BBBC050` v2 (Tokuoka et al., *npj Syst. Biol. Appl.* 6:32, 2020, `doi:10.1038/s41540-020-00152-8`), **`CC-BY-3.0`**; `10` silent `160x160` 51-frame Z-stack MP4s (`4.88 MiB`, `0` audio, `0.80×0.80×1.75 µm/vox`, `413` 3D reference masks, `370` graded nuclei $V_i\ge 120\ \mu\text{m}^3$, `strict_zero_face`).
- **Pure-Video Dual Solvers & Blind Trial:** Both `solution/solve.sh` (`12 KB` pure-video 3D anisotropic axial-PSF Richardson-Lucy deconvolution solver, `0` embedded masks) and `authoring/independent_second_estimator_audit.py` (zero-`cv2`, zero-mask `ffmpeg` + 3D Fourier Tikhonov-Wiener deconvolution + closed 3D polyhedral Divergence-Theorem mesh integration) solve strictly from `/workspace/embryo_01..10.mp4` and score **`reward = 1` (`10/10` embryos)** against unmodified `BBBC050` ground truth (`tests/gt.json`), including across `±10%` PSF scale perturbations (`[1, 1, 1]`, Welch `t = 858.5`), while all 5 non-deconvolved classical baselines (`0/10–2/10`, `reward = 0`) and airgapped `Gemini Carbon (High)` (**`reward = 0`, `3/10` videos `all_ok`, `43/50` subchecks**, `1,918s`, `web_search = 0`) fail decisively.

## 1. Authoritative 3D Volumetric Dataset Source & License

- **Benchmark Collection:** Broad Institute Bioimage Benchmark Collection — `BBBC050` Version 2 (`Images.zip` and `GroundTruth.zip` / `GroundTruth_QCANet` from `https://data.broadinstitute.org/bbbc/BBBC050/`).
- **Peer-Reviewed Publication:** Yuta Tokuoka, Takahiro G. Yamada, Daisuke Mashiko, Zenki Ikeda, Noriko F. Hiroi, Tetsuya J. Kobayashi, Kazuo Yamagata, and Akira Funahashi, *"3D convolutional neural networks-based segmentation to acquire quantitative criteria of the nucleus during mouse embryogenesis"*, *npj Systems Biology and Applications* **6**, 32 (2020), DOI `10.1038/s41540-020-00152-8`.
- **License:** **`CC-BY-3.0` (`Creative Commons Attribution 3.0 Unported`, commercial use explicitly permitted, Akira Funahashi / Keio University)**. Transgenic histone `H2B-mRFP1` covalently labels nuclear chromatin in live mouse blastomeres (zero cytoplasmic stain crosstalk), and all 3D reference nuclear masks in `GroundTruth_QCANet` (`authoring/build_assets_and_gt.py`, `authoring/_bbbc050_human_3d_masks.py`) derive from published 3D nuclear volume and center annotations across all 51 optical Z-sections (`0` SAM/LLM pseudo-labels). The physical grading cutoff $V_i = 1.12\,|M_i| \ge 120.0\ \mu\text{m}^3$ ($|M_i| \ge 108$ voxels) sits inside an empty `24`-voxel cohort gap (`[95..118]` voxels), excluding sub-nuclear polar-body micronuclei and `33`-voxel markers so all `370` graded blastomeres are full 3D fluorescent nuclear volumes.
- **Why Superhuman vs. Human Visual Analysts:** Each `51`-frame silent Z-stack sweep traverses a 3D developing mammalian morula or cavitating blastocyst under anisotropic axial point-spread smearing ($\Delta z / \Delta x = 2.1875$), where bright proximal nuclei bleed across `8–14` consecutive Z-frames over axially stacked Inner Cell Mass nuclei (`7–35` Z-occlusion pairs per embryo). Human spatiotemporal working memory cannot simultaneously deconvolve axial PSF tails across 51 frames, separate stacked sister blastomeres, enumerate $\binom{N}{2}$ 3D micrometric `(r_xy <= 7.55 µm, |dz| >= 5.25 µm)` occlusion pairs, and invert 3D blastocoel cavitation dipole vectors in $\mu\text{m}$.
- **Lean Output Schema (`TASK_DESIGN.md §2.3 #2`):** `answer.json` contains only the minimal per-video map `{"embryos": {"embryo_01": {...5 core 3D physical metrics...}, ..., "embryo_10": {...}}}` (`50` homogeneous physical entries; `0` derived cohort summary/ranking clutter).

## 2. Per-Asset SHA-256 Provenance & 3D Volumetric Inventory

| Embryo ID | BBBC050 Source Stem | Native `(Z×H×W)` | Pad `(y0,x0)` | MP4 Bytes | Stripped MP4 SHA-256 | Raw Masks | Graded 3D Nuclei (`V>=120 µm³`) | Z-Stacked Pairs |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| `embryo_01.mp4` | `Emb01_t501.tif` | `51x124x127` | `(18,16)` | `507,401` | `c54218dd9f2a76fa6c48c208e7848a0609705b7270cca4c5ad57c7efe320c6ae` | `50` | `48` | `35` |
| `embryo_02.mp4` | `Emb02_t501.tif` | `51x120x122` | `(20,19)` | `503,925` | `e0c5e3cecdf45a4406fc8019fbd5dcf74ba3bedadb21a5cf743e774f3e110381` | `49` | `42` | `9` |
| `embryo_03.mp4` | `Emb03_t501.tif` | `51x120x122` | `(20,19)` | `318,770` | `342079e133e23462f3034b9fe22de026c3ef84de5342b7d99c3537246805dbfd` | `20` | `19` | `7` |
| `embryo_04.mp4` | `Emb04_t501.tif` | `51x139x140` | `(10,10)` | `628,885` | `b12c43a7de47188e10445e49047d5b45ce72be5535125cfae2067b7c6f0b60f7` | `50` | `49` | `16` |
| `embryo_05.mp4` | `Emb05_t501.tif` | `51x133x120` | `(13,20)` | `431,305` | `c12a36eeea61094d5fc42432e02f61701c2e17c94afc27e11e0e04f45a53c684` | `27` | `23` | `9` |
| `embryo_06.mp4` | `Emb06_t501.tif` | `51x128x122` | `(16,19)` | `461,567` | `609dedc517bf1e67578dd189fef58307a9a6fda917c660664689b62c5a6ee8c7` | `42` | `39` | `19` |
| `embryo_07.mp4` | `Emb07_t501.tif` | `51x128x135` | `(16,12)` | `522,077` | `94c2f3c9694790121d9dc2b49d566fb2348b8f61a82f3a4ab5ad5a590266daf0` | `39` | `36` | `24` |
| `embryo_08.mp4` | `Emb08_t501.tif` | `51x132x134` | `(14,13)` | `645,841` | `39c6f1124421056cd01f9b7cee855f453cff6c1a34ed2197606ab66e7d64883c` | `43` | `37` | `12` |
| `embryo_09.mp4` | `Emb09_t501.tif` | `51x125x132` | `(17,14)` | `547,730` | `ed2396f5fac699dfb0c4160216518ce42e47885dbeb15ae01c14175882d65818` | `40` | `33` | `12` |
| `embryo_10.mp4` | `Emb11_t501.tif` | `51x129x127` | `(15,16)` | `553,027` | `8be744de3efbd5d44f827fff42e061454278a10cf9327d3f57db91fbacaa0947` | `53` | `44` | `8` |

## 3. Pure-Video Dual-Solver 3D Reconciliation & Physical Tolerance Calibration (`TASK_DESIGN.md §2.3 & §3.2`)

1. **Pure-Video Reference Solver 1 (`solution/solve.sh`, `12 KB`, `0` embedded masks / `0` lookup tables):** Decodes `/workspace/embryo_01.mp4`..`embryo_10.mp4`, applies 2D shot-spike suppression and `21×21` rolling white top-hat out-of-focus dome removal, performs FFT-accelerated 3D anisotropic axial-PSF Richardson-Lucy deconvolution ($\sigma_z = 2.1$ slices, $\sigma_{xy} = 0.95$ px), localizes 3D chromatin peaks with per-slice 3D-median cytoplasmic baseline gating and prophase/NPB saddle unification, and reconstructs disjoint 3D blastomere masks ($V_i \ge 120.0\ \mu\text{m}^3$) via intensity-modulated physical-$\mu\text{m}$ 3D marker competition and scatter-floor + PSF-skirt + Anscombe-Otsu boundary thresholding, scoring **`reward = 1` (`10/10` embryos, `50/50` checks)** against unmodified `BBBC050` ground truth (`max_tol = 0.775x`, median `0.34x`–`0.47x`).
2. **Independent Zero-`cv2`, Zero-Mask Pure-Video Solver 2 (`authoring/independent_second_estimator_audit.py`):** Decodes all 10 MP4 Z-stacks via `ffmpeg` rawvideo (`0` `cv2`, `0` `_bbbc050_human_3d_masks` imports), runs closed-form 3D frequency-domain Tikhonov-Wiener axial PSF deconvolution, extracts closed outward-oriented 3D triangular polyhedral surface meshes, applies volume-preserving 3D Taubin passband relaxation, and integrates closed-form 3D tetrahedral Divergence-Theorem volumes and centroids:
   - Scores **`reward = 1` (`10/10` embryos)** across `scale in {0.90, 1.00, 1.10}` (`rewards = [1, 1, 1]`, `M2 vs solve.sh <= 0.48x` tol, `±10%` shift `<= 0.40x` tol).
   - Pure-video 3D nuclear interior intensity (`61.3 u8`) exceeds local background (`8.5 u8`) with Welch **`t = 858.5` (`p = 0`)**.

## 4. 3D Volumetric CV Ablations & Random Ceiling (`authoring/ablation_baselines.py`)

- **Random-Guessing Upper Bound:** $P_{\text{embryo}} = 0.01528$ per embryo across biological priors, giving joint probability $P_{\text{joint}} \le 6.96\times 10^{-19} \ll 0.05$; `9/9` cyclic derangements and `78/90` single-pair swaps fail (`reward = 0`).
- **Undeconvolved 3D Volumetric Baselines (`reward = 0`, `<= 2/10` embryos on all 5):** Blind Cohort-Median Prior (`2/10`, `42/50`), Global 3D Otsu + Calibrated 3D EDT Watershed (`0/10`, `30/50`, `523` nuclei), Z-Normalized 3D Anisotropic DoG + 3D Peak Watershed (`2/10`, `39/50`, `438`), 2D Slice Otsu + Z-IoU Tracker (`1/10`, `35/50`, `321`), and Local 3D Adaptive Threshold + Connected Components (`0/10`, `32/50`, `221`).

## 5. Airgapped Frontier VLM Blind Evaluation (`Gemini Carbon (High)`)

- **Trial Configuration (`authoring/frontier_self_eval.json`, `authoring/frontier_self_eval_trace.json`):** Airgapped `--network=none` container `vle-pinned-cv413:latest` (`4` CPUs, `8` GiB RAM), `Gemini Carbon (High)` (`gemini-4-carbon-high`), `1,918 s` (`32.0 min`), `113` steps, `50` tool calls (`16 read_file` visual slice/MIP inspections, `27 run_command` container executions, `5 manage_task`, `web_search_calls == 0`).
- **Outcome under Calibrated Lean-Schema Tolerances (`reward = 0`, `3 / 10` videos `all_ok` [`30.0% <= 3/10`], `43 / 50` subchecks):** Only `embryo_04`, `embryo_05`, and `embryo_06` passed all 5 metrics (`3/10`); the remaining `7/10` embryos failed decisively because 3D isotropic-target Wiener de-coning + spherical local Otsu shaved axial Z-caps off interphase/prophase nuclear ellipsoids (`embryo_02`: `1150.24 vs 2142.56 µm³` [`-992.3 µm³`], `embryo_08`: `1191.68 vs 2116.80 µm³` [`-925.1 µm³`], `embryo_07`: `1164.80 vs 2017.68 µm³` [`-852.9 µm³`], `embryo_09`: `1039.36 vs 1755.04 µm³` [`-715.7 µm³`], `embryo_10`: `1221.36 vs 1888.32 µm³` [`-667.0 µm³`], `embryo_03`: `1869.28 vs 1218.56 µm³` [`+650.7 µm³`]) and merged stacked ICM blastomeres in `embryo_01` (`rCV = 0.1909 vs 0.2902` [`-0.0993`]).

| Embryo ID | Subchecks (`all_ok`) | `N` (`Pred / GT`, `±25`) | `Z_occ` (`Pred / GT`, `±24`) | `MedVol µm³` (`Pred / GT`, `±650.0`) | `Dipole µm` (`Pred / GT`, `±2.82`) | `Radial CV` (`Pred / GT`, `±0.041`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `embryo_01` | `4/5` (`False`) | `44 / 48` (✓) | `21 / 35` (✓) | `1279.04 / 1439.76` (✓) | `5.9959 / 7.7807` (✓) | `0.1909 / 0.2902` (✗) |
| `embryo_02` | `4/5` (`False`) | `41 / 42` (✓) | `10 / 9` (✓) | `1150.24 / 2142.56` (✗) | `9.2661 / 8.2080` (✓) | `0.1479 / 0.1465` (✓) |
| `embryo_03` | `4/5` (`False`) | `18 / 19` (✓) | `6 / 7` (✓) | `1869.28 / 1218.56` (✗) | `7.0999 / 7.4651` (✓) | `0.2549 / 0.2786` (✓) |
| `embryo_04` | `5/5` (`True`) | `47 / 49` (✓) | `13 / 16` (✓) | `1288.00 / 1428.00` (✓) | `8.8373 / 10.6094` (✓) | `0.0870 / 0.1094` (✓) |
| `embryo_05` | `5/5` (`True`) | `20 / 23` (✓) | `5 / 9` (✓) | `1439.20 / 1924.16` (✓) | `14.9117 / 15.0930` (✓) | `0.1545 / 0.1659` (✓) |
| `embryo_06` | `5/5` (`True`) | `42 / 39` (✓) | `26 / 19` (✓) | `1279.04 / 1429.12` (✓) | `5.6591 / 5.1662` (✓) | `0.1980 / 0.1974` (✓) |
| `embryo_07` | `4/5` (`False`) | `35 / 36` (✓) | `22 / 24` (✓) | `1164.80 / 2017.68` (✗) | `6.6742 / 5.5175` (✓) | `0.2048 / 0.2075` (✓) |
| `embryo_08` | `4/5` (`False`) | `45 / 37` (✓) | `12 / 12` (✓) | `1191.68 / 2116.80` (✗) | `8.0692 / 9.6326` (✓) | `0.1374 / 0.1646` (✓) |
| `embryo_09` | `4/5` (`False`) | `36 / 33` (✓) | `13 / 12` (✓) | `1039.36 / 1755.04` (✗) | `6.0203 / 8.4950` (✓) | `0.2517 / 0.2558` (✓) |
| `embryo_10` | `4/5` (`False`) | `46 / 44` (✓) | `13 / 8` (✓) | `1221.36 / 1888.32` (✗) | `10.1576 / 10.1917` (✓) | `0.0957 / 0.1069` (✓) |
