# Provenance & Audit — `bio-craniofacial-alizarin-osteology-001`

## Executive Summary

- **Source & Env**: **Deep-Fish-Bone** (*Kumar et al. 2026*, Univ. of Liège, Zenodo `10.5281/zenodo.23125004`, **`CC-BY-4.0`**); 10 held-out `1680×1020` chunk-stripped PNGs (`20.78 MiB`, `strict_zero_face`). Pinned `python:3.11-slim` (`opencv-python-headless==4.13.0.92`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`).
- **Solvability & Superhuman Bottleneck**: All 25 canonical bones (`237` elements, `0` duplicates) were verified at `1:1` zoom (`0` trace at absent loci), with Beer–Lambert green-band OD on unobstructed `P`. Zero-`cv2` `independent_second_estimator_audit.py` reconciles `237/237` (`reward=1`, `0.0467x` tol) and proves `±1.0 px` contour shift scores `reward=1` (`0.3382x` tol, `0` flips), whereas naked-eye human vision cannot perform `±0.018` `log10` green-band micro-densitometry, `±0.034` sub-pixel chord ratios, and 3D-occluded `Oc`/`Br2` separation.
- **Airgapped Blind Eval**: `Gemini Carbon (High)` (`--network=none`, `web_search=0`, `2,239s`, `140` steps) scored **`reward = 0`** (`0/10` exact).

## Source Dataset & Attribution

- **Citation**: Kumar, N., Raman, R., Muller, M., Maree, R., & Geurts, P. (2026). *Deep-Fish-Bone: Brightfield Microscopy Dataset for Multi-Label Segmentation of Craniovertebral Skeletal Structures in Zebrafish Larvae*. Zenodo. `https://doi.org/10.5281/zenodo.23125004` (`CC-BY-4.0`; YOLO polygon mirror `berkimren/zebrafish-craniovertebral-skeleton-yoloseg`, retaining best-rated expert human annotations across held-out `val` and `test` splits).
- **Preprocessing & Hygiene**: Each `2576 × 1932` source micrograph was cropped to a specimen-centered `1680 × 1020` brightfield window strictly above `y = 1700`, removing 100% of bottom-left genotype labels and bottom-right `500 µm` scale-bar graphics (`0` red-text pixels, `0` pure-white overlay pixels) while preserving `>= 118 px` unstained agarose margin around every bone, then re-encoded with only `IHDR`, `IDAT`, and `IEND` PNG chunks.

## Asset SHA-256 Manifest

| Asset File | Asset SHA-256 | Held-Out Source File & Raw SHA-256 | Crop `[x0, y0, w, h]` | GT `n` (`uni`, `Br`; unmineralized loci) |
| :--- | :--- | :--- | :--- | :--- |
| `specimen_01.png` | `f6d7a8949b9535092ab0f2497a2beb66a1c40b7aed8017665ee3f8d58faf2cf1` | `163424327.png` (`4e27e58425e853b34766e2c647e92e8d7b4b7bb2d3697de9319a7a256ea7bf44`) | `[537, 234, 1680, 1020]` | `23` (`0` uni, `2` Br; `['Br2a', 'Br2b']`) |
| `specimen_02.png` | `dffc2eb8ab4e817519bbd01dcbbd479154265fa87426db6ddffb196ef67a6a46` | `163424271.png` (`59e409a1e1d6571159c94a4ebca0cc64a5d7d9bf3b60e402dde6b8c47732b04c`) | `[229, 680, 1680, 1020]` | `24` (`1` uni, `3` Br; `['Br2a']`) |
| `specimen_03.png` | `c4d9c04c5a4749d524e823cd96ef369c0285e7c5dc8b2e54359620aac667d9d8` | `163428059.png` (`fbd1965b287f55fb64f1d99a409d7752bc8a07ffadb70a86b37cf0fff0e19aac`) | `[0, 680, 1680, 1020]` | `22` (`1` uni, `2` Br; `['Oc1', 'Br2a', 'Br2b']`) |
| `specimen_04.png` | `0dec4cbc19241e0bd1304f8dc4b30ccfabf52e2c2a8ace84d00c809cbde52edb` | `163434132.png` (`1fce04beadf5aa9621e1b6c096768a51178f01e9bd4e9f85c6b70be2a6bde07e`) | `[413, 240, 1680, 1020]` | `23` (`0` uni, `4` Br; `['Oc1', 'Oc2']`) |
| `specimen_05.png` | `f36d5c47964bab396ef6afac680197e9bcdbdfcd217ef38a10faa1690b392e43` | `163446564.png` (`d30e4a36a80c3a87efcdb8cdec4ee5a3440d7f59e83f4603bf372ae993ec8b4b`) | `[61, 276, 1680, 1020]` | `24` (`1` uni, `4` Br; `['M1']`) |
| `specimen_06.png` | `306f9402bbfc8fa8a892fed77efd7f41cef5b42499587a5d1fa4a6a3f9dc0409` | `163447111.png` (`ea07fb5a69a496543cb377ce7b451d164d3b3c09fdd3d503743842972b21fb2e`) | `[174, 478, 1680, 1020]` | `25` (`0` uni, `4` Br; `[]`) |
| `specimen_07.png` | `e0b3c559cce4e88e96805ba7376d01f5ed507455bdf32d1900dfd910626cc492` | `163433892.png` (`919cf2ceca9658be992f724189d8b5c2d0686bf0b221ff4eeaeb2ea5d9756c3a`) | `[120, 418, 1680, 1020]` | `25` (`0` uni, `4` Br; `[]`) |
| `specimen_08.png` | `74e5cde605aefceac3acfe5fad1c25a16e7ba7b3326da6f834f1e1da188374f6` | `163447121.png` (`741bf39aa1a486dd076eff4a28ff8c1ea2bd69f192361f5162ceef9b8718e8d4`) | `[60, 325, 1680, 1020]` | `23` (`0` uni, `2` Br; `['Br2a', 'Br2b']`) |
| `specimen_09.png` | `3293d28c71d49e44ace12b502fd743cbedb2d01915577d19ddc0ec7392546f75` | `163436040.png` (`becfe4327439f0ffb82e40ef88b2710f5bcc5773075e3e395c2c9d6671d75ef5`) | `[59, 652, 1680, 1020]` | `23` (`0` uni, `4` Br; `['Oc1', 'Oc2']`) |
| `specimen_10.png` | `02f6d97a7695e01c3cacc8909e6266b6df8f4edeab468a4cd27a32dfa54a4126` | `163435978.png` (`871d3fd834f41271dc67a9c999d3746592e83eb7e5fa34917d956c93e2f1d518`) | `[589, 680, 1680, 1020]` | `25` (`0` uni, `4` Br; `[]`) |

## Frontier Blind Self-Evaluation (`authoring/frontier_self_eval.json`)

- **Setup**: Airgapped `Gemini Carbon (High)` (`gemini-4-carbon-high`) inside `vle-pinned-cv413:latest` (`--network=none`, `web_search_calls = 0`), combining `53` `read_file` `1:1` visual crop/overlay inspections with `30` Python/OpenCV Beer–Lambert Alizarin stain-separation and antimere-symmetry runs (`140` steps, `2,239 s`).
- **Observed vs. Hypothesized Failure Modes**: Scored **`reward = 0`** (`specimens_all_ok = 0/10`), while passing subsets on every individual metric (`apex_angle_ok = 7/10`, `optical_density_ok = 6/10` [`S07`: `0.3554 vs 0.3558`], `unilateral_ok = 5/10`, `branchiostegal_ok = 3/10`, `element_count_ok = 2/10`, `span_ratio_ok = 1/10` [`S01`: `1.0053 vs 0.9964`]), confirming zero formula ambiguity. Exactly as hypothesized, translucent inner `Br2` dermal rays and 3D-occluded dorsal `Oc` plates behind `CB/CL` were missed or mispaired (`total = 222 vs 237`; false unilateral `Br2` on wild-type `S06/S07`, missed unilateral `Br2` in `S02` and `Oc` in `S03`), and pale rostral parasphenoid cultriform tips between the pigmented eyes were truncated (`span_ratio` `1.8150 vs 1.0606 = 22.19x` tol on `S10`; `1.5820 vs 1.2262 = 10.46x` tol and `OD` `4.07x` tol on `S05`).

## Verification & Uniqueness Summary

- **Zero-`cv2` Second Estimator, `±1.0 px` Boundary & `S_10` Uniqueness**: `authoring/independent_second_estimator_audit.py` reconciles `237/237` elements 1-to-1 (`reward = 1`, `0.0467x` tol), holds `±15%` perturbation to `0.1611x` tol (`0` flips), proves `±1.0 px` contour shift scores `reward = 1` (`0.3382x` tol, `0` flips), rejects `90/90` directed `S_10` swaps (`min_same_discrete = 3.933x` tol), and verifies subset gaps `2.862x` & `2.600x` tol (`Welch t = 17.900, p = 2.71e-9`).
- **Classical CV, Blind Trial & Robustness**: All 5 non-oracle baselines (`0/10`) and airgapped `Gemini Carbon (High)` (`0/10`, `2,239s`) score `reward = 0`; `check_verifier_robustness.py` `11/11`.
