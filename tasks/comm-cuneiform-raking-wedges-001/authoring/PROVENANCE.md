# Provenance — `comm-cuneiform-raking-wedges-001`

## Executive Summary
- **Slot & Novelty:** `D11` x `I. Micro-Perception` x `multi_image` (`0` `D11 x multi_image` or cuneiform tasks in `v0.1`; `comm-paper-impressions-001` is a pen-indentation video).
- **Pinned Docker:** `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`).
- **Objective GT:** `HeiCuBeDa` (`10.11588/DATA/IE8CCN`, `CC-BY-4.0`) + `MaiCuBeDa` (`10.11588/DATA/QSNIQ2`, `10.2312/gch.20231157`, `CC-BY-SA-4.0`); 8 paired raking/3D-relief tablets (`16` PNGs, `9.54 MiB`, `1,344` wedges, `202` signs, `0` sidecars, `0` Sumerian needed).
- **Solvability:** 100% pure-pixel dual estimators (zero hardcoded counts/boxes, zero annotation imports in `solution/solve.sh` or `authoring/independent_second_estimator_audit.py`). Estimator #1 (spatial deskewing + thin-groove ruling suppression + 3-scale photometric-dipole asymmetric wedge-head matched filter bank + deepest-valley sign slicer, `17.5 KB`) achieves `maxV=26.8%`, `maxH=26.2%`, `maxO=26.8%`, `|dW|<=10`, `|dSW|<=2`, `minIoU=0.679`. Independent Estimator #2 (2D FFT radial bandpass + angular-spectrum ruling notch + multi-scale DoG cavity-apex detection + 12-direction polar ray-profile shaft casting) achieves `maxV=32.1%`, `maxH=39.4%`, `maxO=51.7%`, `|dW|<=15`, `|dSW|<=3`, `minIoU=0.610`. Both pass `8/8` (`reward=1`) clean, under `1-px` spatial + Gaussian blur perturbation, and under `+-5%` threshold perturbation (`S_8` 28/28 swaps rejected, `max_180deg_rot_iou=0.065`).
- **Eval:** All 4 classical CV baselines score `0/8` (`reward=0`). Airgapped `Gemini Carbon (High)` scores **`reward=0`** (`2/8` tablets passed: `tablet_04, tablet_07`; `6/8` failed; `37/48` subchecks).

---

## 1. Source Datasets & Open Redistributable Licenses

1. **3D Raking-Light & Multi-Scale Curvature Tablet Renderings (`HeiCuBeDa` / `heidIcon`):**
   - **Title:** *Heidelberg Cuneiform Benchmark Dataset for the Hilprecht Collection (`HeiCuBeDa`)*
   - **Authors:** Hubert Mara and Timo Homburg (Heidelberg University / Mainz University of Applied Sciences)
   - **Persistent DOI:** `https://doi.org/10.11588/DATA/IE8CCN` (heiDATA; Hilprecht Collection Jena `HS_1001, HS_1002, HS_1006, HS_1010, HS_1013, HS_1014`)
   - **License:** `CC-BY-4.0` (`VirtualLight` directional raking-light renderings) and `CC-BY-SA-4.0` (`heidIcon` GigaMesh MSII multi-scale integral-invariant 3D curvature-shaded relief renderings).
2. **Human Assyriologist Sign & Wedge-Constellation Polygons (`MaiCuBeDa` / TACUME):**
   - **Title:** *Mainz Cuneiform Benchmark Dataset (`MaiCuBeDa`) & Wedge-Constellation Benchmark*
   - **Authors:** Timo Homburg, Hubert Mara, Ernst Stötzner, and Jan Bullenkamp (*Eurographics GCH 2023*)
   - **Persistent DOIs & Repo:** `https://doi.org/10.11588/DATA/QSNIQ2`, `https://doi.org/10.2312/gch.20231157`, `https://gitlab.com/tacume/maicubeda`
   - **License:** Creative Commons Attribution-ShareAlike 4.0 International (`CC-BY-SA-4.0`).

---

## 2. Deterministic Rule-Based Cohort Selection & Ground Truth (`TASK_DESIGN.md §3.1`)

- **Zero Sample Reverse-Filtering:** Across all `698` annotated tablet faces in `tacume/maicubeda`, exactly `11` faces contain complete assyriologist polygonal wedge-level (`Wedgetype`) and character-level (`Character`) annotations (`>= 60` annotated wedges). Excluding the `3` reverse faces containing unannotated rolled cylinder-seal impressions (`HS_1001_06_back`, `HS_1002_06_back`, `HS_1010_06_back`) yields the deterministic `8`-face (`16`-image) corpus, ordered by raw `VirtualLight` SHA-256 (`tablet_01`..`tablet_08`). Each tablet's designated target sign is located on a single-row upper/mid register with `>= 26.9 px` bare-clay clearance to all exterior wedges (`char-vs-wedge-union bbox IoU = 0.792..0.898`).
- **Pinned Docker Verification (`Rule #10`):** `solution/solve.sh`, `authoring/independent_second_estimator_audit.py` (`--assets-dir` and `--workspace`), and `authoring/ablation_baselines.py` were all executed inside `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`).

---

## 3. Solvability Reason (`TASK_DESIGN.md §3.2`)

1. **Information source:** The `16` lossless stripped PNGs (`tablet_01_raking.png`, `tablet_01_relief.png` .. `tablet_08_raking.png`, `tablet_08_relief.png`, `830x953` to `999x1105` px, `9.54 MiB`, `0` sidecars) pair directional top-left raking illumination (exposing triangular stylus head-wall shadow/highlight dipoles while filtering shallow clay pits) with pixel-registered 3D multi-scale curvature relief (exposing shallow horizontal and azimuth-aligned trough floors washed out under single-azimuth raking light).
2. **Extraction & derivation:** Fusing both registered views separates 3D triangular stylus wedge impressions from horizontal register-ruling grooves, cracks, and erosion pits without any Sumerian language knowledge, classifying all `1,344` wedges into geometric `PaleoCodage` classes `vertical` (`a`), `horizontal` (`b`), `oblique` (`c, d, e, f`), and `Winkelhaken` (`w`), while indexing top-to-bottom rows and left-to-right sign islands isolates each designated target sign's tight wedge-union bounding box `[x_min, y_min, x_max, y_max]` and constituent wedge count.
3. **Independent pure-pixel dual estimators & perturbation stability (`vle-pinned-cv413:latest`):** Both `solution/solve.sh` (Estimator #1) and `authoring/independent_second_estimator_audit.py` (Estimator #2) derive all 48 outputs strictly from the 16 raw PNG pixels with **zero hardcoded tables** and **zero imports of `authoring/_maicubeda_human_annotations.py` or `tests/gt.json` during estimation**.
   - **Estimator #1 (`solution/solve.sh`, spatial domain):** Spatial Gaussian background removal, row-sharpness deskewing, horizontal thin-groove ruling suppression, 3-scale asymmetric photometric-dipole wedge-head matched filter bank + behind-head physical step test, EDT scale-adaptive elliptical NMS, and column-energy valley sign localization -> `maxV=26.8%`, `maxH=26.2%`, `maxO=26.8%`, `|dW|<=10`, `|dSW|<=2`, `IoU=0.679..0.950` (`8/8`, `reward=1`); under `1-px` translation + Gaussian blur (`sigma=0.45`): `maxV=31.7%`, `maxH=27.4%`, `maxO=34.1%`, `|dW|<=9`, `|dSW|<=3`, `minIoU=0.679` (`8/8`, `reward=1`).
   - **Estimator #2 (`authoring/independent_second_estimator_audit.py`, frequency + differential ray domain, zero shared code):** 2D FFT radial bandpass + angular-spectrum ruling peak detection & directional spectral notch, multi-scale Difference-of-Gaussians (DoG) 3D cavity-apex detection, vectorized 12-direction polar ray-profile shaft casting, and independent FFT-notched Gaussian KDE row & sign-island localization -> `maxV=32.1%`, `maxH=39.4%`, `maxO=51.7%`, `|dW|<=15` (`<=11` on `02..08`), `|dSW|<=3`, `IoU=0.610..0.924` (`8/8`, `reward=1`); passes `8/8` (`reward=1`) under both `1-px` translation + Gaussian blur (`sigma=0.45`, `minIoU=0.620`) and `±5%` apex threshold perturbation (`thr=0.95, 1.05`).
   - **Calibrated tolerances & global uniqueness:** Tolerances (`V: ±max(6, 0.35*gt)`, `H: ±max(6, 0.45*gt)`, `O: ±max(6, 0.52*gt)`, `W: ±max(11, 0.52*gt)`, `target_sign_bbox IoU >= 0.60`, `target_sign_wedge_count ±3`) reflect the measured pure-pixel physical floor while preserving `max_180deg_rot_iou = 0.065 <= 0.10` and rejecting `28/28` `S_8` tablet transpositions (`reward = 0`). All 48 ground-truth target values in `tests/gt.json` remain 100% unmodified human assyriologist ground truth from `MaiCuBeDa`.

---

## 4. Raw & Sanitized Asset SHA-256 Inventory (`9.54 MiB`, 40 Hashes)

| Tablet (`Upstream ID`) | Res | Raw `VirtualLight` SHA-256 | Raw `heidIcon` Relief SHA-256 | Raw `MaiCuBeDa` JSON SHA-256 | Sanitized `*_raking.png` SHA-256 | Sanitized `*_relief.png` SHA-256 | Wedges (`V/H/O/W`) | Target (`nw`, `bbox`) |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `tablet_01` (`HS_1002_03_front`) | `999x1105` | `0601c710bb03fa80ee5b667fb0aa55bdee08b335f9044940117d91d828796568` | `8ecad95934dc1aa7d691942a20594dbc27af739da4eb5f8d5370854b4a3f75c1` | `9a28052c6a443e14a868ccf1298bed8ca743bd2a2980f06e838be60fb6c9bc92` | `151f68e9f4415dab1c88d0ab7bbd35e764682bd62da37e31bd64ac58fad7db21` | `423587a3a1f317f0268abe54a4843bba56c2b52c8fb9a2c9bd4e3f8397256382` | `216` (`60/85/40/31`) | `L2:S1` (`7`, `[86.6,202.0,223.9,416.6]`) |
| `tablet_02` (`HS_1010_03_front`) | `830x953` | `177fb30765c19559f0baa62e2bb5f30f64c3233df97419ee2605ac82acda582e` | `59dad5085b538e1faffe5e8b5cbc3c176fc927ce07a70105a75c9e112cceb6a0` | `9b482ba8dd167ab0970803aff1f0661b56ce9a6a5c8ba7b6c908ef78670dd9ac` | `f4993b0992f015b254d386eafe22518ffae1c99cd12d5fe04afd1b2313961f3e` | `ec94a9663baf22851eebe97391454dcb5fead11aa2d393d7b0406ca1da469459` | `126` (`47/48/27/4`) | `L1:S2` (`11`, `[158.4,63.9,335.7,226.6]`) |
| `tablet_03` (`HS_1014_03_front`) | `928x956` | `1c5687c6785a26c8a103c733cc28b00678ceee7759c1614d168b739a3497b8ac` | `b7cb8cf46af6b11b9be481d7f5d348186cc18e80c8fc2b7075181a6393a6a5c7` | `4bb930d27da093499099bbe54fa66f568d2af00822a106ef722d20b0c529d49d` | `66fe9f2824fb913107026d8b71cf051610fe5f11961b13467163ea50035b8b34` | `27fb9d96c1acd12b3c478694a37b9b766b0a0daf98c70c62d6b797bf2065f8a3` | `116` (`45/44/21/6`) | `L4:S3` (`11`, `[583.2,610.2,881.4,810.2]`) |
| `tablet_04` (`HS_1006_03_front`) | `919x1044` | `26ced9f180b3c1870740e479fec4c0709eff495243eb3452db107d822b5e7ee8` | `be57661aad6650b7466aac06ce4b46ef6b3ed5957e263aed7d5b540b3d620245` | `bcb773de4d053676c25619d2db436945a5cc3ce7f2cb0e8097f4fbae668cba91` | `f443dc458e1dc13c7ce11d53f3816e5280f83291f00e69afcc563f35b11256a7` | `dd026dec71b98ebb1da322729eda755405dee16e28f7527ddd4afcf0a6e7c036` | `133` (`45/52/29/7`) | `L3:S1` (`7`, `[63.4,357.8,327.0,546.0]`) |
| `tablet_05` (`HS_1001_03_front`) | `894x1027` | `5ffff9692d55c438d38c5556efdebc765ba0f7130efc721c0bd476246358c64a` | `08ac2d60600ea134100a4f84af736f4170ff32efda560f81be563d8f8072b490` | `e1781b5d9f202c2486417b79d3cb1ed18ae55d85f163768c1e5ad47e3032b5a8` | `ebd6ce850d80c65fd4b6b9f6552f96c47b9e8cd1f4707c072b97f300a84bc888` | `b3b060cc4becaa6e9cceaf94798b0f4eec3b47f6406cec6afb500221a37f03fb` | `150` (`41/59/40/10`) | `L5:S2` (`9`, `[217.8,632.5,448.7,774.3]`) |
| `tablet_06` (`HS_1006_06_back`) | `919x1044` | `86189eef2273d43da2d5fe0d840edd3bf6dfd79f218b22e5c92083ffa4763be0` | `410c7ffd531c54c555834d75c41d5b7882677832c0ccf92b479324296827bb3e` | `50029440219a633f2d5065dd942467e8bb6a765ba77a3bd87a24e93cae44db6c` | `0b9dbe36e3a269af562b561cc187ec75c981ff46d33b34e16bae3bc6dda675f2` | `1cd2be6de0aac1be64d90b823b0640150a97c82bfc0e1c1c345d63c5bc781a8f` | `230` (`56/112/41/21`) | `L1:S1` (`9`, `[34.9,12.8,279.8,131.9]`) |
| `tablet_07` (`HS_1013_03_front`) | `982x1075` | `a7de16fc6d71cc8b11db7d9910219ffa4d67176821a0f261575aa258b95f8222` | `7239b86f82c36782fdf590ac147f378a2e895d0e6d2c50558e03d2f3bcf23df9` | `0ecb8a795448d3daa2b0cd6eae916e5be8a5facc2b03f1e12f47a30674637b43` | `51066ecfae8bdfe4ead1f59a5e2057e2bf1a532cad4d16f233e676941afcb834` | `a2e9d6c3e36b7324120e871367c912242bf4873f8e0478b4622bb2f490c78d37` | `185` (`57/84/37/7`) | `L3:S2` (`9`, `[251.6,352.9,489.8,502.9]`) |
| `tablet_08` (`HS_1013_06_back`) | `982x1075` | `b1c77aeeeac211841e472ffff8200982531026284ce26ee6d85c63a0166a9197` | `d9ebf2e47b88550d3c29d4cce53c877ed229549fe69ce93668022d46b0ba43d6` | `4bbbc68ee6301e5a500bc3f861dbd6c692ec44b7d109e8e755ba0875c7bc8844` | `9fef1088f845e9e42570d3b00bf2665951d73bab80c017a0b18e1204cd0b4d58` | `f9bf7135bfdcc81a7d03488a5437ff2cfe13606b9438a753234cc29978525c00` | `188` (`71/66/33/18`) | `L4:S2` (`12`, `[193.1,455.8,514.0,598.5]`) |

---

## 5. Classical CV & Anti-Shortcut Ablation Summary (`authoring/ablation_baselines.py`)

Verified inside `vle-pinned-cv413:latest` under the calibrated physical tolerances:
- **Discrete random-guess probability:** `P_random <= 5.15e-30 << 0.05`.
- **Zero non-image sidecars:** `environment/assets/` contains strictly `tablets/tablet_01_raking.png`..`tablet_08_relief.png` (`16` PNGs).
- **4 Pure-Image Baselines (0-image prior, Otsu + `minAreaRect`, Adaptive Gaussian + PCA morphology, Raking Sobel + Canny/`HoughLinesP`):** all score `reward = 0` (`0/8` tablets exact).
- **Exact Decimal boundaries:** inclusive `IoU = 0.6000`, `+21/21.0`, `+3/3` pass (`reward = 1`); `IoU = 0.5999`, `+22/21.0`, and `+4/3` fail (`reward = 0`).

## 6. Frontier Model Self-Evaluation (`authoring/frontier_self_eval.json`)
- **Observed:** Airgapped `Gemini Carbon (High)` (`vle-pinned-cv413:latest`, `--network=none`, `1,538s`, `15` Python runs + `67` crops, `web_search=0`) wrote valid JSON and, re-scored under the calibrated physical tolerances, scores **`reward = 0` (`2/8` tablets passed, `6/8` failed, `37/48` subchecks)**:
  - `tablet_01`: FAIL (`V=37/60` [`-38.3%`]; `IoU=0.721`)
  - `tablet_02`: FAIL (`O=9/27` [`-66.7%`], `W=16/4` [`+12`], `sw=7/11` [`-4`]; `IoU=0.806`)
  - `tablet_03`: FAIL (`sw=6/11` [`-5`]; `IoU=0.898`)
  - `tablet_04`: PASS (`IoU=0.901`)
  - `tablet_05`: FAIL (`O=19/40` [`-52.5%`], `W=22/10` [`+12`]; `IoU=0.787`)
  - `tablet_06`: FAIL (`O=12/41` [`-70.7%`]; `IoU=0.907`)
  - `tablet_07`: PASS (`IoU=0.901`)
  - `tablet_08`: FAIL (`V=44/71` [`-38.0%`], `bbox IoU=0.554`, `sw=5/12` [`-7`])
- **Hypothesized:** Shadow-merged parallel vertical comb strokes, pitted-clay sign confusion, and raking-azimuth oblique-tail fade (collapsing obliques into `Winkelhaken`) defeat VLM + ad-hoc 2D CV even under physically calibrated dual-estimator tolerances.
