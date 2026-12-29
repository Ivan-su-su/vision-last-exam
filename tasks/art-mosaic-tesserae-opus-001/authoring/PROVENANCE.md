# Provenance — `art-mosaic-tesserae-opus-001`

## Executive Summary
- **Slot & Novelty:** `D10 Arts & Media` x `II. Hyper-Capacity` x `multi_image` (only `1` `D10 x II. Hyper-Capacity x multi_image` task in `v0.1` [`art-origami-crease-001`], `0` mosaic tasks; `7,346` tesserae across `10` mosaics).
- **Pinned Docker:** `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`).
- **Objective GT:** Human-annotated `ckapelonis02/mosaics-images` (`MIT` license, Kapelonis et al. 2025, IEEE IST / `arXiv:2512.18406`; `10` EXIF-stripped bit-exact RGB JPEGs, `5.30 MiB`, `0` sidecars, `strict_zero_face`).
- **Solvability:** `solve.sh` & zero-shared-code `independent_second_estimator_audit.py` reconcile `7,346/7,346` tesserae `1-to-1` (`reward=1`, `<=0.482x` tol vs. GT, `0` set flips & `<=0.231x` tol at `+-15%`, min `S_10` swap `2.59x` tol).
- **Eval:** Random `<=2.9e-39`; Otsu/Adaptive/Canny `0/10`. Airgapped `Gemini Carbon (High)` (`3,582s`, `web_search=0`) scored **`reward = 0`** (`2/10` exact, `8/10` failed; `3/3` `cohort_summary` exact).

---

## 1. Authoritative Human-Annotated Source & Permissive Open License

- **Dataset Title:** *Mosaics Images Dataset (`ckapelonis02/mosaics-images`)*
- **Authors:** Charilaos Kapelonis, Marios Antonakakis, Konstantinos Politof, Aristomenis Antoniadis, and Michalis Zervakis (Technical University of Crete)
- **Public Repository:** `https://huggingface.co/datasets/ckapelonis02/mosaics-images`
- **Peer-Reviewed Publication:** Kapelonis, C., Antonakakis, M., Politof, K., Antoniadis, A., & Zervakis, M. (2025). *"Automated Mosaic Tesserae Segmentation via Deep Learning Techniques."* *2025 IEEE International Conference on Imaging Systems and Techniques (IST)* / `https://arxiv.org/abs/2512.18406`.
- **License:** **`MIT` License** (explicitly declared in repository `README.md` `license: mit` and dataset card `license:mit`).
- **Zero-Face Policy (`strict_zero_face`):** Visually verified across all 10 panels (animal/bird/insect motifs and architectural stone pavements only; `0` human faces).

---

## 2. Deterministic Non-Reverse-Filtered Cohort Selection & Pinned Docker Verification

- **Deterministic Selection Rule (`0` reverse-filtering):** From all 19 upstream image-mask pairs in `ckapelonis02/mosaics-images`, we selected every high-resolution panel (`min(W, H) >= 800 px`) passing single-tessera mask integrity (`max_component_area / median_unclipped_area <= 8.0`, excluding masks with multi-tessera fused annotation defects) and hyper-capacity density (`unclipped_tessera_count >= 100`), yielding exact `10` panels (`7,346` unclipped tesserae across `101..1,796` tesserae/panel).
- **Lossless JPEG Segment Sanitization (`100%` Bit-Exact RGB):** EXIF/XMP/IPTC/comment segments (`APP1..APP13`, `APP15`, `COM`) were stripped directly from the JPEG marker stream without re-encoding (`5.30 MiB` total), preserving **100% bit-exact decoded RGB pixel arrays** in both `Pillow` and `OpenCV`, and shuffled deterministically (`seed = 20261231`).
- **Pinned Docker Verification (`Rule #10`):** `solution/solve.sh`, `authoring/independent_second_estimator_audit.py`, and `authoring/ablation_baselines.py` were executed inside `vle-pinned-cv413:latest` (`python:3.11-slim`, `numpy==2.2.6`, `scipy==1.15.2`, `pillow==11.1.0`, `opencv-python-headless==4.13.0.92`) on both `environment/assets` and `/workspace`.

---

## 3. Solvability Reason (`TASK_DESIGN.md §3.2`)

1. **Information source:** The 10 native high-resolution RGB JPEGs (`/workspace/mosaic_01.jpg`..`/workspace/mosaic_10.jpg`, `831..2560 px`, `5.30 MiB`, `0` sidecars) preserve every individual stone/glass tessera boundary, interstitial lime/sand/cement mortar seam, 4-fold *andamento* course layout, and raw RGB stone albedo distribution across polychrome *opus musivum / vermiculatum*, *opus regulatum / tessellatum*, and *opus palladianum*.
2. **Extraction & derivation:** Segmenting 4-connected tessera instances ($A_k \ge 25\text{ px}^2$) from the interstitial mortar bed, filtering unclipped interior tiles ($\ge 3\text{ px}$ border clearance), measuring interior window packing $[3, W-3) \times [3, H-3)$, computing principal pixel-covariance aspect ratios $\sqrt{\lambda_{1,k}/\lambda_{2,k}}$, evaluating 4-fold bounding-box course alignment $R_4 = \frac{1}{N}|\sum_{k=1}^N e^{i4\theta_k}|$ (`cv2.minAreaRect`, invariant modulo $90^\circ$), and measuring $3\times 3$-eroded interior BT.601 luminance interquartile range $\operatorname{IQR}(Y)$ uniquely recovers every field.
3. **Uniqueness & tolerance:** `authoring/independent_second_estimator_audit.py` (custom row-run Disjoint-Set Union-Find 4-CC labeler + Sheppard $+1/12$ analytic moments + Euclidean `distanceTransform` core photometry + Douglas-Peucker polygon-edge 4th harmonic $R_4$; `0` shared code with `solve_mosaic.py`) reconciles `7,346/7,346` unclipped tesserae `1-to-1` (`max <= 0.482x` tol vs. GT, raw-RGB Sobel boundary contrast Welch $t = 115.51, p < 10^{-100}$, `0` discrete cohort-set flips and `<= 0.231x` max tol shift under `+-15%` perturbation), while every $S_{10}$ swap misses by `>= 2.587x` tol.

---

## 4. Raw & Sanitized Asset SHA-256 Inventory (`5.30 MiB` Total)

| Asset | Upstream Panel (`ckapelonis02/mosaics-images`) | Resolution | Raw `.jpg` SHA-256 | Human Mask `.png` SHA-256 | Sanitized `.jpg` SHA-256 | `N` / `pack` / `AR` / `R4` / `IQR` |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| `mosaic_01.jpg` | `images/chicken.jpg` | `1425x1024` | `95562ed083c3eccf0689d99b2d2c7bcbe9896ce91203b97c3b9ad0bbe7e6771d` | `898815016339a5038eb096d5060c52aadd7a3d6e63a722d4485a6cdcc5ad4ab6` | `0b8dd20b9bf210254b8087b924f3f84c49e8afa43c6a0b893f94d21759fcedbc` | `797 / 0.7666 / 1.2428 / 0.1875 / 70.77` |
| `mosaic_02.jpg` | `images/pattern_6.jpg` | `2048x834` | `bddc0db503721a950829f27e84728e5533c49627777755492577fcde71d19210` | `650889f8ecb139c9c27c8283f4e1b89a2cf40a163764011dede32a788105ff2e` | `bddc0db503721a950829f27e84728e5533c49627777755492577fcde71d19210` | `356 / 0.6947 / 1.2786 / 0.9224 / 7.66` |
| `mosaic_03.jpg` | `images/pattern_8.jpg` | `2048x837` | `5da02d8a26acf8233206bcfa28060ff7303d2cea7854e05e9be0e104cb88ec22` | `8f8b00fc723a612bcf7432fbb131300a847ceabde51f6502866c60287a7feb7c` | `5da02d8a26acf8233206bcfa28060ff7303d2cea7854e05e9be0e104cb88ec22` | `345 / 0.7399 / 1.1319 / 0.9808 / 11.80` |
| `mosaic_04.jpg` | `images/pattern_5.jpg` | `2048x836` | `9512f509838dc0015fe796ef96e5d7c5bed8384caafcc217e421528b168cf454` | `4d711e17b08e809c18493fa0b8b3de5ab8772419a1917d476ea5d959d072e080` | `9512f509838dc0015fe796ef96e5d7c5bed8384caafcc217e421528b168cf454` | `934 / 0.7746 / 1.1874 / 0.9616 / 11.93` |
| `mosaic_05.jpg` | `images/pattern_7.jpg` | `2048x834` | `b0eaaf6f815ea411fb805882897ce7cab4d0fdf3d73db61ad5d1d9805dd3d80d` | `36d2ebba32cc123ede92a863023a2a1e528652e2cd4110cfe4ad1bd8b46b9cd9` | `b0eaaf6f815ea411fb805882897ce7cab4d0fdf3d73db61ad5d1d9805dd3d80d` | `394 / 0.7533 / 1.6129 / 0.3352 / 14.38` |
| `mosaic_06.jpg` | `images/duck_2.jpg` | `2542x2560` | `57ff8a96c27749d8cddc3d16adca31fb01e7e9cdc62e504a3181230dbb9d5024` | `f8d5391fc2c0a34df235fd5b26b20b37af4693a7db4a21655237b037efd82479` | `08b12d9e2ade3cafa202e02fff7ed6c5e0f56920ede311bbc32e263becbf950e` | `1437 / 0.7520 / 1.1385 / 0.3156 / 74.42` |
| `mosaic_07.jpg` | `images/pattern_10.jpg` | `2048x831` | `448cd5a8051fed75f83aa35f888d31aaf687f9fc07541ffa316e0e7396040d49` | `081bed100d030ea9a9e1c88602d6f2afe23bef399f83c0dced19599451c7c71a` | `448cd5a8051fed75f83aa35f888d31aaf687f9fc07541ffa316e0e7396040d49` | `101 / 0.6742 / 1.5176 / 0.1151 / 21.90` |
| `mosaic_08.jpg` | `images/butterfly.jpg` | `1575x1574` | `c20339fa4e2e486a92b50fb76a57269cf2b60485771eb823ab7df9c98a17c700` | `3911ea2fcc661002b72e70098df9532dedde54bc086cd6644a9bd03595ba723b` | `83fa80dcdd87bb9be4f98a06ba0dee336567cbf48f57dc091d41559159b7bff1` | `1796 / 0.7150 / 1.0663 / 0.2703 / 90.78` |
| `mosaic_09.jpg` | `images/pattern_9.jpg` | `2048x835` | `dba76d9d24f162fa242fc7aa6f49de0cfdedfeac62a4e8e0c93925895aebda1b` | `0fa96fa4029d52c370aeee9aa222a73cf2ff27c4a4533e646b234a0657712d2f` | `dba76d9d24f162fa242fc7aa6f49de0cfdedfeac62a4e8e0c93925895aebda1b` | `277 / 0.7583 / 1.2790 / 0.5894 / 21.60` |
| `mosaic_10.jpg` | `images/pattern_3.jpg` | `2048x837` | `7a6484cc6bcfecdcef1d8a068385ddff6ca08b067a75647e01c2b65a09de9220` | `f3e49a2c1ba426d757155ce2fc877005a736c5c5dffa758ba659a7f334d82d91` | `7a6484cc6bcfecdcef1d8a068385ddff6ca08b067a75647e01c2b65a09de9220` | `909 / 0.8321 / 1.2188 / 0.8064 / 4.00` |

---

## 5. Classical CV Segmentation Ablations (`authoring/ablation_baselines.py`)

Verified inside `vle-pinned-cv413:latest`:
- **Random-guess probability:** `P_discrete_sets = 9.54e-7 << 0.05` (`P_joint <= 2.90e-39`).
- **Blind Constant, Global Otsu + MorphOpen, Gaussian Adaptive Threshold, and Canny Grout-Edge Split baselines:** all score `reward = 0` (`0/10` mosaics pass all metrics; polarity inversion on dark tesserae, iso-luminant lime mortar merging, and intra-tile marble vein / travertine fracture splitting collapse classical OpenCV segmenters).
- **Global $S_{10}$ uniqueness:** Every directed pairwise panel swap misses GT by `>= 2.587x` tolerance (`>= 2.5x`).

---

## 6. Frontier Model Self-Evaluation (`Gemini Carbon (High)`)

- **Observed (`authoring/frontier_self_eval.json`, `reward = 0`, `2/10` exact):** Airgapped `Gemini Carbon (High)` (`--network=none`, `web_search=0`, `3,582s`, `123` steps, `41` crop reads + `23` Python runs) used LAB/RGB mortar modeling, `tophat`/`blackhat` joints, and 4-CC watershed, passing `3/3` `cohort_summary` fields (`total=7,427` vs. `7,346`; polychrome & rectilinear IDs exact) and `2/10` panels (`04/08`), failing `8/10` (`count` `5/10` [vein split `01`: `897/797`; merges `06`: `1343/1437`, `05`: `364/394`], `packing` `3/10` [`4.02x` tol on `10`], `AR` `6/10`, `R4` `8/10`, `IQR` `7/10`).
- **Hypothesized:** Iso-luminant grout, dark-tile polarity inversion, and stone veins defeat non-learned CV + VLM budgets.
