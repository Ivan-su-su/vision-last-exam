# Provenance & Anti-Shortcut Audit — `trans-spacecraft-pose-001`

## 1. Matrix Coverage
- **Domain:** `D06 Transportation & Aerospace`
- **Capability:** `III. Super-Decoding` (calibrating 6-DoF relative spacecraft attitude slew, metric range, and radial motion from unannotated deep-space optical captures)
- **Modality:** `multi_image` (`0` tasks in `D06 × multi_image` in `v0.1`; `12` stripped `1920x1200` 8-bit grayscale PNG images, `strict_zero_face`)

## 2. Upstream Dataset & Objective Ground Truth Provenance
- **Source:** SPEED+ (*Next-Generation Spacecraft Pose Estimation Dataset*, Park et al., *IEEE Aerospace Conference*, 2022, DOI: `10.1109/AERO53065.2022.9843439`), Stanford Digital Repository DOI `10.25740/wv398fc4383`, hardware-in-the-loop TRON `lightbox` and `sunlamp` testbed captures of a physical 1:2-scale Tango spacecraft mock-up.
- **Objective GT Origin:** Ground-truth 3D attitude quaternions $q \in SO(3)$ and metric camera-to-body-origin translations $r \in \mathbb{R}^3$ originate directly from Stanford SLAB's calibrated 10-camera Vicon optical motion-capture metrology & robotic gantry telemetry (`< 0.1°` rotational accuracy, `< 2 mm` positional accuracy).
- **License:** `CC-BY-NC-SA-4.0` (attributed in `NOTICE`).
- **Selection Criteria:** Six disjoint deep-space maneuver pairs (`3` approaching, `3` receding) filtered to pure black deep-space backgrounds (`border p75 < 46, p90 < 52`, manually inspected with zero synthetic Earth cloud backgrounds), pairwise reference attitude separation `>= 57.8°`, relative 3D slews spanning `7.86°–18.73°`, and radial range shifts spanning `0.37–1.21 m`.

## 3. Anti-Leakage & Anti-Shortcut Design
- **Non-trivial derangement:** Target IDs (`target_A`..`target_F`) are assigned via a fixed-point-free permutation (`ref_01->D, ref_02->F, ref_03->B, ref_04->E, ref_05->A, ref_06->C`) with original `imgXXXXXX` filenames completely removed.
- **Hard visual distractors:** Two distinct lightbox pairs (`ref_01` and `ref_06`) both view the solar-array face of the Tango mock-up, while `ref_02 -> target_F` features moving direct-collimator sunlamp cast shadows across a near-coplanar white spacecraft face.
- **Balanced radial directions & non-trivial scale:** Exactly `3` approaching and `3` receding maneuvers ensure constant-guess and identity-permutation baselines score `reward = 0` (verified in `ablation_baselines.py`, together with exact `Decimal` inclusive boundary preservation and 351-digit integer overflow safety).
- **Metadata stripped:** All 12 images are re-encoded as stripped 8-bit grayscale PNGs with zero EXIF or PNG text chunks (`13.90 MiB` total, well below the `30 MiB` Git cap) and verified via `scripts/validate_tasks.py`.

## 4. Solvability Reason (`TASK_DESIGN.md §3.2`)
1. **Decisive visual cues:** Across the 6 reference views (`references/ref_01..06.png`) and 6 shuffled target views (`targets/target_A..F.png`), rigid 3D spacecraft structural features—solar-panel perimeter corners, off-plane antenna booms, A-frame trusses, and the launch-adapter ring—carry calibrated perspective foreshortening and parallax cues when undistorted via `/workspace/camera.json` (`1920x1200`, `f ≈ 2988.5 px`, 5-parameter Brown-Conrady distortion) and anchored by scalar `ref_range_m` in `/workspace/navigation_prior.json`.
2. **Extraction & derivation chain:** Undistorting all 12 frames, matching rigid structural keypoints while rejecting periodic solar-cell grid aliases and moving sunlamp shadow edges, and decomposing calibrated two-view Essential/Homography geometry with off-plane 3D chirality checks uniquely recovers the `6!` bijective pairing, geodesic 3D attitude slew $\Delta\theta = 2\arccos(|\langle q_{\text{ref}}, q_{\text{tgt}}\rangle|)$, and apparent angular scale ratio converting `ref_range_m` into `target_range_m` and `radial_motion`.
3. **Uniqueness & tolerance justification:** Cross-pair structural distinctness enforces an unambiguous `6!` assignment margin, while the reference solver achieves `<= 1.6°` rotational error and `<= 0.11 m` range error against Stanford TRON Vicon laser/mocap ground truth—comfortably inside the `<= 4.0°` and `<= 0.30 m` inclusive pass tolerances while rejecting planar-branch flips (`~5.8°` error) and uncompensated surface-plane scale biases.

## 5. Frontier Model Self-Evaluation (`TASK_DESIGN.md §2.2`)
- **Model & Setting:** `Gemini Carbon (High)`, strictly airgapped (`web_search = 0`, Docker `--network=none`, isolated `/workspace` with zero access to `tests/` or `solution/`). Full prediction and verifier report are archived in `authoring/frontier_self_eval.json`.
- **Outcome:** **`reward = 0`** (`valid_format = true`, `continuous_score = 0.958333`: `6/6` bijective matches, `6/6` radial motion directions, `6/6` metric ranges within `<= 0.097 m`, `5/6` rotations).
- **Failure Attribution:** Genuine 3D geometric/photometric failure on `ref_02 -> target_F` (`pred = 4.0939°` vs. `GT = 9.8496°`, error `5.7557° > 4.0°`): moving collimator sunlamp cast shadows inside the spacecraft's glossy near-coplanar white wall combined with planar homography dual-branch ambiguity misled the agent's two-view bundle adjustment onto the spurious `~4.1°` branch.
