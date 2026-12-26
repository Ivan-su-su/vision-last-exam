# Provenance & Anti-Shortcut Audit — `trans-sonar-optical-registration-001`

## 1. Matrix Coverage
- **Domain:** `D06 Transportation & Aerospace`
- **Capability:** `I. Micro-Perception` (`0` tasks in `D06 × I. Micro-Perception × multi_image` in `v0.1`)
- **Modality:** `multi_image` (`21` stripped PNGs: `7` stereo optical pairs `640x480` + `7` polar multibeam imaging sonar scans `512x512`, `strict_zero_face`)

## 2. Upstream Dataset & License
- **Source:** OA-Stereo Opti-Acoustic Underwater Stereo Dataset (`ASGFDSgadsfgads/dave_sonar`, Cao et al., *IEEE RA-L*, 2025, DAVE underwater robotics platform).
- **License:** `CC-BY-4.0` (attributed in `NOTICE`).
- **Selection Criteria:** Seven spatially distinct ROV poses sampled across `scene1` (`0180`), `scene2` (`0010`, `0180`), `scene3` (`0025`, `0060`, `0430`), and `scene4` (`0600`), individually inspected to exclude any mannequin/diver figures (`strict_zero_face`) and verify crisp structural echoes and acoustic shadows with zero burned-in annotations.

## 3. Anti-Leakage & Anti-Shortcut Design
- **Non-trivial cross-modal derangement:** `station_01`..`station_07` map to `sonar_A`..`sonar_G` via a fixed-point-free permutation (`E, G, B, F, A, D, C`; `1 / 5040` random chance) with original scene/frame identifiers stripped.
- **Physical 3D opti-acoustic projection required:** Optical stereo frames and polar acoustic sonar scans share no pixel-level appearance; matching requires triangulating metric 3D structure from stereo disparity, transforming points via `inv(T_body_from_sonar) @ T_body_from_cam_left`, and projecting into sonar `(range, bearing)` polar coordinates (`min row/col diagonal margin >= +0.091` on ensemble-centered cross-modal residual correlation).
- **Ablation verification (`ablation_baselines.py`):** Missing output, malformed JSON, duplicate keys, boolean-as-number spoofing, non-bijective targets, and identity+constant guesses all score `reward = 0`.
