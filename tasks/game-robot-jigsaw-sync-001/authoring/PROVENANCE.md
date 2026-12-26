# Provenance & Asset Audit — `game-robot-jigsaw-sync-001`

## Source Dataset
- **Dataset:** Unitree G1 Dex1 Jigsaw Puzzle (`unitreerobotics/G1_Dex1_Jigsaw_Puzzle`)
- **Platform:** Hugging Face Datasets (`https://huggingface.co/datasets/unitreerobotics/G1_Dex1_Jigsaw_Puzzle`)
- **License:** Apache License 2.0 (`Apache-2.0`)
- **Physical Capture:** Real Unitree G1 humanoid robot performing bimanual tabletop wooden jigsaw-puzzle assembly with synchronized `head_stereo_left` and `wrist_left` RGB cameras (`640x480`).

## Selected Episodes & Anonymized Mapping

| Shuffled Wrist Clip | Parent Head Clip | Source Episode | Head Window (s, in `file-000.mp4`) | True `start_frame` (`15 fps`) |
| :--- | :--- | :---: | :---: | :---: |
| `wrist_A` | `head_05` | `episode 5` | `[372.13, 382.13]` | `58` (`3.87 s`) |
| `wrist_B` | `head_03` | `episode 4` | `[297.40, 307.40]` | `38` (`2.53 s`) |
| `wrist_C` | `head_06` | `episode 6` | `[445.57, 455.57]` | `74` (`4.93 s`) |
| `wrist_D` | `head_01` | `episode 3` | `[221.93, 231.93]` | `10` (`0.67 s`) |
| `wrist_E` | `head_04` | `episode 1` | `[79.37, 89.37]` | `46` (`3.07 s`) |
| `wrist_F` | `head_02` | `episode 0` | `[12.00, 22.00]` | `22` (`1.47 s`) |

## Privacy, Metadata Hygiene & Anti-Shortcut Audit
- **Face & PII Check (`strict_zero_face`):** Extracted mid-frames from all 6 head and 6 wrist MP4s were visually audited via image viewer; zero human faces or personally identifiable markers appear in any frame.
- **Audio & Metadata Stripping:** All 12 H.264 MP4s (`640x480`, `15 fps`, CRF 21) were encoded cleanly with `-an -map_metadata -1 -fflags +bitexact` and verified via `ffprobe` to contain 1 video stream and 0 audio streams.
- **Anti-Shortcut Guarantees:** Fixed-point-free permutation across `wrist_A..F` and widely spaced ground-truth offsets (`10..74` frames) prevent identity-order, constant-offset, or single-frame appearance shortcuts (verified in `authoring/ablation_baselines.py`).
