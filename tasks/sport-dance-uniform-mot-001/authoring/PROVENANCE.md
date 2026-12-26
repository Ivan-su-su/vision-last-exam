# Provenance & Asset Audit — `sport-dance-uniform-mot-001`

## Source Dataset
- **Dataset:** DanceTrack (`noahcao/dancetrack`, CVPR 2022)
- **Platform:** Hugging Face Datasets (`https://huggingface.co/datasets/noahcao/dancetrack`)
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`)
- **Face Policy:** `public_video_exception` — DanceTrack consists of public stage and dance-studio performances released under CC-BY-4.0 specifically for uniform-appearance multi-object tracking evaluation.

## Selected Excerpts & Anonymized Mapping

| Task Clip ID | Upstream Sequence & Frame Range | Athletes (`k`) | Frames (`20 fps`) | Duration | Horizontal Crossovers | Final L-to-R Order (`A1..Ak`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `formation_01` | `val/dancetrack0030` (`906..981`) | 6 | 76 | 3.80 s | 5 | `["A2", "A3", "A5", "A1", "A4", "A6"]` |
| `formation_02` | `val/dancetrack0058` (`61..161`) | 7 | 101 | 5.05 s | 4 | `["A2", "A3", "A4", "A5", "A1", "A6", "A7"]` |
| `formation_03` | `val/dancetrack0010` (`111..211`) | 6 | 101 | 5.05 s | 4 | `["A1", "A3", "A2", "A4", "A6", "A5"]` |
| `formation_04` | `val/dancetrack0097` (`231..331`) | 4 | 101 | 5.05 s | 3 | `["A2", "A1", "A3", "A4"]` |

## Hygiene, Audio Removal & Anti-Shortcut Verification
- **Audio & Container Stripping:** All 4 clips were encoded cleanly at `960x540`, `20 fps` H.264 with `-an -map_metadata -1 -fflags +bitexact` and verified via `ffprobe` to contain exactly one video stream and zero audio streams.
- **Visual Audit:** Extracted mid-frames from all 4 exported MP4s were inspected via image viewer to verify crisp motion, uniform/matching outfits, and zero ground-truth bounding boxes or ID overlays burned into any frame.
- **Anti-Shortcut Guarantees:** Only frame-0 start boxes (`A1..Ak`) and non-trivially shuffled final-frame boxes (`B1..Bk`) are provided (zero intermediate frame detections). Identity ordering, nearest-box endpoint matching, and static start-vs-end Lab color-histogram matching all fail (`reward = 0`) in `authoring/ablation_baselines.py`.
