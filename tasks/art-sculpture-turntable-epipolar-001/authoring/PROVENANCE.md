# Data Provenance & Construction Log — `art-sculpture-turntable-epipolar-001`

## Upstream Source
- **Platform:** HuggingFace Datasets (`steren/wooden-sculpture`)
- **License:** `CC-BY-4.0` (verified in HuggingFace dataset card metadata `cardData.license = cc-by-4.0`).
- **Capture Hardware (from upstream EXIF prior to stripping):** Google Pixel XL (`4048 × 3036` sensor downsampled to `1012 × 759` in upstream archive, `26 mm` 35mm-equivalent focal length $\Rightarrow f_{\text{px}} = 760.17\text{ px}$).
- **Face / Privacy Policy:** `strict_zero_face` (all 10 source frames and exported `700 × 500` central sculpture crops visually audited; frames containing distant mirror reflections in the later lower-elevation orbit were rejected, and the fixed `[156:856, 130:630]` crop removes all background corner labels/clutter).

## Selected Orbital Sequence & Irregular Step Schedule
10 monotonic elevated walk-around photographs (`MVIMG_20180809_200203.jpg` .. `200219.jpg`, omitting `200206.jpg` to create a genuine `43.7°` irregular multi-step angular jump between station 1 and station 2 over the `217.5°` total rotation arc) were cropped with a shared fixed central window `[156:856, 130:630]` (`700 × 500`, calibrated principal point `cx = 350.0, cy = 249.5`), stripped of all EXIF/timestamps, and mapped via a fixed-point-free permutation:

| Station | Source Photograph | Workspace Asset | Step Angle (deg) | Crop Inliers | GT Cumulative Progress |
|---:|---|---|---:|---:|---:|
| 0 | `MVIMG_20180809_200203.jpg` | `anchor_start.jpg` | — | — | `0.0000` |
| 1 | `MVIMG_20180809_200205.jpg` | `views/view_F.jpg` | 28.79 | 98 | `0.1324` |
| 2 | `MVIMG_20180809_200208.jpg` | `views/view_C.jpg` | 43.66 | 40 | `0.3331` |
| 3 | `MVIMG_20180809_200209.jpg` | `views/view_H.jpg` | 20.43 | 129 | `0.4270` |
| 4 | `MVIMG_20180809_200211.jpg` | `views/view_A.jpg` | 22.54 | 122 | `0.5307` |
| 5 | `MVIMG_20180809_200212.jpg` | `views/view_G.jpg` | 20.69 | 101 | `0.6258` |
| 6 | `MVIMG_20180809_200214.jpg` | `views/view_D.jpg` | 22.91 | 55 | `0.7312` |
| 7 | `MVIMG_20180809_200216.jpg` | `views/view_B.jpg` | 22.08 | 68 | `0.8327` |
| 8 | `MVIMG_20180809_200217.jpg` | `views/view_E.jpg` | 18.09 | 88 | `0.9159` |
| 9 | `MVIMG_20180809_200219.jpg` | `anchor_end.jpg` | 18.30 | 94 | `1.0000` |

## Ground Truth Calibration & Anti-Shortcut Verification
- **Ground-Truth Calibration:** Computed from full-resolution native `1012 × 759` frames via calibrated SIFT + `cv2.findEssentialMat` + `cv2.recoverPose` (`total = 217.48°`).
- **Crop Invariance:** Reference solver operating solely on the stripped `700 × 500` assets recovers **8 / 8 exact trajectory order** (Hamiltonian log-inlier gap `+2.206`) and **`max_progress_abs_error = 0.0164`** (`<= 0.055` tolerance, 3.3× margin).
- **Shortcut Ablations (all score `reward = 0`):** Oracle order + uniform `k / 9` spacing (`max_err = 0.1109 > 0.055`), Pixel-L2 TSP + pixel-distance integration (`max_err = 0.0675 > 0.055`), reversed order, alphabetical order, malformed/duplicate JSON, and boolean-as-number payloads.
