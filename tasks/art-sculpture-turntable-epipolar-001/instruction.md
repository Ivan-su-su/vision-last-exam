# Carved Wooden Sculpture Multi-View Epipolar Trajectory & Angular Progress Reconstruction

## Objective
You are given **10 calibrated, EXIF-stripped photographs** captured along a monotonic, **irregularly spaced** orbital camera walk-around around a hand-carved wooden sculpture (`700 × 500` RGB JPEGs):
- `anchor_start.jpg` — station `0` (orbital progress $s = 0.0$);
- `anchor_end.jpg` — station `9` (orbital progress $s = 1.0$);
- `views/view_A.jpg` through `views/view_H.jpg` — the **8 intermediate stations** shuffled via a non-trivial permutation, with all EXIF metadata, timestamps, and original filenames completely removed.

Calibrated pinhole camera intrinsics (`fx, fy, cx, cy`) are provided in `/workspace/manifest.json`.

Your task is to:
1. Reconstruct the exact **8-view spatial trajectory order** (`ordered_views`) moving continuously from `anchor_start.jpg` to `anchor_end.jpg`;
2. Estimate each intermediate view's **normalized cumulative 3D camera rotation progress** $s_i \in (0, 1)$ along the orbit:
   $$s_k = \frac{\sum_{m=1}^{k} \theta_{m-1 \to m}}{\sum_{m=1}^{9} \theta_{m-1 \to m}}, \qquad \theta_{a \to b} = \arccos\!\left(\frac{\operatorname{tr}(R_{a \to b}) - 1}{2}\right)$$
   where $R_{a \to b} \in SO(3)$ is the calibrated relative 3D camera rotation between consecutive stations. Because the physical orbital steps are **non-uniform** (including a wide multi-step angular jump near the beginning of the orbit), assuming uniform $k / 9$ spacing fails verification.

## Output Format
Write your result to `/workspace/answer.json` with exact keys:

```json
{
  "ordered_views": [
    "view_A", "view_B", "view_C", "view_D", "view_E", "view_F", "view_G", "view_H"
  ],
  "normalized_progress": {
    "view_A": 0.125,
    "view_B": 0.315,
    "view_C": 0.418,
    "view_D": 0.525,
    "view_E": 0.625,
    "view_F": 0.728,
    "view_G": 0.833,
    "view_H": 0.916
  }
}
```

## Evaluation Criteria
- `ordered_views` must be a valid permutation of `view_A`..`view_H` matching **8 / 8** true stations exactly.
- `normalized_progress` must assign every view a strictly increasing finite float in `(0, 1)` along `ordered_views`, with every value within **`<= 0.055`** absolute error of the calibrated Structure-from-Motion cumulative 3D rotation progress.
- Duplicate JSON keys, booleans masquerading as numbers, `NaN`/`Infinity`, or missing/extra keys fail verification (`reward = 0`).
