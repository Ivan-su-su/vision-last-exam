# CMOS Sensor PRNU Forensic Attribution Under Dihedral Rotation

## Objective
You are given **70 lossless, metadata-stripped `896 × 896` 8-bit monochrome green-channel CMOS sensor ROI images** (see `/workspace/manifest.json`):
- **Reference Gallery (`gallery/sensor_A..E/ref_01..12.png`, 60 images):** 12 captures from each of **5 distinct physical CMOS camera sensors** (`sensor_A` through `sensor_E`), all cropped from the exact same physical photosite ROI (`x in [32, 928), y in [92, 988)`) in upright physical sensor orientation (`0°`).
- **Questioned Evidence (`evidence/ev_01.png` through `evidence/ev_10.png`, 10 images):** 10 unseen captures (2 per sensor) photographed on a **separate room scene** (opposite walls shared across all 5 cameras, so visual scene content does **not** identify the camera!), cropped from the exact same physical sensor ROI and subsequently rotated clockwise by an unknown `90°` multiple `rotation_deg ∈ {0, 90, 180, 270}`.

Your task is to extract each physical sensor's microscopic **Photo-Response Non-Uniformity (PRNU)** fixed-pattern multiplicative silicon gain fingerprint $K_c$ from its 12 gallery images and jointly determine, for every questioned evidence image `ev_01`..`ev_10`:
1. **`sensor_id`**: the exact physical camera sensor (`"sensor_A"`, `"sensor_B"`, `"sensor_C"`, `"sensor_D"`, or `"sensor_E"`) that captured the image;
2. **`rotation_deg`**: the exact clockwise rotation angle (`0`, `90`, `180`, or `270` degrees) applied to the physical sensor frame to produce the questioned evidence image (equivalently, rotating the evidence image **counter-clockwise** by `rotation_deg` realigns its physical CMOS photosite grid with the gallery fingerprint $K_c$).

## Forensic Physics Hints
- **Wavelet Denoising Residual:** Because all images are monochrome green-channel captures across completely different scenes, semantic appearance and color histograms carry zero sensor identity. Standard PRNU extraction (Lukáš–Fridrich–Goljan, IEEE TIFS 2006) estimates each image's high-frequency noise residual $W = I - \text{Denoise}(I)$ via a multi-level Daubechies-4 (`db4`) wavelet Mihcak-Wiener filter, masks near-saturated/dark pixels, suppresses zero-mean row/column pattern noise and periodic `16 × 16` macroblock / `8 × 8` DCT camera-ISP harmonics, and forms the maximum-likelihood sensor fingerprint $K_c = \sum_i W_i I_i / (\sum_i I_i^2 + \epsilon)$ refined with a 2D Wiener-in-DFT suppressor.
- **Joint Sensor × Rotation Attribution:** For each evidence image $E$ and each candidate clockwise rotation $\theta \in \{0, 90, 180, 270\}$, counter-rotate $E_\theta = \text{rot}_{\text{CCW}}(E, \theta)$ and compute the zero-lag 2D FFT cross-correlation Peak-to-Correlation-Energy ($\text{PCE}$) between its noise residual $W(E_\theta)$ and $E_\theta \cdot K_c$ across all $5 \times 4 = 20$ hypotheses.

## Output Format
Write your predictions to `/workspace/answer.json` with exact schema:

```json
{
  "evidence": {
    "ev_01": {
      "sensor_id": "sensor_A",
      "rotation_deg": 90
    },
    "ev_02": { ... },
    ...
    "ev_10": { ... }
  }
}
```

## Evaluation Criteria
- All **10 / 10** questioned evidence images must match BOTH exact `sensor_id` (`sensor_A`..`sensor_E`) AND exact integer `rotation_deg` (`0`, `90`, `180`, or `270`).
- Duplicate JSON keys, booleans masquerading as integers (e.g., `false` for `0`), invalid sensor IDs or angles, or missing/extra keys fail verification (`reward = 0`).
