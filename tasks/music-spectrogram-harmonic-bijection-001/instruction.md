# Acoustic Guitar Spectrogram Harmonic-Comb Decoding & Score Bijection

## Objective
You are given **8 unlabeled linear-frequency STFT magnitude spectrogram plates** (`spectrograms/spec_01.png` through `spectrograms/spec_08.png`) rendered from 8 distinct 4.00-second solo acoustic guitar microphone recordings, together with **8 non-trivially shuffled anonymized graphical chromatic piano-roll score cards** (`scores/score_A.png` through `scores/score_H.png`).

All plates are `1000 × 600` RGB PNG images stripped of axis text labels, numbers, and audio tracks. See `/workspace/manifest.json` for file paths and imaging conventions.

Your task is to:
1. Visually calibrate each spectrogram's vertical frequency scale using its left-border cyan `440.0 Hz (A4)` reference tick mark;
2. Invert the acoustic overtone harmonic comb ($f_0, 2f_0, 3f_0, 4f_0, \dots$) into logarithmic chromatic MIDI pitch contours ($\text{MIDI} = 69 + 12\log_2(f_0 / 440.0)$);
3. Establish the exact **1-to-1 bijection** matching each spectrogram `spec_01`..`spec_08` to its unique graphical piano-roll score card `score_A`..`score_H`;
4. Report each excerpt's `highest_midi` and `lowest_midi` integer fundamental MIDI note numbers.

## Visual Plate Specifications

### 1. Spectrogram Plates (`spectrograms/spec_01.png` .. `spec_08.png`)
- Dimensions: `1000 × 600` pixels (`width = 1000`, `height = 600`).
- **Horizontal axis:** Linear time spanning `[0.00, 4.00]` seconds from left (`x = 0`) to right (`x = 999`).
- **Vertical axis:** Linear frequency starting at `0.0 Hz` at the bottom pixel row (`y = 599`) and increasing linearly toward the top (`y = 0`).
- **Per-plate independent frequency ceiling:** Each spectrogram has a **different** upper frequency limit $F_{\max}$ (not listed in any text file). On the left border (`x in [4, 34]`), a crisp pure-cyan (`RGB = (0, 255, 255)`) horizontal calibration tick marks the exact pixel row $y_{440}$ corresponding to **`440.0 Hz` (A4, MIDI 69)**. Because the frequency axis is linear with `0 Hz` at row `H - 1 = 599`, the physical frequency at any pixel row $y$ is:
  $$f(y) = 440.0 \cdot \frac{(H - 1) - y}{(H - 1) - y_{440}}$$
- **Colormap:** Perceptually monotonic `INFERNO` intensity encoding log-compressed STFT magnitude (black = silence, purple/orange/bright yellow = higher acoustic magnitude).

### 2. Graphical Chromatic Piano-Roll Score Cards (`scores/score_A.png` .. `score_H.png`)
- Dimensions: `1000 × 600` pixels.
- **Horizontal axis:** Linear time spanning `[0.00, 4.00]` seconds from left (`x = 0`) to right (`x = 999`), aligned identically in time with the corresponding spectrogram plate.
- **Vertical axis:** **49 equal-height chromatic semitone lanes** spanning **`MIDI 40 (E2)`** at the bottom edge up to **`MIDI 88 (E6)`** at the top edge (with lane `m` spanning vertical pixel rows `round((88 - m) * 600 / 49)` to `round((89 - m) * 600 / 49)`). White-key lanes are off-white, black-key lanes are lightly shaded gray-blue, C-octave boundaries (`C3=48, C4=60, C5=72, C6=84`) have thin gray guide lines, and a thin coral-red horizontal hairline runs through the center of **`MIDI 69 (A4 = 440 Hz)`**.
- **Active notes:** Rendered as dark navy-indigo horizontal rectangular bars inside their exact semitone lane and `[onset, offset]` time span.

## Output Format
Write your final result to `/workspace/answer.json` using the exact JSON schema below:

```json
{
  "spectrograms": {
    "spec_01": {
      "matched_score_id": "score_A",
      "highest_midi": 72,
      "lowest_midi": 60
    },
    "spec_02": { ... },
    "spec_03": { ... },
    "spec_04": { ... },
    "spec_05": { ... },
    "spec_06": { ... },
    "spec_07": { ... },
    "spec_08": { ... }
  }
}
```

## Evaluation Criteria
- `matched_score_id` must form a valid 1-to-1 bijection over `score_A`..`score_H` and match **8 / 8** ground-truth pairings exactly.
- `highest_midi` and `lowest_midi` must be integers within **`±1` semitone** of the ground-truth excerpt's highest and lowest fundamental MIDI note numbers for all 8 spectrograms.
- Duplicate JSON keys, booleans masquerading as integers, missing or extra keys, or out-of-range values fail verification (`reward = 0`).
