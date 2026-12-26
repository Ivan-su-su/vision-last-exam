# Data Provenance & Construction Log — `music-spectrogram-harmonic-bijection-001`

## Upstream Source
- **Platform:** HuggingFace Datasets (`jhartquist/guitarset`)
- **Upstream Publication / DOI:** GuitarSet v1.1.0 (`10.5281/zenodo.3371780`), Xi et al., *GuitarSet: A Dataset for Guitar Transcription*, ISMIR 2018.
- **License:** `CC-BY-4.0` (verified in dataset card and upstream Zenodo record).
- **Shard Used:** `data/train/0015.parquet` (44.1 kHz acoustic guitar `audio_mono_mic` WAV recordings + per-note polyphonic MIDI onset/offset annotations).
- **Face / Privacy Policy:** `strict_zero_face` (100% synthetic-free acoustic-signal STFT spectrograms and chromatic piano-roll graphics derived from audio-only recordings; zero human imagery, zero audio files shipped in workspace).

## Selected Excerpts & Calibration Mapping
8 distinct `4.00 s` solo acoustic guitar excerpts from 8 distinct tracks/keys/tempos were selected for high temporal activity (`66–86%` active note coverage to eliminate naive silence-gap rhythm shortcuts) and strong harmonic-comb clarity. Each spectrogram plate is assigned an independent integer `440.0 Hz` cyan tick row `y_440` (spanning `1869–2896 Hz` upper frequency ceilings, withheld from `manifest.json`), and mapped via a fixed-point-free permutation to `scores/score_A.png` .. `score_H.png`:

| Spectrogram | Shuffled Score | Source Track ID | Key/Mode | Tempo (BPM) | Window (s) | `y_440` (px) | `F_max` (Hz) | MIDI Range |
|---|---|---|---|---:|---:|---:|---:|---|
| `spec_01` | `score_E` | `05_BN1-147-Gb_solo` | `Gb:major` | 147 | `[14.5, 18.5]` | 496 | 2558.83 | `59..66` |
| `spec_02` | `score_H` | `05_BN2-131-B_solo` | `B:minor` | 131 | `[0.5, 4.5]` | 464 | 1952.30 | `59..66` |
| `spec_03` | `score_B` | `05_BN2-166-Ab_solo` | `Ab:minor` | 166 | `[6.5, 10.5]` | 508 | 2896.26 | `54..63` |
| `spec_04` | `score_G` | `05_BN3-119-G_solo` | `G:major` | 119 | `[8.5, 12.5]` | 476 | 2142.76 | `54..64` |
| `spec_05` | `score_A` | `05_BN3-154-E_solo` | `E:major` | 154 | `[10.5, 14.5]` | 502 | 2717.11 | `63..75` |
| `spec_06` | `score_D` | `05_Funk1-97-C_solo` | `C:major` | 97 | `[9.0, 13.0]` | 458 | 1869.22 | `67..77` |
| `spec_07` | `score_F` | `05_Funk2-108-Eb_solo` | `Eb:minor` | 108 | `[29.5, 33.5]` | 488 | 2374.41 | `58..75` |
| `spec_08` | `score_C` | `05_Funk2-119-G_solo` | `G:minor` | 119 | `[11.5, 15.5]` | 470 | 2043.10 | `67..79` |

## Anti-Shortcut Verification Summary
All 16 PNGs were stripped of metadata (`PIL.Image.save` fresh RGB buffers) and audited visually:
- **True Physical Oracle** (visual cyan `440 Hz` tick calibration + Harmonic Product Spectrum `1f..5f` + chromatic score parsing + `8!` bijection): **8 / 8 exact matches** (`sum = 4.651`, global gap `+0.677`, minimum per-row margin `+0.332`), **0 semitone error** on `highest_midi` and `lowest_midi`.
- **Fixed-Scale Attack** (ignoring the cyan `440 Hz` calibration tick and assuming constant `F_max = 2400 Hz`): **1 / 8 hits** (`reward = 0`).
- **1D Rhythm-Only Attack** (column energy envelope matching without harmonic pitch decoding): **1 / 8 hits** (`reward = 0`).
- **Raw 2D Image NCC Attack** (matching raw spectrogram luminance directly to piano-roll score images): **4 / 8 hits** (`reward = 0`).
