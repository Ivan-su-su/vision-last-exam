# Provenance & Asset Audit — `music-av-instrument-onset-sync-001`

## Source Dataset
- **Dataset:** Audio-Visual Event (AVE) Dataset (`UnFaZeD07/AVE-Dataset`)
- **Platform:** Hugging Face Datasets (`https://huggingface.co/datasets/UnFaZeD07/AVE-Dataset`)
- **License:** MIT License (`MIT`)

## Selected Clips & Controlled Continuous Offsets

| Clip ID | Upstream Video ID | Category | Instrument Crop | True `audio_offset_ms` | Sync Regime |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `perf_01` | `12UDDOv3bY8` | Ukulele | Full frame (zero face) | `+380.0` | `audio_lags` |
| `perf_02` | `8T66UE27d6k` | Clock | Full frame (zero face) | `-440.0` | `audio_leads` |
| `perf_03` | `Zlwu4AROYzg` | Church bell | Full frame (zero face) | `0.0` | `synchronized` |
| `perf_04` | `-F5wSJwBZjU` | Acoustic guitar | Full frame (zero face) | `-260.0` | `audio_leads` |
| `perf_05` | `2An2JMGMbbs` | Church bell | Top 10% removed (watermark strip) | `+520.0` | `audio_lags` |
| `perf_06` | `RiOloXQBnws` | Clock | Full frame (zero face) | `0.0` | `synchronized` |
| `perf_07` | `1L8VgRiLyIc` | Ukulele | Bottom 52% (hands & ukulele only) | `-510.0` | `audio_leads` |
| `perf_08` | `9U3n8WVLTKQ` | Church bell | Full frame (zero face) | `+240.0` | `audio_lags` |

## Privacy, Media Hygiene & Anti-Shortcut Audit
- **Face & PII Check (`strict_zero_face`):** Start, midpoint, and end frames of all 8 exported clips were visually inspected via image viewer; zero human faces appear in any frame across all 8 clips.
- **Continuous Real Audio (Zero Silence Padding):** Each clip's 6.00 s audio segment is extracted directly from continuous surrounding audio in the 10.0 s source recording after compensating inherent source AV latency, ensuring zero boundary silence or zero-padding artifacts.
- **Metadata Hygiene:** All 8 MP4s (`640x480`, `30 fps` H.264 + `48 kHz` mono AAC) are stripped with `-map_metadata -1 -fflags +bitexact` and verified with `ffprobe`.
