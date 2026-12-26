# Cross-Modal Audio-Visual Instrument Onset Synchronization

## Objective

In `/workspace`, you are given **8 audiovisual `.mp4` clips** (`clips/perf_01.mp4` through `clips/perf_08.mp4`, each `6.00 s`, `640x480` @ `30 fps` H.264 video + `48 kHz` mono AAC audio) showing close-up acoustic and mechanical sound sources (plucked strings, swinging bronze church bells, and mechanical striking clocks) with zero human faces.

In each clip, the continuous real-world audio track has been shifted relative to the visual track by a controlled signed offset $\Delta t \in [-600, +600]\text{ ms}$ drawn smoothly from the true surrounding recording (zero silence padding or boundary discontinuities).

### Sign Convention & Regime Classification

Let `audio_offset_ms` ($\Delta t$) denote the signed arrival time of an acoustic event minus the time of the corresponding physical visual contact/onset:
- **`audio_offset_ms > 0`**: audio arrives **AFTER** the visual event (audio lags video).
- **`audio_offset_ms < 0`**: audio arrives **BEFORE** the visual event (audio leads video).
- **`audio_offset_ms = 0`**: audio and video are physically synchronized.

Classify each clip into one of three regimes:
- `"audio_leads"`: $\Delta t < -120\text{ ms}$
- `"synchronized"`: $|\Delta t| \le 60\text{ ms}$ (ground-truth synchronized clips have $\Delta t = 0\text{ ms}$)
- `"audio_lags"`: $\Delta t > +120\text{ ms}$

## Workspace Layout

- `/workspace/manifest.json` — Lists `fps` (`30`), `resolution` (`[640, 480]`), `duration_sec` (`6.0`), `audio_sample_rate_hz` (`48000`), and the 8 clip entries (`perf_01` .. `perf_08`).
- `/workspace/clips/perf_01.mp4` .. `/workspace/clips/perf_08.mp4` — 8 audiovisual clips (`H.264` + `48 kHz` mono `AAC`).

## Output Format

Write your final result to `/workspace/answer.json` with the exact schema:

```json
{
  "clips": {
    "perf_01": {
      "sync_regime": "audio_lags",
      "audio_offset_ms": 380.0
    },
    "perf_02": { "...": "..." },
    "perf_03": { "...": "..." },
    "perf_04": { "...": "..." },
    "perf_05": { "...": "..." },
    "perf_06": { "...": "..." },
    "perf_07": { "...": "..." },
    "perf_08": { "...": "..." }
  }
}
```

## Evaluation

Binary pass/fail (`1` or `0`): you pass (`reward = 1`) if and only if `/workspace/answer.json` is valid JSON with no duplicate keys and **all 8/8 clips** have:
- Exact `sync_regime` (`"audio_leads"`, `"synchronized"`, or `"audio_lags"`);
- `|pred_audio_offset_ms - gt_audio_offset_ms| <= 65.0` ms.
