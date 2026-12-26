#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
from __future__ import annotations

import json
import subprocess
from pathlib import Path
import cv2
import numpy as np

WORKSPACE = Path("/workspace")
MANIFEST_PATH = WORKSPACE / "manifest.json"
OUT_PATH = WORKSPACE / "answer.json"

K_G = np.exp(-0.5 * (np.arange(-8, 9) / 3.5) ** 2)
K_G /= K_G.sum()
LAGS = np.arange(-140, 141)  # [-700, +700] ms in 5 ms steps


def fast_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = len(a)
    nfft = 1
    while nfft < 2 * n:
        nfft *= 2
    cc = np.fft.irfft(np.conj(np.fft.rfft(a, nfft)) * np.fft.rfft(b, nfft), nfft)
    out = np.empty(len(LAGS), dtype=np.float64)
    for i, lag in enumerate(LAGS):
        out[i] = cc[lag if lag >= 0 else nfft + lag] / float(n - abs(lag))
    return out


def estimate_av_offset_ms(mp4_path: Path) -> float:
    pcm_b = subprocess.check_output(
        [
            "ffmpeg", "-v", "error", "-i", str(mp4_path),
            "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "pipe:1",
        ]
    )
    wav = np.frombuffer(pcm_b, dtype=np.float32)
    hop, nfft = 240, 1024  # 5 ms hop at 48 kHz
    win = np.hanning(nfft).astype(np.float32)
    nh = (len(wav) - nfft) // hop
    fa = (
        np.lib.stride_tricks.as_strided(
            wav, shape=(nh, nfft), strides=(wav.strides[0] * hop, wav.strides[0])
        )
        * win[None, :]
    )
    mag = np.abs(np.fft.rfft(fa, axis=1))
    rms = np.log1p(100.0 * np.sqrt(np.mean(fa ** 2, axis=1)))
    flux = np.concatenate(
        [[0.0], np.maximum(0.0, np.diff(np.log1p(15.0 * mag[:, 8:]), axis=0)).mean(axis=1)]
    )
    t_a = np.arange(nh, dtype=np.float64) * (hop / 48000.0)

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {mp4_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    grays: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        grays.append(
            cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                (160, 120),
                interpolation=cv2.INTER_AREA,
            ).astype(np.float32)
        )
    cap.release()

    diffs = np.stack([np.abs(grays[i + 1] - grays[i]) for i in range(len(grays) - 1)], axis=0)
    v_p98 = np.log1p(np.percentile(diffs.reshape(len(diffs), -1), 98.5, axis=1))
    v_mean = np.log1p(diffs.mean(axis=(1, 2)))
    t_v = (np.arange(len(diffs), dtype=np.float64) + 0.5) / fps

    dur = min(t_a[-1], t_v[-1], 5.95)
    t_grid = np.arange(0.0, dur, 0.005)
    # Trim 15 samples from each edge after Gaussian smoothing to prevent zero-lag edge artifacts
    v1 = np.convolve(np.interp(t_grid, t_v, v_p98), K_G, mode="same")[15:-15]
    v2 = np.convolve(np.interp(t_grid, t_v, v_mean), K_G, mode="same")[15:-15]
    v_sig = 0.5 * ((v1 - v1.mean()) / (v1.std() + 1e-6)) + 0.5 * ((v2 - v2.mean()) / (v2.std() + 1e-6))
    v_on = np.maximum(0.0, np.gradient(v_sig))
    v_on = (v_on - v_on.mean()) / (v_on.std() + 1e-6)

    af = np.convolve(np.interp(t_grid, t_a, flux), K_G, mode="same")[15:-15]
    af = (af - af.mean()) / (af.std() + 1e-6)
    ar = np.convolve(np.interp(t_grid, t_a, rms), K_G, mode="same")[15:-15]
    ar = (ar - ar.mean()) / (ar.std() + 1e-6)
    a_on = np.maximum(0.0, np.gradient(ar))
    a_on = (a_on - a_on.mean()) / (a_on.std() + 1e-6)

    cs = 0.40 * fast_xcorr(v_sig, ar) + 0.35 * fast_xcorr(v_on, af) + 0.25 * fast_xcorr(v_on, a_on)
    bi = int(np.argmax(cs))
    # Sub-bin parabolic interpolation around the 5 ms cross-correlation peak
    lag_steps = float(LAGS[bi])
    if 0 < bi < len(LAGS) - 1:
        y0, y1, y2 = float(cs[bi - 1]), float(cs[bi]), float(cs[bi + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            lag_steps += 0.5 * (y0 - y2) / denom
    return round(lag_steps * 5.0, 2)


def classify_regime(offset_ms: float) -> str:
    if offset_ms < -100.0:
        return "audio_leads"
    if offset_ms > 100.0:
        return "audio_lags"
    return "synchronized"


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out = {"clips": {}}
    for clip in manifest["clips"]:
        off_ms = estimate_av_offset_ms(WORKSPACE / clip["path"])
        out["clips"][clip["clip_id"]] = {
            "sync_regime": classify_regime(off_ms),
            "audio_offset_ms": off_ms,
        }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PY
