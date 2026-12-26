#!/usr/bin/env bash
set -euo pipefail

python3 - << 'PYEOF'
"""Reference PRNU forensic sensor attribution solver for forensics-prnu-sensor-attribution-001.

Implements a pure-NumPy 4-level Daubechies-4 (db4) Wavelet Mihcak-Wiener noise
residual extractor with Li (2010) high-gradient edge attenuation, zero-mean row/
column and 16x16 periodic macroblock harmonic suppression, maximum-likelihood
PRNU sensor fingerprint estimation K_c with 2D Wiener-in-DFT refinement, and
zero-lag FFT Peak-to-Correlation-Energy (PCE) maximization over all 5 sensors x
4 dihedral rotations (20 hypotheses per questioned evidence image).
"""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

WS = Path("/workspace")
MANIFEST = json.loads((WS / "manifest.json").read_text(encoding="utf-8"))

# Orthogonal 8-tap Daubechies-4 (db4) scaling & wavelet filters
DB4_LO = np.array(
    [
        -0.010597401784997278,
        0.032883011666982945,
        0.030841381835986965,
        -0.18703481171888114,
        -0.02798376941698385,
        0.6308807679295904,
        0.7148465705525415,
        0.23037781330885523,
    ],
    dtype=np.float32,
)
DB4_HI = np.array([((-1) ** k) * DB4_LO[7 - k] for k in range(8)], dtype=np.float32)


def _conv1d_rows(arr: np.ndarray, filt: np.ndarray) -> np.ndarray:
    out = np.zeros((arr.shape[0], arr.shape[1] // 2), dtype=np.float32)
    for k, c in enumerate(filt):
        out += c * np.roll(arr, -k, axis=1)[:, ::2]
    return out


def _idwt1d_rows(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    h, w2 = lo.shape
    up_lo = np.zeros((h, w2 * 2), dtype=np.float32)
    up_hi = np.zeros((h, w2 * 2), dtype=np.float32)
    up_lo[:, ::2] = lo
    up_hi[:, ::2] = hi
    out = np.zeros((h, w2 * 2), dtype=np.float32)
    for k in range(8):
        out += DB4_LO[k] * np.roll(up_lo, k, axis=1) + DB4_HI[k] * np.roll(up_hi, k, axis=1)
    return out


def _dwt2_step(x: np.ndarray) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lo_r = _conv1d_rows(x, DB4_LO)
    hi_r = _conv1d_rows(x, DB4_HI)
    ll = _conv1d_rows(lo_r.T, DB4_LO).T
    lh = _conv1d_rows(lo_r.T, DB4_HI).T
    hl = _conv1d_rows(hi_r.T, DB4_LO).T
    hh = _conv1d_rows(hi_r.T, DB4_HI).T
    return ll, (lh, hl, hh)


def _idwt2_step(ll: np.ndarray, bands: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    lh, hl, hh = bands
    lo_r = _idwt1d_rows(ll.T, lh.T).T
    hi_r = _idwt1d_rows(hl.T, hh.T).T
    return _idwt1d_rows(lo_r, hi_r)


def suppress_periodic_artifacts(w: np.ndarray) -> np.ndarray:
    """Zero-mean row/col pattern + exact 16x16 periodic macroblock/DCT grid subtraction."""
    h, wd = w.shape
    w = w - w.mean(axis=1, keepdims=True)
    w = w - w.mean(axis=0, keepdims=True)
    b = w.reshape(h // 16, 16, wd // 16, 16)
    return (b - b.mean(axis=(0, 2), keepdims=True)).reshape(h, wd)


def extract_prnu_residual(img_u8: np.ndarray, sigma_n: float = 3.0, levels: int = 4) -> np.ndarray:
    """4-level db4 Wavelet Mihcak-Wiener PRNU noise residual with Li (2010) edge attenuation."""
    x = img_u8.astype(np.float32)
    v0 = sigma_n ** 2

    def shrink(sb: np.ndarray) -> np.ndarray:
        vm = np.full_like(sb, 1e12)
        for k in (3, 5, 7, 9):
            vm = np.minimum(vm, np.maximum(0.0, cv2.blur(sb * sb, (k, k)) - v0))
        return sb * (v0 / (vm + v0 + 1e-6))

    details = []
    cur = x
    for _ in range(levels):
        ll, (lh, hl, hh) = _dwt2_step(cur)
        details.append((shrink(lh), shrink(hl), shrink(hh)))
        cur = ll

    rec = np.zeros_like(cur)
    for bands in reversed(details):
        rec = _idwt2_step(rec, bands)

    # Attenuate extreme high-gradient scene-edge residual spikes
    rec = np.where(np.abs(rec) <= 6.0, rec, np.sign(rec) * 6.0 * np.exp(-0.2 * (np.abs(rec) - 6.0)))
    return suppress_periodic_artifacts(rec)


def wiener_in_dft(x: np.ndarray) -> np.ndarray:
    """Suppress residual narrowband periodic camera-ISP peaks in the 2D Fourier domain."""
    f = np.fft.fft2(x)
    mag2 = np.abs(f) ** 2
    avg2 = cv2.blur(mag2.astype(np.float32), (5, 5))
    scale = np.sqrt(np.minimum(mag2, avg2) / (mag2 + 1e-12))
    return np.real(np.fft.ifft2(f * scale)).astype(np.float32)


def pce_zero_lag(a: np.ndarray, b: np.ndarray) -> float:
    """Signed zero-lag Peak-to-Correlation-Energy (PCE) via 2D FFT cross-correlation."""
    a0 = a - a.mean()
    b0 = b - b.mean()
    cc = np.fft.irfft2(np.fft.rfft2(a0) * np.conj(np.fft.rfft2(b0)), s=a0.shape)
    h, w = cc.shape
    mask = np.ones((h, w), dtype=bool)
    mask[:6, :6] = False
    mask[:6, -5:] = False
    mask[-5:, :6] = False
    mask[-5:, -5:] = False
    energy = float(np.mean(cc[mask] ** 2)) + 1e-12
    p0 = float(cc[0, 0])
    return (p0 * abs(p0)) / energy


def main() -> None:
    s = int(MANIFEST["image_width_px"])
    gallery_map: dict[str, list[str]] = MANIFEST["gallery"]
    evidence_paths: list[str] = MANIFEST["evidence"]

    # 1. Build Maximum-Likelihood PRNU reference fingerprint K_c for each physical CMOS sensor
    fingerprints: dict[str, np.ndarray] = {}
    for sid in sorted(gallery_map.keys()):
        num = np.zeros((s, s), dtype=np.float64)
        den = np.zeros((s, s), dtype=np.float64)
        for rel in gallery_map[sid]:
            g = np.asarray(Image.open(WS / rel).convert("L"), dtype=np.uint8)
            w = extract_prnu_residual(g, sigma_n=3.0)
            valid = ((g > 12) & (g < 245)).astype(np.float32)
            gf = g.astype(np.float32)
            num += (w * valid) * gf
            den += (gf * gf) * valid
        k_est = suppress_periodic_artifacts((num / (den + 1e-2)).astype(np.float32))
        fingerprints[sid] = wiener_in_dft(k_est)

    # 2. Attribute each questioned evidence image jointly over all (sensor_id, rotation_deg)
    sensor_ids = sorted(fingerprints.keys())
    out_ev: dict[str, dict[str, object]] = {}
    for rel in evidence_paths:
        eid = Path(rel).stem
        g_ev = np.asarray(Image.open(WS / rel).convert("L"), dtype=np.uint8)
        best_pce = -1e18
        best_sid = sensor_ids[0]
        best_rot = 0
        for cand_cw_deg in (0, 90, 180, 270):
            # Counter-rotate CCW by cand_cw_deg to align physical CMOS pixel coordinates
            g_aligned = np.rot90(g_ev, k=cand_cw_deg // 90)
            w_ev = extract_prnu_residual(g_aligned, sigma_n=3.0)
            gf = g_aligned.astype(np.float32)
            for sid in sensor_ids:
                score = pce_zero_lag(w_ev, gf * fingerprints[sid])
                if score > best_pce:
                    best_pce = score
                    best_sid = sid
                    best_rot = cand_cw_deg
        out_ev[eid] = {
            "sensor_id": best_sid,
            "rotation_deg": int(best_rot),
        }

    (WS / "answer.json").write_text(json.dumps({"evidence": out_ev}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
PYEOF
