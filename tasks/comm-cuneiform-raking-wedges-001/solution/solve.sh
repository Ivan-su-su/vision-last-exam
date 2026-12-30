#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
task_dir="$(cd -- "$script_dir/.." && pwd)"
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
py_bin="${VLE_PYTHON:-python3}"
mkdir -p "$workspace"
if [ -d "$workspace/tablets" ] && [ -s "$workspace/tablets/tablet_01_raking.png" ]; then
  tab_dir="$workspace/tablets"
elif [ -d "$workspace/assets/tablets" ] && [ -s "$workspace/assets/tablets/tablet_01_raking.png" ]; then
  tab_dir="$workspace/assets/tablets"
elif [ -d "$task_dir/environment/assets/tablets" ] && [ -s "$task_dir/environment/assets/tablets/tablet_01_raking.png" ]; then
  tab_dir="$task_dir/environment/assets/tablets"
else
  echo "ERROR: tablets directory not found" >&2
  exit 1
fi
for idx in 01 02 03 04 05 06 07 08; do
  for view in raking relief; do
    [ -s "$tab_dir/tablet_${idx}_${view}.png" ] || { echo "ERROR: missing tablet_${idx}_${view}.png" >&2; exit 1; }
  done
done
"$py_bin" - "$tab_dir" "$workspace/answer.json" <<'PYEOF'
"""Pure-pixel 3D photometric raking-light + curvature-relief cuneiform wedge solver."""
import json, math, sys
from pathlib import Path
import cv2, numpy as np
from scipy import fft, ndimage, signal
TARGET_SPECS = {
  "tablet_01": (2, 1), "tablet_02": (1, 2), "tablet_03": (4, 3), "tablet_04": (3, 1),
  "tablet_05": (5, 2), "tablet_06": (1, 1), "tablet_07": (3, 2), "tablet_08": (4, 2),
}
def make_wedge_kernel(ang, L, hw, sw, fw):
  rad = math.radians(ang)
  ux, uy = math.cos(rad), math.sin(rad)
  vx, vy = -uy, ux
  R = int(math.ceil(L + 10.0))
  ys, xs = np.mgrid[-R:R+1, -R:R+1].astype(np.float32)
  s, n = xs * ux + ys * uy, xs * vx + ys * vy
  head = np.exp(-0.5 * ((s / (hw * 0.50)) ** 2 + (n / (hw * 0.58)) ** 2))
  taper = np.clip(1.0 - 0.70 * (s / max(1.0, L)), 0.28, 1.0)
  sn = sw * taper
  shaft = np.where((s >= 0.0) & (s <= L), np.exp(-0.5 * (n / sn) ** 2) * (1.0 - 0.35 * (s / L)), 0.0)
  pos = np.maximum(head, 0.85 * shaft)
  nfl = np.where((s >= -hw * 0.25) & (s <= L * 0.92), np.exp(-0.5 * ((np.abs(n) - (sn + fw * 0.62)) / (fw * 0.38)) ** 2), 0.0)
  nbk = np.exp(-0.5 * (((s + hw * 1.15) / (hw * 0.55)) ** 2 + (n / (hw * 0.85)) ** 2))
  neg = np.maximum(nfl, 0.90 * nbk)
  k = pos / (float(pos.sum()) + 1e-8) - 0.95 * neg / (float(neg.sum()) + 1e-8)
  return (k - float(k.mean())).astype(np.float32)
def make_winkel_kernel(r):
  R = int(math.ceil(r * 2.4))
  ys, xs = np.mgrid[-R:R+1, -R:R+1].astype(np.float32)
  core = np.exp(-0.5 * ((xs / (r * 0.55)) ** 2 + (ys / (r * 0.72)) ** 2))
  dist = np.sqrt((xs / (r * 1.35)) ** 2 + (ys / (r * 1.50)) ** 2)
  ring = np.exp(-0.5 * ((dist - 1.18) / 0.30) ** 2)
  k = core / (float(core.sum()) + 1e-8) - ring / (float(ring.sum()) + 1e-8)
  return (k - float(k.mean())).astype(np.float32)
def build_bank(S):
  meta, ker = [], []
  for a in (76.0, 83.0, 90.0, 97.0, 104.0):
    for L, hw, sw, fw in ((24.0, 6.8, 3.5, 6.8), (42.0, 9.0, 4.6, 9.0), (62.0, 12.2, 6.0, 11.2)):
      meta.append(("V", a)); ker.append(make_wedge_kernel(a, L*S, hw*S, sw*S, fw*S))
  for a in (-14.0, -7.0, 0.0, 7.0, 14.0):
    for L, hw, sw, fw in ((20.0, 6.0, 3.0, 6.0), (38.0, 8.6, 4.2, 8.6), (58.0, 11.5, 5.5, 10.5)):
      meta.append(("H", a)); ker.append(make_wedge_kernel(a, L*S, hw*S, sw*S, fw*S))
  for a in (34.0, 45.0, 56.0, -34.0, -45.0, -56.0):
    for L, hw, sw, fw in ((26.0, 7.6, 3.9, 7.8), (46.0, 9.8, 4.9, 9.6)):
      meta.append(("O", a)); ker.append(make_wedge_kernel(a, L*S, hw*S, sw*S, fw*S))
  for a in (135.0, -135.0):
    meta.append(("O_rev", a)); ker.append(make_wedge_kernel(a, 38.0*S, 8.5*S, 4.4*S, 8.5*S))
  for r in (9.0, 12.5, 16.5):
    meta.append(("W", 0.0)); ker.append(make_winkel_kernel(r*S))
  return meta, ker
def solve_tablet(rel, rak, t_line, t_sign, k_meta, k_list, S=0.65):
  H, W = rel.shape
  raw = ((rel < 252.0) & (rak < 252.0)).astype(np.uint8)
  num, lbl, st, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
  clay = ndimage.binary_fill_holes(lbl == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))).astype(np.uint8) if num > 1 else raw
  rel_med, rak_med = float(np.median(rel[clay > 0])), float(np.median(rak[clay > 0]))
  rel_f, rak_f = np.where(clay > 0, rel, rel_med), np.where(clay > 0, rak, rak_med)
  drel = np.clip(cv2.GaussianBlur(rel_f, (0, 0), 27.0) - rel_f, 0.0, None) * clay
  dist_e = cv2.distanceTransform(clay, cv2.DIST_L2, 5)
  sm = cv2.resize(drel * (dist_e >= 12.0), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
  best_ang, best_sc = 0.0, -1.0
  for a in np.linspace(-9.0, 9.0, 73):
    M0 = cv2.getRotationMatrix2D((sm.shape[1]/2.0, sm.shape[0]/2.0), float(a), 1.0)
    dp = np.diff(cv2.warpAffine(sm, M0, (sm.shape[1], sm.shape[0]), flags=cv2.INTER_LINEAR).mean(axis=1))
    sc = float(np.sum(dp * dp))
    if sc > best_sc: best_sc, best_ang = sc, float(a)
  M = cv2.getRotationMatrix2D((W/2.0, H/2.0), best_ang, 1.0)
  Minv = cv2.getRotationMatrix2D((W/2.0, H/2.0), -best_ang, 1.0)
  drel_r = cv2.warpAffine(drel, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0)
  rak_r = cv2.warpAffine(rak_f, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=rak_med)
  clay_r = (cv2.warpAffine(clay.astype(np.float32), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0.0) > 0.5).astype(np.uint8)
  dist_r = cv2.distanceTransform(clay_r, cv2.DIST_L2, 5)
  v_bg = cv2.GaussianBlur(drel_r, (1, 25), 0)
  thin = np.clip(drel_r - 0.65 * v_bg, 0.0, None)
  g_bin = (ndimage.maximum_filter(thin, size=(3, 1)) > 7.5).astype(np.float32)
  cov = cv2.blur(g_bin, (261, 1))
  row_cov = (g_bin * clay_r).sum(axis=1) / np.maximum(1.0, clay_r.sum(axis=1))
  rule_mask = cv2.dilate(((cov > 0.58) & (ndimage.maximum_filter1d(row_cov, size=5) > 0.44)[:, None]).astype(np.float32), np.ones((7, 1), np.uint8))
  r_peaks, _ = signal.find_peaks(ndimage.gaussian_filter1d(row_cov * (row_cov > 0.44), sigma=3.0), height=0.42, distance=85)
  drel_clean = np.where(rule_mask > 0.5, np.clip(drel_r - 1.45 * thin, 0.0, None), drel_r)
  inner = dist_r >= 22.0
  row_prof = ndimage.gaussian_filter1d((np.clip(drel_clean - 18.0, 0.0, None) * inner * (1.0 - 0.90 * rule_mask)).mean(axis=1), sigma=24.0)
  row_peaks, _ = signal.find_peaks(row_prof, height=float(row_prof.max())*0.20, distance=105, prominence=float(row_prof.max())*0.04)
  ry = int(row_peaks[min(t_line - 1, len(row_peaks) - 1)])
  half_h = int(min(105.0, max(72.0, 0.55 * (float(np.median(np.diff(row_peaks))) if len(row_peaks) >= 2 else 160.0))))
  if t_line > 1:
    yp = int(row_peaks[t_line - 2])
    cs = [int(r) for r in r_peaks if yp + 25 < r < ry - 20]
    y_top = min(cs, key=lambda r: abs(r - 0.5*(yp+ry))) if cs else (yp + int(0.42*(ry-yp)) + int(np.argmin(row_prof[yp+int(0.42*(ry-yp)):yp+int(0.72*(ry-yp))])))
  else:
    y_top = max(0, ry - half_h)
  if t_line < len(row_peaks):
    yn = int(row_peaks[t_line])
    cs = [int(r) for r in r_peaks if ry + 20 < r < yn - 25]
    y_bot = min(cs, key=lambda r: abs(r - 0.5*(ry+yn))) if cs else (ry + int(0.45*(yn-ry)) + int(np.argmin(row_prof[ry+int(0.45*(yn-ry)):ry+int(0.80*(yn-ry))])))
  else:
    y_bot = min(H - 1, ry + half_h)
  if t_line > 1 and (ry - y_top) < 62: y_top = max(0, y_top - 24)
  if t_line == 1 and any(abs(y_bot - int(r)) < 8 for r in r_peaks) and (y_bot - ry > 80): y_bot -= 16
  band_d, band_dr, band_rm = drel_clean[y_top:y_bot, :], dist_r[y_top:y_bot, :], rule_mask[y_top:y_bot, :]
  p76 = float(np.percentile(drel_clean[inner], 76.0))
  valid_b = band_dr >= 20.0
  col_s = ndimage.gaussian_filter1d((np.clip(band_d - p76, 0.0, None) * valid_b * np.where(band_rm > 0.5, 0.20, 1.0)).mean(axis=0), sigma=5.0)
  cn = col_s / (float(col_s.max()) + 1e-6)
  nz_s = np.where(cn > 0.28)[0]
  xs0 = int(nz_s[0]) if len(nz_s) else W // 4
  while xs0 > 0 and cn[xs0 - 1] > 0.12: xs0 -= 1
  if xs0 < 75 and float(cn[xs0:75].max()) < 0.35:
    vl = 65 + int(np.argmin(cn[65:102]))
    if vl > xs0 and float(cn[vl]) < 0.14 and float(cn[xs0:vl].max()) < 0.35: xs0 = vl
  xs1 = int(nz_s[-1]) if len(nz_s) else (3 * W) // 4
  while xs1 < W - 1 and cn[xs1 + 1] > 0.085: xs1 += 1
  x_start, x_end = xs0, xs1 + 1
  v_idx, _ = signal.find_peaks(1.0 - cn, height=0.88, distance=55, prominence=0.03)
  z_lbl, z_n = ndimage.label(cn < 0.055)
  cuts = []
  for vi in v_idx:
    if x_start + 45 < vi < x_end - 45:
      l, r = int(vi), int(vi)
      while l > x_start and cn[l] < 0.085: l -= 1
      while r < x_end - 1 and cn[r] < 0.085: r += 1
      cuts.append((float(cn[vi]), -(r - l), int(vi), r - l))
  for i in range(1, z_n + 1):
    xs = np.where(z_lbl == i)[0]
    cx = int(xs.mean())
    if x_start + 45 < cx < x_end - 45 and all(abs(cx - c[2]) > 35 for c in cuts):
      cuts.append((float(cn[xs].min()), -len(xs), cx, len(xs)))
  cuts.sort(key=lambda c: (c[0], c[1]))
  bounds = [x_start, x_end]
  for val, _, cx, gw in cuts:
    for j in range(len(bounds) - 1):
      a, b = bounds[j], bounds[j + 1]
      if a < cx < b:
        min_l = 48 if (j == 0 and gw >= 42 and val < 0.025) else (112 if (val < 0.055 and gw >= 14) else 135)
        if val >= 0.055 and (b - a) <= 355: break
        if (cx - a) >= min_l and (b - cx) >= 125:
          lnz, rnz = np.where(cn[a:cx] > 0.08)[0], np.where(cn[cx:b] > 0.08)[0]
          liw = int(lnz[-1] - lnz[0]) if len(lnz) > 1 else 0
          riw = int(rnz[-1] - rnz[0]) if len(rnz) > 1 else 0
          min_liw = 35 if (j == 0 and gw >= 42 and val < 0.025) else 102
          if liw >= min_liw and riw >= 108 and float(cn[a:cx].max()) > 0.30 and float(cn[cx:b].max()) > 0.30 and val < 0.25 * min(float(cn[a:cx].max()), float(cn[cx:b].max())):
            bounds.insert(j + 1, cx)
        break
  chg = True
  while chg:
    chg = False
    for j in range(len(bounds) - 1):
      a, b = bounds[j], bounds[j + 1]
      if b - a <= 355: continue
      mi = a + 120 + int(np.argmin(cn[a+120:b-120]))
      if float(cn[mi]) < 0.25 * min(float(cn[a:mi].max()), float(cn[mi:b].max())):
        bounds.insert(j + 1, mi); chg = True; break
  for j in range(1, len(bounds) - 1):
    a, b = bounds[j - 1], bounds[j]
    if b - a > 180 and a + 95 < b - 60:
      vi = a + 95 + int(np.argmin(cn[a+95:b-60]))
      if float(cn[vi]) < 0.075 and float(cn[a:vi].max()) > 0.32 and float(cn[vi:b].max()) < 0.30:
        bounds[j] = vi
  segs = [(a + int(snz[0]), a + int(snz[-1]) + 1) for a, b in zip(bounds, bounds[1:]) for snz in [np.where(cn[a:b] > 0.06)[0]] if len(snz) >= 20]
  sel = segs[min(t_sign - 1, len(segs) - 1)] if segs else (W // 4, W // 2)
  p80 = float(np.percentile(drel_clean[inner], 80.5))
  sub_m = cv2.morphologyEx(((band_d[:, sel[0]:sel[1]] > p80) & valid_b[:, sel[0]:sel[1]] & (band_rm[:, sel[0]:sel[1]] < 0.5)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
  ns, ls, ss, _ = cv2.connectedComponentsWithStats(sub_m, connectivity=8)
  cs_m = np.zeros_like(sub_m)
  for k_cc in range(1, ns):
    if ss[k_cc, cv2.CC_STAT_AREA] >= 40: cs_m[ls == k_cc] = 1
  ys, xs = np.nonzero(cs_m)
  if len(xs) > 10:
    rx0, rx1 = sel[0] + int(np.percentile(xs, 1.0)), sel[0] + int(np.percentile(xs, 99.0))
    ry0, ry1 = y_top + int(np.percentile(ys, 1.5)), y_top + int(np.percentile(ys, 98.5))
  else:
    rx0, rx1, ry0, ry1 = sel[0], sel[1], y_top, y_bot
  oc = (Minv @ np.array([[rx0-6, ry0-6, 1], [rx1+6, ry0-6, 1], [rx1+6, ry1+6, 1], [rx0-6, ry1+6, 1]]).T).T
  pred_bbox = [round(float(np.clip(oc[:,0].min(), 0.0, W)), 1), round(float(np.clip(oc[:,1].min(), 0.0, H)), 1),
        round(float(np.clip(oc[:,0].max(), 0.0, W)), 1), round(float(np.clip(oc[:,1].max(), 0.0, H)), 1)]
  valid_f = (dist_r >= 14.0).astype(np.float32)
  dc = drel_clean * valid_f
  p92, p99 = float(np.percentile(dc[valid_f > 0], 92.0)), float(np.percentile(dc[valid_f > 0], 99.2))
  dnorm_f = np.tanh(dc / (0.56 * 1.42 * p92 + 0.44 * 0.65 * p99 + 1e-6)).astype(np.float32)
  h2, w2 = int(round(H * S)), int(round(W * S))
  dnorm = cv2.resize(dnorm_f, (w2, h2), interpolation=cv2.INTER_AREA)
  drel_s = cv2.resize(dc, (w2, h2), interpolation=cv2.INTER_AREA)
  valid = (cv2.resize(valid_f, (w2, h2), interpolation=cv2.INTER_AREA) > 0.8).astype(np.float32)
  rm_s = cv2.resize(rule_mask, (w2, h2), interpolation=cv2.INTER_AREA)
  rak_s = cv2.resize(rak_r, (w2, h2), interpolation=cv2.INTER_AREA)
  gx, gy = cv2.Sobel(rak_s, cv2.CV_32F, 1, 0, ksize=3) / 4.0, cv2.Sobel(rak_s, cv2.CV_32F, 0, 1, ksize=3) / 4.0
  gmag = np.sqrt(gx*gx + gy*gy) * valid
  g95 = float(np.percentile(gmag[valid > 0], 95.0)) + 1e-6
  gnorm = cv2.GaussianBlur(np.tanh(gmag / (1.15 * g95)), (0, 0), 2.5)
  gx_n = cv2.GaussianBlur(np.tanh(np.abs(gx) / (1.15 * g95)), (0, 0), 2.5)
  gy_n = cv2.GaussianBlur(np.tanh(np.abs(gy) / (1.15 * g95)), (0, 0), 2.5)
  max_k = max(max(k.shape) for k in k_list)
  pad = max_k // 2
  img_p = cv2.copyMakeBorder(dnorm, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
  fh, fw = fft.next_fast_len(img_p.shape[0] + max_k), fft.next_fast_len(img_p.shape[1] + max_k)
  F_img = fft.rfft2(img_p, s=(fh, fw))
  rV, aV = np.full((h2, w2), -1e9, np.float32), np.full((h2, w2), 90.0, np.float32)
  rH, aH = np.full((h2, w2), -1e9, np.float32), np.zeros((h2, w2), np.float32)
  rO, aO = np.full((h2, w2), -1e9, np.float32), np.full((h2, w2), 45.0, np.float32)
  rW = np.full((h2, w2), -1e9, np.float32)
  for (cls, ka), k in zip(k_meta, k_list):
    kh, kw = k.shape
    out = fft.irfft2(F_img * fft.rfft2(k[::-1, ::-1], s=(fh, fw)), s=(fh, fw))[pad+kh//2:pad+kh//2+h2, pad+kw//2:pad+kw//2+w2].astype(np.float32)
    if cls == "V": b = out > rV; rV = np.where(b, out, rV); aV = np.where(b, ka, aV)
    elif cls == "H": b = out > rH; rH = np.where(b, out, rH); aH = np.where(b, ka, aH)
    elif cls == "O": b = out > rO; rO = np.where(b, out, rO); aO = np.where(b, ka, aO)
    elif cls == "O_rev": o2 = out * 0.85; b = o2 > rO; rO = np.where(b, o2, rO); aO = np.where(b, ka, aO)
    elif cls == "W": np.maximum(rW, out, out=rW)
  sV = rV * (0.62 + 0.38 * gx_n) * valid
  sH = rH * (0.62 + 0.38 * gy_n) * valid * (1.0 - 0.45 * rm_s)
  sO = rO * (0.66 + 0.34 * gnorm) * valid
  sW = rW * (0.55 + 0.45 * gnorm) * valid
  dhead, dhead_raw = cv2.GaussianBlur(dnorm, (0, 0), 1.8), cv2.GaussianBlur(drel_s, (0, 0), 1.8)
  raw_floor = 0.165 * p99
  core_m = ((dc > float(np.percentile(dc[valid_f > 0], 91.0))) & (valid_f > 0)).astype(np.uint8)
  edt_c = cv2.distanceTransform(core_m, cv2.DIST_L2, 5)
  s_adapt = float(np.clip((float(np.median(edt_c[core_m > 0])) if int(core_m.sum()) > 50 else 2.2) / 2.20, 0.92, 1.35))
  def step_ok(y, x, ang):
    rad = math.radians(ang)
    bx, by = int(round(x - math.cos(rad) * 11.5 * S)), int(round(y - math.sin(rad) * 11.5 * S))
    return True if not (0 <= bx < w2 and 0 <= by < h2) else float(dhead[by, bx]) <= 0.76 * float(dhead[y, x])
  def peaks(smap, thr, rx, ry, rm, amap=None, chk=False):
    lm = ndimage.maximum_filter(smap, size=(max(3, int(ry*1.25)|1), max(3, int(rx*1.25)|1)))
    ys_p, xs_p = np.nonzero((smap == lm) & (smap > thr) & (dhead > 0.24 * (s_adapt ** 0.7)) & (dhead_raw > raw_floor * rm) & (valid > 0))
    kept = []
    for idx in np.argsort(-smap[ys_p, xs_p]):
      y, x = int(ys_p[idx]), int(xs_p[idx])
      a = float(amap[y, x]) if amap is not None else 0.0
      if chk and not step_ok(y, x, a): continue
      ok = True
      for ky, kx, _, _ in kept:
        dy, dx = y - ky, x - kx
        if amap is not None:
          rad = math.radians(a)
          ds, dn = dx * math.cos(rad) + dy * math.sin(rad), -dx * math.sin(rad) + dy * math.cos(rad)
          if (ds / rx) ** 2 + (dn / ry) ** 2 < 1.0: ok = False; break
        elif (dx / rx) ** 2 + (dy / ry) ** 2 < 1.0: ok = False; break
      if ok: kept.append((y, x, float(smap[y, x]), a))
    return kept
  pV = peaks(sV, 0.248, 11.2*S*s_adapt, 23.5*S*s_adapt, 0.94, aV, False)
  pH = peaks(sH, 0.226, 22.5*S*s_adapt, 8.8*S*s_adapt, 0.88, aH, True)
  pO = peaks(sO, 0.258, 23.5*S*s_adapt, 14.0*S*s_adapt, 1.04, aO, False)
  pW = peaks(sW, 0.308, 18.0*S*s_adapt, 18.0*S*s_adapt, 1.48, None, False)
  cands = ([(s, "V", y, x) for y, x, s, _ in pV] + [(s, "H", y, x) for y, x, s, _ in pH] +
      [(s*0.90, "O", y, x) for y, x, s, _ in pO] + [(s*0.80, "W", y, x) for y, x, s, _ in pW])
  cands.sort(key=lambda z: -z[0])
  final = []
  for sc, cls, y, x in cands:
    ok = True
    for _, fcls, fy, fx in final:
      if cls == fcls: continue
      d = math.hypot(x - fx, y - fy) / S
      lim = 12.0 if {cls, fcls} == {"V", "H"} else (20.0 if (cls == "W" or fcls == "W") else 18.0)
      if d < lim * (s_adapt ** 1.8): ok = False; break
    if ok: final.append((sc, cls, y, x))
  cnts = {"V": 0, "H": 0, "O": 0, "W": 0}
  for _, c, _, _ in final: cnts[c] += 1
  sw_thr = 0.285 if s_adapt > 1.12 else 0.0
  sw_cnt = sum(1 for sc, _, y, x in final if sc >= sw_thr and (rx0 - 2) <= x/S <= (rx1 + 2) and (ry0 - 2) <= y/S <= (ry1 + 2))
  return {
    "vertical_wedge_count": int(cnts["V"]), "horizontal_wedge_count": int(cnts["H"]),
    "oblique_wedge_count": int(cnts["O"]), "winkelhaken_count": int(cnts["W"]),
    "target_sign_bbox": pred_bbox, "target_sign_wedge_count": max(1, int(sw_cnt)),
  }
def main():
  tab_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2])
  k_meta, k_list = build_bank(0.65)
  out = {"tablets": {}}
  for tid, (tl, ts) in sorted(TARGET_SPECS.items()):
    rel = cv2.imread(str(tab_dir / f"{tid}_relief.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    rak = cv2.imread(str(tab_dir / f"{tid}_raking.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    out["tablets"][tid] = solve_tablet(rel, rak, tl, ts, k_meta, k_list, S=0.65)
  out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
if __name__ == "__main__":
  main()
PYEOF
