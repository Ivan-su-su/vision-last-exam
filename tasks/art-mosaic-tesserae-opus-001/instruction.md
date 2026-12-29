# Mosaic Tesserae Metrology: Spatial Packing, Andamento Order & Polychromy

You are given **10 high-resolution RGB photographs of stone and glass mosaics** at `/workspace/mosaic_01.jpg`..`/workspace/mosaic_10.jpg` (spanning polychrome figurative *opus musivum / opus vermiculatum*, rectilinear and curved *opus regulatum / opus tessellatum* stone pavements, and irregular polygonal *opus palladianum*).

Across these panels, individual stone and glass tiles (*tesserae*) sit in lime, sand, or cement mortar beds (`100` to `1,800+` unclipped tesserae per mosaic). Tesserae may be darker, brighter, or iso-luminant relative to the mortar, with internal marble veins, travertine cracks, or glaze highlights. Segment every tessera from the mortar bed and compute the geometric, *andamento* course-alignment, and photometric metrics below.

---

## Geometric & Photometric Definitions

Let an image have width $W$ and height $H$ (`0`-indexed pixel coordinates $x \in [0, W-1]$, $y \in [0, H-1]$).

1. **Individual Tesserae & Unclipped Interior Filtering:**
   - Each physical stone or glass tile (excluding the interstitial mortar network and any missing mortar-only *lacunae*) forms one 4-connected tessera region with area $A_k \ge 25\text{ px}^2$.
   - A tessera is **unclipped** iff its pixel bounding box $[x_{\min}, x_{\max}] \times [y_{\min}, y_{\max}]$ maintains at least `3 px` clearance from all four image borders:
     $$x_{\min} \ge 3, \quad y_{\min} \ge 3, \quad x_{\max} \le W - 4, \quad y_{\max} \le H - 4$$
   - **`unclipped_tessera_count`**: Integer count $N$ of unclipped tesserae in the panel.

2. **Stone-to-Bed Area Packing (`tessera_packing_fraction`):**
   - Over the interior window $[3, W-3) \times [3, H-3)$ of area $(W - 6)(H - 6)$, report the fraction of pixels belonging to any foreground tessera (including border-adjacent tessera pixels inside that window) rather than interstitial mortar.

3. **Tessera Elongation (`median_aspect_ratio`):**
   - For each unclipped tessera $k \in \{1, \dots, N\}$, compute the $2 \times 2$ covariance matrix of its integer pixel coordinates $(x, y)$ with eigenvalues $\lambda_{1,k} \ge \lambda_{2,k} > 0$. Its principal inertia aspect ratio is $r_k = \sqrt{\lambda_{1,k} / \lambda_{2,k}} \ge 1.0$. Report $\operatorname{median}_{k=1..N}(r_k)$.

4. **4-Fold *Andamento* Course-Alignment Order (`course_alignment_order_r4`):**
   - Because cubical and rectangular tesserae possess $90^\circ$ four-fold edge symmetry, let $\theta_k$ be the side orientation angle of unclipped tessera $k$'s minimum-area bounding rectangle (`cv2.minAreaRect`, invariant modulo $90^\circ$). Define the 4-fold course-alignment order parameter:
     $$R_4 = \frac{1}{N}\left|\sum_{k=1}^{N} e^{i 4 \theta_k}\right| \in [0, 1]$$
     ($R_4 \to 1$ on orthogonal grid *opus regulatum*; $R_4 \to 0$ on isotropic *opus palladianum* or $360^\circ$-curving figurative *andamento*).

5. **Raw-Pixel Polychrome Luminance Diversity (`tessera_luma_iqr`):**
   - Convert RGB pixels to BT.601 luminance $Y(x, y) = 0.299 R + 0.587 G + 0.114 B \in [0, 255]$.
   - For each unclipped tessera $k$, erode its binary mask by a $3 \times 3$ square kernel with zero-padded exterior (`BORDER_CONSTANT=0`, falling back to uneroded if empty) to exclude mortar bleed, and let $Y_k$ be the median luminance of its eroded pixels.
   - Report the interquartile range $\operatorname{IQR}(Y) = Q_{75}(Y_1, \dots, Y_N) - Q_{25}(Y_1, \dots, Y_N)$.

---

## Output Format (`/workspace/answer.json`)

Write one UTF-8 JSON object (`<= 2 MiB` file size, `<= 64`-char numeric tokens):

```json
{
  "mosaics": {
    "mosaic_01": {
      "unclipped_tessera_count": "<int>",
      "tessera_packing_fraction": "<float_0_to_1>",
      "median_aspect_ratio": "<float_ge_1>",
      "course_alignment_order_r4": "<float_0_to_1>",
      "tessera_luma_iqr": "<non_negative_float>"
    }
  },
  "cohort_summary": {
    "total_unclipped_tesserae": "<int>",
    "polychrome_mosaic_ids": ["<mosaic_id>"],
    "rectilinear_opus_regulatum_ids": ["<mosaic_id>"]
  }
}
```

### Binary Grading Criteria (`reward = 1` iff ALL hold, else `0`)

- Strict JSON: exact keys (`mosaic_01`..`mosaic_10`), no extra/missing/duplicate/padded keys, finite numbers only (booleans, `NaN`, `Infinity` rejected; integers required for integer fields).
- Per mosaic (`Decimal` inclusive):
  - `|unclipped_tessera_count - gt| <= max(6, round(0.06 * gt))`;
  - `|tessera_packing_fraction - gt| <= 0.025`;
  - `|median_aspect_ratio - gt| <= 0.055`;
  - `|course_alignment_order_r4 - gt| <= 0.060`;
  - `|tessera_luma_iqr - gt| <= 4.5`.
- `cohort_summary`:
  - `|total_unclipped_tesserae - gt| <= round(0.04 * gt)`;
  - `polychrome_mosaic_ids`: exact lexicographically sorted IDs of mosaics with `tessera_luma_iqr >= 45.0`;
  - `rectilinear_opus_regulatum_ids`: exact lexicographically sorted IDs of mosaics with `course_alignment_order_r4 >= 0.70`.
