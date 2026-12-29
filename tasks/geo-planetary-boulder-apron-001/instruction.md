# Planetary Boulder-Apron Geomorphology: Packing, Size-Frequency & Relief Dipole

You are given **10 overhead `500 × 500` 8-bit grayscale panels** at `/workspace/site_01.png`..`/workspace/site_10.png` spanning Lunar Reconnaissance Orbiter NAC ejecta aprons, Mars Reconnaissance Orbiter HiRISE plains, and terrestrial volcanic/glacial planetary-analog boulder fields.

Under oblique illumination, positive-relief boulders exhibit a bright sunward slope paired with an anti-solar cast shadow, whereas impact micro-craters exhibit inverted rim/floor polarity, Martian plains contain flat dark albedo blotches without relief, and bedrock outcrops exhibit fracture joints without detached clast margins. Segment the physical rock footprint of every detached positive-relief boulder (excluding its detached exterior cast shadow, craters, flat albedo spots, and in-situ bedrock slabs) and compute the raster-defined metrics below.

---

## Raster Geometric & Photometric Definitions (`500 × 500` Grid)

Each panel has $W = H = 500$ ($250{,}000$ pixels), `0`-indexed coordinates $x, y \in \{0, \dots, 499\}$, and intensity $I(y, x) \in [0, 255]$.

1. **Boulder Footprints & Graded Interior Filter (`boulder_count`):**
   - Let each detached boulder $k$ have binary footprint mask $M_k \in \{0, 1\}^{500 \times 500}$ and pixel area $A_k = \sum_{y,x} M_k(y, x)$. Let $M_{\text{all}} = \bigvee_k M_k$ be the binary union of all detached boulder footprints in the panel (including border-touching and sub-cutoff clasts).
   - A boulder $M_i$ is **graded interior** iff:
     1. **Strict `2 px` border clearance:** $M_i(y, x) = 0$ on the outer `2 px` frame ($x \in \{0, 1, 498, 499\}$ or $y \in \{0, 1, 498, 499\}$), so all foreground pixels lie inside $[2, 497] \times [2, 497]$; and
     2. **SFD completeness cutoff:** $A_i \ge 30\text{ px}^2$ ($D_i \ge 6.18\text{ px}$).
   - **`boulder_count`**: Integer count $N$ of graded interior boulders.

2. **Interior Boulder Areal Packing (`areal_packing_fraction`):**
   - Let $M_{\text{int}} = \bigvee_{i=1}^{N} M_i$ be the binary union of the $N$ graded interior masks. Report $\phi = \frac{1}{250{,}000}\sum_{y,x} M_{\text{int}}(y, x) \in (0, 1)$.

3. **Size-Frequency Spread (`eq_diam_iqr_px`):**
   - With equivalent circular diameter $D_i = 2\sqrt{A_i / \pi}$ (px) for $i = 1 \dots N$, report $\operatorname{IQR}(D) = Q_{75}(D) - Q_{25}(D)$ (linear percentile interpolation).

4. **Clark–Evans Spatial Dispersion (`clark_evans_r`):**
   - With pixel centroids $(\bar{x}_i, \bar{y}_i) = \frac{1}{A_i}\sum_{M_i(y,x)=1} (x, y)$ and nearest-neighbor distances $r_i = \min_{j \neq i} \sqrt{(\bar{x}_i - \bar{x}_j)^2 + (\bar{y}_i - \bar{y}_j)^2}$, let $\bar{r}_{\text{obs}} = \frac{1}{N}\sum_{i=1}^{N} r_i$ and $\bar{r}_{\text{exp}} = \frac{1}{2\sqrt{N / 250{,}000}}$. Report $R = \bar{r}_{\text{obs}} / \bar{r}_{\text{exp}}$.

5. **Sunlit-to-Shadow Rim Dipole (`rim_shadow_dipole_8bit`):**
   - Dilate each graded interior $M_i$ once with a $7 \times 7$ elliptical kernel (`cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))`) using zero-padded borders (`borderType=cv2.BORDER_CONSTANT, borderValue=0`) to get $D_i^{\text{dil}}$.
   - Define exterior collar $C_i = (D_i^{\text{dil}} = 1) \land (M_{\text{all}} = 0)$, falling back to $(D_i^{\text{dil}} = 1) \land (M_i = 0)$ if $|C_i| < 3$.
   - Report $\frac{1}{N}\sum_{i=1}^{N} \bigl(Q_{75}(I[M_i = 1]) - Q_{25}(I[C_i])\bigr)$.

---

## Output Format (`/workspace/answer.json`)

Write one UTF-8 JSON object (`<= 2 MiB` file size, `<= 64`-char numeric tokens):

```json
{
  "sites": {
    "site_01": {
      "boulder_count": "<int>",
      "areal_packing_fraction": "<float_0_to_1>",
      "eq_diam_iqr_px": "<positive_float>",
      "clark_evans_r": "<positive_float>",
      "rim_shadow_dipole_8bit": "<float>"
    }
  },
  "cohort_summary": {
    "total_interior_boulders": "<int>",
    "high_packing_site_ids": ["<site_id>"],
    "coarse_sfd_tail_site_ids": ["<site_id>"],
    "high_relief_dipole_site_ids": ["<site_id>"]
  }
}
```

### Binary Grading Criteria (`reward = 1` iff ALL hold, else `0`)

- Strict JSON: exact keys (`site_01`..`site_10`), no extra/missing/duplicate/padded keys, finite numbers only (booleans, `NaN`, `Infinity` rejected; integers required for integer fields).
- Per site (`Decimal` inclusive):
  - `|boulder_count - gt| <= max(6, round(0.07 * gt))`;
  - `|areal_packing_fraction - gt| <= 0.022`;
  - `|eq_diam_iqr_px - gt| <= 0.55`;
  - `|clark_evans_r - gt| <= 0.042`;
  - `|rim_shadow_dipole_8bit - gt| <= 3.20`.
- `cohort_summary`:
  - `|total_interior_boulders - gt| <= round(0.04 * gt)`;
  - `high_packing_site_ids`: exact sorted IDs of sites with `areal_packing_fraction >= 0.1540`;
  - `coarse_sfd_tail_site_ids`: exact sorted IDs of sites with `eq_diam_iqr_px >= 7.20`;
  - `high_relief_dipole_site_ids`: exact sorted IDs of sites with `rim_shadow_dipole_8bit >= 48.50`.
