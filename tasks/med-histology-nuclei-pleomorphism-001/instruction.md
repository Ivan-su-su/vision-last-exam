# Solid-Organ Histopathology Nuclear Pleomorphism, Syncytial Crowding & Beer–Lambert Hyperchromasia

You are given **12 brightfield solid-organ histopathology micrographs** in `/workspace`: `field_01.png`..`field_12.png` (8-bit RGB PNGs, $320\times 256$ to $680\times 512$ px across mucosal crypt, glandular, stromal, and parenchymal tissue). Anucleate intravascular red blood cells, mucin vacuoles, lumina, and cytoplasmic granules are **not** nuclei.

Segment every physical cell nucleus as a disjoint pixel mask $M_k \subset \{0,\dots,W-1\}\times\{0,\dots,H-1\}$ and write `/workspace/answer.json`.

## 1. Graded Interior Cohort & Metric Formulas

Let $W, H$ be image width and height ($x \in \{0,\dots,W-1\}$, $y \in \{0,\dots,H-1\}$).

1. **Valid & Interior Nuclei:**
   - Valid nuclei are physical cell nuclei with pixel count $A_k = |M_k| \ge 16$; let $M_{\text{all}} = \bigcup_{A_k \ge 16} M_k$.
   - A valid nucleus $M_i$ is an **unclipped interior nucleus** iff **zero** of its pixels lie in the outer $2\text{-px}$ border frame (every $(x, y) \in M_i$ has $2 \le x \le W - 3$ and $2 \le y \le H - 3$).
   - Let $\{M_1,\dots,M_N\}$ be the graded interior nuclei ($N =$ `interior_nucleus_count`). Border-touching valid nuclei ($A_k \ge 16$) are excluded from $\{M_1,\dots,M_N\}$ but **remain in $M_{\text{all}}$** for proximity and collar exclusion.

2. **Per-Field Metrics (`field_01`..`field_12`):**
   - `interior_nucleus_count` (integer in $[1, 5000]$): $N$.
   - `anisokaryosis_area_cv` (float in $[0.0, 10.0]$, round to 4 decimals): population area CV (`ddof=0`), $\mathrm{CV}_A = \sqrt{\frac{1}{N}\sum_{i=1}^N (A_i - \bar{A})^2} / \bar{A}$ where $\bar{A} = \frac{1}{N}\sum_{i=1}^N A_i$.
   - `median_nuclear_eccentricity` (float in $[0.0, 1.0]$, 4 decimals): median over $i=1..N$ of unit-square second-moment eccentricity $e_i$. With pixel centers $(x+0.5, y+0.5)$ and centroid $(\bar{u}_i, \bar{v}_i)$:
     $$C_{xx} = \frac{1}{A_i}\sum_{(x,y)\in M_i}(x+0.5-\bar{u}_i)^2 + \frac{1}{12},\quad C_{yy} = \frac{1}{A_i}\sum_{(x,y)\in M_i}(y+0.5-\bar{v}_i)^2 + \frac{1}{12},$$
     $$C_{xy} = \frac{1}{A_i}\sum_{(x,y)\in M_i}(x+0.5-\bar{u}_i)(y+0.5-\bar{v}_i),$$
     and eigenvalues $\lambda_{\max,i} \ge \lambda_{\min,i} \ge 0$ of $\begin{pmatrix}C_{xx}&C_{xy}\\C_{xy}&C_{yy}\end{pmatrix}$, $e_i = \sqrt{\max(0,\, 1 - \lambda_{\min,i}/\lambda_{\max,i})}$.
   - `syncytial_contact_fraction` (float in $[0.0, 1.0]$, 4 decimals): fraction $N_{\text{contact}}/N$ of interior nuclei $M_i$ with at least one pixel within squared pixel-center distance $(\Delta x)^2 + (\Delta y)^2 \le 6$ of $M_{\text{all}} \setminus M_i$.
   - `hematoxylin_od_contrast` (float in $[-3.0, 3.0]$, 4 decimals): median over $i=1..N$ of $\Delta\mathrm{OD}_i = \overline{\mathrm{OD}}(M_i) - \overline{\mathrm{OD}}(C_i)$, with $L(p) = 0.299R(p) + 0.587G(p) + 0.114B(p)$ and $\mathrm{OD}(p) = -\log_{10}(\max(L(p), 1.0)/255.0)$. The cytoplasmic ring $C_i$ is all $(x, y) \notin M_{\text{all}}$ at minimum squared pixel-center distance $1 \le (\Delta x)^2 + (\Delta y)^2 \le 12$ from $M_i$ (fallback $\{p \notin M_{\text{all}}\}$ if $|C_i| < 3$). $\overline{\mathrm{OD}}(S)$ is the mean over $S$; medians use `numpy.median`.

3. **Cohort Summary (`cohort_summary`):**
   - `total_interior_nuclei` (integer in $[12, 60000]$): $\sum_{m=1}^{12} N_m$.
   - `anisokaryotic_field_ids`: sorted field IDs with `anisokaryosis_area_cv` $\ge 0.5210$.
   - `syncytial_crowded_field_ids`: sorted field IDs with `syncytial_contact_fraction` $\ge 0.5995$.
   - `hyperchromatic_field_ids`: sorted field IDs with `hematoxylin_od_contrast` $\ge 0.2290$.

## 2. Output Schema & Grading (`/workspace/answer.json`)

Write UTF-8 JSON (`<= 2 MiB`, finite numeric tokens `<= 64` chars within `1e±200`; booleans, `NaN`/`Infinity`, UTF-16 surrogates, and extra/duplicate/whitespace-padded keys rejected) with exact keys `"tissue_fields"` (`"field_01"`..`"field_12"`) and `"cohort_summary"`:
```json
{
  "tissue_fields": {
    "field_01": {
      "interior_nucleus_count": "<int>",
      "anisokaryosis_area_cv": "<float>",
      "median_nuclear_eccentricity": "<float>",
      "syncytial_contact_fraction": "<float>",
      "hematoxylin_od_contrast": "<float>"
    }
  },
  "cohort_summary": {
    "total_interior_nuclei": "<int>",
    "anisokaryotic_field_ids": ["..."],
    "syncytial_crowded_field_ids": ["..."],
    "hyperchromatic_field_ids": ["..."]
  }
}
```

**Binary Reward (`{0, 1}`):** Reward is `1` iff all 64 graded entries pass simultaneously: every field satisfies `|pred - gt| <= 4` on `interior_nucleus_count`, `<= 0.032` on `anisokaryosis_area_cv`, `<= 0.022` on `median_nuclear_eccentricity`, `<= 0.040` on `syncytial_contact_fraction`, and `<= 0.016` on `hematoxylin_od_contrast`; `total_interior_nuclei` is within `±18` inclusive; and all three field-ID lists match ground truth as exact sets of unique valid IDs.
