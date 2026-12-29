# Stomatal Complex & Pore Morphometry Across 12 *Sorghum bicolor* Micrographs

Inspect the 12 *Sorghum bicolor* epidermal micrographs in `/workspace/micrographs/` (`micrograph_01.jpg`..`micrograph_12.jpg`, `2592×1944` or `2560×2048` RGB; no sidecars or EXIF). Segment every unclipped 4-cell stomatal complex, classify open vs. closed pores, measure nested area ratios, and compute the dominant stomatal-file orientation, writing `/workspace/answer.json`.

## Definitions

1. **Active Tissue FOV, 4-Cell Complex (`A_complex`) & Unclipped Rule (`unclipped_stomata_count`)**
   - An opaque light-gray footer strip sits below the tissue frame (`y >= 1896` on `2592×1944` $\Rightarrow H_{\mathrm{fov}} = 1896$, rows $y \in [0, 1895]$; `y >= 1997` on `2560×2048` $\Rightarrow H_{\mathrm{fov}} = 1997$, rows $y \in [0, 1996]$). The **active tissue FOV** is $[0, W) \times [0, H_{\mathrm{fov}})$ (top-left origin, $+x$ right, $+y$ down). Where a semi-transparent HUD or scale-bar overlay overlaps tissue inside $[0, W) \times [0, H_{\mathrm{fov}})$, reconstruct the full smooth 2D oval contour across the overlay.
   - Each grass stomatal complex is a 4-cell ovoid unit: paired central **dumbbell guard cells** (plus any open pore slit) flanked laterally by two **subsidiary cells**. Let $A_{\mathrm{complex}, i}$ ($\mathrm{px}^2$) be the 2D area inside the outer 4-cell boundary.
   - Include a complex in the **unclipped cohort** ($N_{\mathrm{uncl}}$) iff its outer 4-cell boundary has $\ge 4\text{ px}$ clearance from all four active-FOV borders ($\min x \ge 4$, $\min y \ge 4$, $\max x \le W - 5$, $\max y \le H_{\mathrm{fov}} - 5$). Exclude complexes clipped by or crossing any active-FOV border (including $y = H_{\mathrm{fov}}$) from all 5 metrics.

2. **Open Pore Census (`open_pore_stomata_count`)**
   - Unclipped complexes are **closed** ($A_{\mathrm{pore}} = 0$: guard cells meet along a bright refractive contact seam) or **open** ($A_{\mathrm{pore}} > 0$: guard cells separate centrally to expose a lenticular/slit-like pore lumen). Report `open_pore_stomata_count` ($N_{\mathrm{open}}$) as the integer count of open unclipped complexes ($0 \le N_{\mathrm{open}} \le N_{\mathrm{uncl}}$).

3. **Nested Guard-to-Complex Area Ratio (`median_guard_to_complex_ratio`)**
   - Let $A_{\mathrm{guard}, i}$ be the 2D area enclosed by the central paired dumbbell guard-cell apparatus (including any enclosed pore slit, excluding the two flanking subsidiary cells; $0 < A_{\mathrm{guard}, i} \le A_{\mathrm{complex}, i}$). Report the **sample median** of $A_{\mathrm{guard}, i} / A_{\mathrm{complex}, i}$ over all $N_{\mathrm{uncl}}$ unclipped complexes.

4. **Mean Open-Pore Aperture Percentage (`mean_open_pore_to_complex_pct`)**
   - If $N_{\mathrm{open}} > 0$, report the **arithmetic mean** of $100 \times (A_{\mathrm{pore}, j} / A_{\mathrm{complex}, j})$ over all $N_{\mathrm{open}}$ open unclipped complexes (percentage points, `0`..`100`); if $N_{\mathrm{open}} = 0$, report `0.0`.

5. **Dominant Stomatal File Axial Orientation (`dominant_stomatal_axis_deg`)**
   - In image coordinates ($0^\circ = +x$ right, $90^\circ = +y$ down, clockwise), let $\theta_i \in [0^\circ, 180^\circ)$ be the undirected major-axis angle (principal second-moment axis) of the $i$-th unclipped guard-cell apparatus. Report the $180^\circ$-periodic axial circular mean:
     $$\bar{\theta} = \left(\frac{1}{2}\operatorname{atan2}\!\left(\sum_{i=1}^{N_{\mathrm{uncl}}} \sin(2\theta_i),\; \sum_{i=1}^{N_{\mathrm{uncl}}} \cos(2\theta_i)\right)\right) \bmod 180^\circ \;\in [0^\circ, 180^\circ).$$

## Grading & Output Schema (`/workspace/answer.json`)

Reward is binary `{0, 1}` (`1` iff all 60 values across `micrograph_01`..`micrograph_12` pass simultaneously): `unclipped_stomata_count` within $\pm\max(3,\; 0.06\,N_{\mathrm{gt}})$ inclusive; `open_pore_stomata_count` within $\pm\max(2,\; 0.08\,N_{\mathrm{open,gt}})$ inclusive; `median_guard_to_complex_ratio` within $\pm 0.04$ inclusive; `mean_open_pore_to_complex_pct` within $\pm\max(0.45,\; 0.12\,P_{\mathrm{gt}})$ percentage points inclusive; and `dominant_stomatal_axis_deg` wraparound error $\min(|\hat{\theta}-\theta_{\mathrm{gt}}|,\; 180^\circ - |\hat{\theta}-\theta_{\mathrm{gt}}|) \le 4.5^\circ$ inclusive.

Write UTF-8 JSON (`<= 2 MiB`, numeric tokens `<= 64` chars within `1e±200`, no `NaN`/`Infinity`, no extra/duplicate keys) with `"micrograph_01"`..`"micrograph_12"` under `"micrographs"` (placeholder example):

```json
{
  "micrographs": {
    "micrograph_01": {
      "unclipped_stomata_count": 1,
      "open_pore_stomata_count": 0,
      "median_guard_to_complex_ratio": 0.5,
      "mean_open_pore_to_complex_pct": 0.0,
      "dominant_stomatal_axis_deg": 0.0
    }
  }
}
```

`unclipped_stomata_count` ($\ge 1$) and `open_pore_stomata_count` ($0 \le N_{\mathrm{open}} \le N_{\mathrm{uncl}}$) must be JSON integers; the other three fields must be finite JSON numbers in $(0, 1]$, $[0, 100]$, and $[0, 180)$.
