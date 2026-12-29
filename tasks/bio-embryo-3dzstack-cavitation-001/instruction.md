# 3D Live-Cell Mammalian Embryogenesis Z-Stack Morphometry & Blastocoel Cavitation

You are given **10 silent 3D fluorescence Z-stack fly-through videos** in `/workspace`: `embryo_01.mp4`..`embryo_10.mp4` (`160×160` px, `10 fps`, **51 frames** $z \in \{0,\dots,50\}$). Each video sweeps monotonically through 51 optical $Z$-sections of a distinct live pre-implantation mouse embryo expressing histone `H2B-mRFP1` chromatin fluorescence (20× oil objective), spanning morulae through cavitated blastocysts where widefield axial point-spread cones smear nuclei across adjacent $Z$-planes and stacked Inner Cell Mass (ICM) nuclei overlap along $Z$.

Reconstruct every physical 3D blastomere nucleus as a disjoint 3D voxel mask $M_i \subset \{0,\dots,50\}\times\{0,\dots,159\}\times\{0,\dots,159\}$ and write `/workspace/answer.json`.

## 1. Physical 3D Calibration & Metric Definitions

All 10 videos share anisotropic physical voxel spacing $(\Delta x, \Delta y, \Delta z) = (0.80,\, 0.80,\, 1.75)\ \mu\text{m}$ ($V_{\text{vox}} = 0.80 \times 0.80 \times 1.75 = 1.12\ \mu\text{m}^3$). Include all physical 3D blastomere nuclei with volume $V_i = 1.12\,|M_i| \ge 120.0\ \mu\text{m}^3$ (equivalently $|M_i| \ge 108$ voxels; smaller polar-body micronuclei and sub-nuclear fragments are excluded), indexed $i \in \{1,\dots,N\}$.

Treat voxel $(z, y, x) \in M_i$ ($x, y \in \{0,\dots,159\}$, $z \in \{0,\dots,50\}$) as centered at $(x+0.5,\, y+0.5,\, z+0.5)$, giving 3D centroid $\mathbf{c}_i = (c_{i,x},\, c_{i,y},\, c_{i,z})$ in $\mu\text{m}$:
$$c_{i,x} = \frac{0.80}{|M_i|}\sum_{(z,y,x)\in M_i}(x + 0.5),\quad c_{i,y} = \frac{0.80}{|M_i|}\sum_{(z,y,x)\in M_i}(y + 0.5),\quad c_{i,z} = \frac{1.75}{|M_i|}\sum_{(z,y,x)\in M_i}(z + 0.5).$$

1. **Per-Embryo 3D Metrics (`embryo_01`..`embryo_10`):**
   - `blastomere_3d_count` (int in $[2, 500]$): $N$, count of 3D blastomere nuclei ($V_i \ge 120.0\ \mu\text{m}^3$, $|M_i| \ge 108$).
   - `z_stacked_occlusion_pair_count` (int in $[0, 125000]$): count of unordered pairs $1 \le i < j \le N$ axially stacked along $Z$, meaning lateral $XY$ centroid distance $\sqrt{(c_{i,x}-c_{j,x})^2 + (c_{i,y}-c_{j,y})^2} \le 7.55\ \mu\text{m}$ **and** axial $Z$ centroid distance $|c_{i,z} - c_{j,z}| \ge 5.25\ \mu\text{m}$.
   - `median_nuclear_volume_um3` (float in $[20.0, 50000.0]$, round to 2 decimals): $\operatorname{median}_{i=1..N}(1.12\,|M_i|)$ in $\mu\text{m}^3$ (`numpy.median`).
   - `blastocoel_cavity_dipole_um` (float in $[0.0, 200.0]$, round to 4 decimals): 3D Euclidean offset $\|\bar{\mathbf{c}} - \mathbf{c}_{\text{env}}\|_2$ in $\mu\text{m}$ between mean centroid $\bar{\mathbf{c}} = \frac{1}{N}\sum_{i=1}^N \mathbf{c}_i$ and 3D centroid bounding-box midpoint $\mathbf{c}_{\text{env}}$, where $c_{\text{env},d} = \frac{1}{2}(\min_{1\le i\le N} c_{i,d} + \max_{1\le i\le N} c_{i,d})$ for $d \in \{x, y, z\}$ (measuring eccentric blastocoel cavitation).
   - `trophectoderm_shell_radial_cv` (float in $[0.0, 5.0]$, round to 4 decimals): population CV (`ddof=0`) of 3D radial distances $r_i = \|\mathbf{c}_i - \mathbf{c}_{\text{env}}\|_2$, i.e. $\sqrt{\frac{1}{N}\sum_{i=1}^N (r_i - \bar{r})^2} / \bar{r}$ where $\bar{r} = \frac{1}{N}\sum_{i=1}^N r_i$.

2. **Cohort Summary (`cohort_summary`):**
   - `total_blastomere_3d_count` (int in $[20, 5000]$): $\sum_{m=1}^{10} N_m$.
   - `large_nucleus_embryo_ids`: sorted embryo IDs with `median_nuclear_volume_um3` $\ge 1597.40$.
   - `eccentric_blastocoel_embryo_ids`: sorted embryo IDs with `blastocoel_cavity_dipole_um` $\ge 6.4913$.
   - `high_radial_dispersion_embryo_ids`: sorted embryo IDs with `trophectoderm_shell_radial_cv` $\ge 0.1816$.

## 2. Output Schema & Grading (`/workspace/answer.json`)

Write UTF-8 JSON (`<= 2 MiB` = `2,097,152` bytes, finite numeric tokens `<= 64` chars within `1e±200`; booleans, `NaN`/`Infinity`, UTF-16 surrogates, and extra/duplicate/whitespace-padded keys rejected) with exact keys `"embryos"` (`"embryo_01"`..`"embryo_10"`) and `"cohort_summary"`:
```json
{
  "embryos": {
    "embryo_01": {
      "blastomere_3d_count": "<int>",
      "z_stacked_occlusion_pair_count": "<int>",
      "median_nuclear_volume_um3": "<float>",
      "blastocoel_cavity_dipole_um": "<float>",
      "trophectoderm_shell_radial_cv": "<float>"
    }
  },
  "cohort_summary": {
    "total_blastomere_3d_count": "<int>",
    "large_nucleus_embryo_ids": ["..."],
    "eccentric_blastocoel_embryo_ids": ["..."],
    "high_radial_dispersion_embryo_ids": ["..."]
  }
}
```

**Binary Reward (`{0, 1}`):** Reward is `1` iff all 54 graded entries pass: every embryo satisfies `|pred - gt| <= 2` on `blastomere_3d_count`, `<= 3` on `z_stacked_occlusion_pair_count`, `<= 78.0` on `median_nuclear_volume_um3`, `<= 0.50` on `blastocoel_cavity_dipole_um`, and `<= 0.0125` on `trophectoderm_shell_radial_cv`; `total_blastomere_3d_count` is within `±10` inclusive; and all three embryo-ID lists match ground truth as exact sets of unique valid IDs.
