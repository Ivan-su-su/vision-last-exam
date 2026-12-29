You are given **12 transmission and scanning electron microscopy (TEM / SEM) micrographs** of sintered, stacked, and overlapping nanoparticle/microparticle agglomerates:

- `/workspace/micrographs/micrograph_01.png` through `/workspace/micrographs/micrograph_12.png`

No auxiliary sidecar files are provided. Every micrograph contains an embedded printed physical scale bar (`nm` or `µm`/`um`). Across the 12 micrographs, physical magnifications span three orders of magnitude and morphologies include 3D multi-layer sintered spheres, stacked nanorods, concave dogbone nanorods, faceted nanocubes/nanoplates with Bragg diffraction contrast, semi-transparent mesoporous silica nanospheres with Beer-Lambert overlap lenses, and polydisperse 3D alloy powder particles with sintered satellites.

---

### Physical & Mathematical Definitions (`ISO 13322-1:2014` Static Image Analysis)

For each micrograph `micrograph_01` .. `micrograph_12` of width $W$ and height $H$:

1. **Active Micrograph Field of View (FOV)**:
   - On panels without a separate bottom instrument status banner (`10` panels), the active FOV is $[0, W) \times [0, H)$ ($H_{\mathrm{fov}} = H$).
   - On panels with a separate bottom horizontal microscope metadata banner displaying acquisition parameters (`HV`/`EHT`, `WD`, `mag`/`Mag`, etc.; `2` SEM panels), the active FOV is $[0, W) \times [0, H_{\mathrm{fov}})$, terminating immediately above that bottom banner's horizontal top edge.

2. **Physical Scale-Bar Calibration (`scale_nm_per_px`)**:
   - Read the printed scale-bar length $L_{\mathrm{nm}}$ in **nanometers** ($1\,\mu\mathrm{m} = 1000\,\mathrm{nm}$) and measure its horizontal pixel span $L_{\mathrm{px}}$:
     - Solid rectangular bars: horizontal end-to-end length between left and right 50% intensity-transition midpoints (FWHM).
     - Vertical end-tick bars (`|---|`): horizontal center-to-center distance between left and right vertical end-ticks.
   - Set $\texttt{scale\_nm\_per\_px} = L_{\mathrm{nm}} / L_{\mathrm{px}}$ $[\mathrm{nm/px}]$.

3. **3D Amodal Particle Enumeration & Unclipped-Interior Rule (`unclipped_particle_count`)**:
   - Particles touch, sinter, or overlap in 3D projection. Each physical particle $i$ has a **complete 2D amodal projected contour** $P_i$ reconstructed across particle-on-particle depth occlusions (ignoring overlaid scale-bar or subfigure text).
   - Per `ISO 13322-1:2014`, particle $i$ is **unclipped** iff its complete 2D amodal contour $P_i$ lies strictly inside $[0, W) \times [0, H_{\mathrm{fov}})$ without contacting any of the four active FOV boundaries (clearance $> 2\text{ px}$ from $x = 0$, $y = 0$, $x = W - 1$, and $y = H_{\mathrm{fov}} - 1$). Border-clipped particles have unobservable exterior area and are excluded from both `unclipped_particle_count` and diameter quantiles.

4. **Area-Equivalent Circular Diameter Quantiles (`d10_nm`, `d50_nm`, `d90_nm`)**:
   - For each of the $N = \texttt{unclipped\_particle\_count}$ unclipped particles, let $A_{\mathrm{px}}(P_i)$ be the enclosed area of $P_i$ in $\mathrm{px}^2$ and define its area-equivalent circular diameter:
     $$d_i = \texttt{scale\_nm\_per\_px} \cdot 2\sqrt{\frac{A_{\mathrm{px}}(P_i)}{\pi}}\quad [\mathrm{nm}].$$
   - Sort $d_{(1)} \le d_{(2)} \le \dots \le d_{(N)}$. Using linear empirical quantiles (Hyndman-Fan Type 7 / `numpy.percentile(..., [10, 50, 90], method="linear")`), for $p \in \{0.10, 0.50, 0.90\}$ let $h = 1 + p(N - 1)$, $k = \lfloor h \rfloor$, $\gamma = h - k$, and $Q(p) = (1 - \gamma)d_{(k)} + \gamma d_{(\min(k+1, N))}$, giving `d10_nm` $= Q(0.10)$, `d50_nm` $= Q(0.50)$, and `d90_nm` $= Q(0.90)$.

---

### Output Format & Grading Rules

Write strict UTF-8 JSON to `/workspace/answer.json` matching this exact schema (placeholder zeros shown):

```json
{
  "micrographs": {
    "micrograph_01": {
      "unclipped_particle_count": 0,
      "scale_nm_per_px": 0.0,
      "d10_nm": 0.0,
      "d50_nm": 0.0,
      "d90_nm": 0.0
    },
    "micrograph_02": {
      "unclipped_particle_count": 0,
      "scale_nm_per_px": 0.0,
      "d10_nm": 0.0,
      "d50_nm": 0.0,
      "d90_nm": 0.0
    }
  }
}
```

- Top-level JSON must have exact key `"micrographs"` mapping `"micrograph_01"` .. `"micrograph_12"` (no missing, extra, duplicate, or whitespace-padded keys).
- For every micrograph:
  - `unclipped_particle_count`: positive integer satisfying $|N_{\mathrm{pred}} - N_{\mathrm{gt}}| \le \max(2,\; 0.05\,N_{\mathrm{gt}})$ inclusive.
  - `scale_nm_per_px`: positive finite number satisfying $|s_{\mathrm{pred}} - s_{\mathrm{gt}}| \le 0.065\,s_{\mathrm{gt}}$ inclusive ($\pm 6.5\%$).
  - `d10_nm`, `d50_nm`, `d90_nm`: positive finite numbers with $\texttt{d10\_nm} \le \texttt{d50\_nm} \le \texttt{d90\_nm}$, each satisfying $|q_{\mathrm{pred}} - q_{\mathrm{gt}}| \le 0.075\,q_{\mathrm{gt}}$ inclusive ($\pm 7.5\%$).
- Reward is binary `{0, 1}`: `1` iff all 60 values across all 12 micrographs pass simultaneously.
