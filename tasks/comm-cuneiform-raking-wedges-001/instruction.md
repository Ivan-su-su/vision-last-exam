You are given **8 weathered Mesopotamian clay cuneiform tablet faces** (`tablet_01` through `tablet_08`), each captured at identical pixel resolution `(W, H)` under two complementary 3D surface renderings (`16` images total, zero auxiliary sidecar files):

- `/workspace/tablets/tablet_01_raking.png` and `/workspace/tablets/tablet_01_relief.png`
- ...
- `/workspace/tablets/tablet_08_raking.png` and `/workspace/tablets/tablet_08_relief.png`

Each `*_raking.png` is a directional top-left raking-light rendering of the 3D-scanned clay surface (exposing bright/dark slope dipoles across triangular stylus heads while suppressing shallow surface roughness, though strokes parallel to the raking azimuth lose shadow contrast). Each `*_relief.png` is a pixel-registered 3D multi-scale curvature relief rendering on the identical `(W, H)` grid (exposing recessed stylus trough floors regardless of stroke azimuth, alongside register-ruling grooves and clay erosion pits). No knowledge of Sumerian or Akkadian vocabulary is required; all targets are geometric properties of the 3D stylus impressions.

---

### Geometric & Epigraphic Definitions

1. **Full-Tablet 4-Class Stylus Wedge Census**:
   - Cuneiform signs are composed of individual 3D triangular-stylus wedge impressions (`PaleoCodage` geometric stroke classes). Do **not** count horizontal register-ruling grooves, clay fracture cracks, or erosion pits. Across the entire tablet face (including any wedges extending onto the curved right margin), classify and count every individual stylus wedge impression into four mutually exclusive classes:
     - `vertical_wedge_count` (type `a`): upright vertical wedges with the broader triangular stylus head at top and the drawn shaft extending downward ($+y$).
     - `horizontal_wedge_count` (type `b`): horizontal wedges with the broader triangular stylus head at left and the drawn shaft extending rightward ($+x$).
     - `oblique_wedge_count` (types `c, d, e, f`): diagonal elongated wedges having a distinct drawn shaft tilted obliquely between horizontal and vertical (e.g., head top-left to tail bottom-right `c`, head bottom-left to tail top-right `d`, or reverse diagonals `e, f`).
     - `winkelhaken_count` (type `w`): compact triangular/chevron corner-hook impressions (`Winkelhaken`) pressed with the stylus corner without an elongated drawn tail shaft.

2. **Designated Target Sign Bounding Box & Constituent Wedge Correspondence**:
   - Each tablet's text rows run top to bottom (`Line 1` is the topmost row of signs) and signs within a row run left to right (`1st` is leftmost). Locate the single designated cuneiform sign per tablet:
     - `tablet_01`: Line `2` from top, `1st` (leftmost) sign
     - `tablet_02`: Line `1` from top, `2nd` sign from left
     - `tablet_03`: Line `4` from top, `3rd` (rightmost) sign
     - `tablet_04`: Line `3` from top, `1st` (leftmost) sign
     - `tablet_05`: Line `5` from top, `2nd` sign from left
     - `tablet_06`: Line `1` from top, `1st` (leftmost) sign
     - `tablet_07`: Line `3` from top, `2nd` sign from left
     - `tablet_08`: Line `4` from top, `2nd` sign from left
   - Report:
     - `target_sign_bbox`: `[x_min, y_min, x_max, y_max]` in pixel coordinates ($0 \le x_{\min} < x_{\max} \le W$, $0 \le y_{\min} < y_{\max} \le H$, origin `(0, 0)` at top-left) tightly enclosing all constituent wedge impressions of that target sign.
     - `target_sign_wedge_count`: total number of individual constituent wedges (across all four wedge classes combined) belonging to that target sign.

---

### Output Format & Grading Rules

Write strict UTF-8 JSON (`<= 2 MiB`, numeric tokens `<= 64` chars within `1e±200`) to `/workspace/answer.json` matching this exact schema (placeholder zeros shown):

```json
{
  "tablets": {
    "tablet_01": {
      "vertical_wedge_count": 0,
      "horizontal_wedge_count": 0,
      "oblique_wedge_count": 0,
      "winkelhaken_count": 0,
      "target_sign_bbox": [0.0, 0.0, 1.0, 1.0],
      "target_sign_wedge_count": 0
    }
  }
}
```

- Top-level JSON must have exact key `"tablets"` mapping `"tablet_01"` .. `"tablet_08"` (no missing, extra, duplicate, or whitespace-padded keys; no `NaN`/`Infinity`).
- For every tablet:
  - `vertical_wedge_count`: non-negative integer within $\pm\max(6,\; 0.35\,N_{\mathrm{gt}})$ inclusive.
  - `horizontal_wedge_count`: non-negative integer within $\pm\max(6,\; 0.45\,N_{\mathrm{gt}})$ inclusive.
  - `oblique_wedge_count`: non-negative integer within $\pm\max(6,\; 0.52\,N_{\mathrm{gt}})$ inclusive.
  - `winkelhaken_count`: non-negative integer within $\pm\max(11,\; 0.52\,N_{\mathrm{gt}})$ inclusive.
  - `target_sign_bbox`: 4-element numeric array `[x_min, y_min, x_max, y_max]` with $0 \le x_{\min} < x_{\max} \le W$, $0 \le y_{\min} < y_{\max} \le H$, achieving 2D bounding-box $\mathrm{IoU} \ge 0.60$ inclusive.
  - `target_sign_wedge_count`: positive integer within $\pm 3$ of ground truth inclusive.
- Reward is binary `{0, 1}`: `1` iff all 48 entries across `tablet_01` .. `tablet_08` pass simultaneously.
