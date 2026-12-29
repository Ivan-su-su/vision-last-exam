# Craniovertebral Alizarin-Red Osteology & Morphometrics

Inspect 10 ventral brightfield zebrafish micrographs (`1680×1020` 8-bit RGB PNGs) in `/workspace`: `specimen_01.png`..`specimen_10.png` (keys `"specimen_01"`..`"specimen_10"`). Mineralized bone is stained purple-red with Alizarin Red S (snout left, tail right). Write strict JSON to `/workspace/answer.json`.

## 1. Canonical 25-Element Inventory

Evaluate mineralization across **25 canonical structures** (`<= 1` per element: **3 unpaired midline** + **11 bilateral pairs = 22 paired**):
- **3 Midline**: `P` (*parasphenoid*, median dagger-shaped bone between eyes); `N` (*notochord sheath*, axial rod caudal to `P`); `VC` (*vertebral column*, **single element**: `1` iff `>= 1` centrum caudal to `N` is mineralized, `0` otherwise — never sum multiple centra).
- **11 Bilateral Pairs** (`0`, `1`, or `2` per pair): (1) `D1/D2` (*dentary*): rostral lower-jaw rami; (2) `M1/M2` (*maxilla*): upper-jaw rods external to `D1/D2`; (3) `EN1/EN2` (*entopterygoid*): inner-orbital palatal blades toward `CH1/CH2`; (4) `CH1/CH2` (*ceratohyal*): hyoid bars diverging beside mid-`P`; (5) `Br1a/Br1b` (*outer branchiostegal ray*): long rays medial to `Hm, Op`; (6) `Br2a/Br2b` (*inner branchiostegal ray*): shorter rays between `CH` and `Br1` (often delayed/unilateral); (7) `Hm1/Hm2` (*hyomandibular*): plates postero-external to `Br1`, anterior to `Op`; (8) `Op1/Op2` (*opercle*): fan-shaped gill-cover bones; (9) `CB1/CB2` (*ceratobranchial 5*): oblique pharyngeal arches over anterior `N`; (10) `CL1/CL2` (*cleithrum*): sigmoid pectoral struts crossing `CB` beside `N`; (11) `Oc1/Oc2` (*occipital arch*): plates flanking `N` caudal/medial to `CL` (often delayed/unilateral).

## 2. Per-Specimen Metrics (`(x, y)` 0-indexed, `x in [0, 1679]`, `y in [0, 1019]`)

1. `ossified_element_count` (`int`, `0 <= n <= 25`): Mineralized canonical elements present out of 25.
2. `unilateral_agenesis_pair_count` (`int`, `0 <= u <= 11`): Bilateral pairs (`D, M, EN, CH, Br1, Br2, Hm, Op, CB, CL, Oc`) with **exactly one** mineralized antimere (left XOR right).
3. `branchiostegal_ray_count` (`int`, `0 <= br <= 4`): Mineralized rays present among `{Br1a, Br1b, Br2a, Br2b}`.
4. `opercular_to_parasphenoid_span_ratio` (`float`, round `4` decimals, `0 < r <= 10`): With `c_Op1, c_Op2` pixel centroids of filled masks `Op1, Op2` and `L_P = max_{u, v in P} ||u - v||_2` over filled mask `P`, report `||c_Op1 - c_Op2||_2 / L_P`.
5. `craniofacial_apex_angle_deg` (`float`, round `2` decimals, `0 < theta < 180`): With `c_D1, c_D2` pixel centroids of filled masks `D1, D2` and `m_D = 0.5*(c_D1 + c_D2)`, report `arccos((v_1 . v_2)/(||v_1||_2 * ||v_2||_2)) * 180 / pi` in degrees for `v_1 = c_Op1 - m_D`, `v_2 = c_Op2 - m_D`.
6. `parasphenoid_alizarin_optical_density` (`float`, round `4` decimals, `0 < od <= 5`): Erode binary mask `P` by `2` iterations of a `3×3` `cv2.MORPH_ELLIPSE` kernel (`BORDER_CONSTANT=0`) to get `P_core`; with `I0_G` the median of 8-bit green channel `G in [0, 255]` over `y in [0, 59] U [960, 1019]`, report `log10(I0_G / mean(G[P_core]))`.

## 3. Cohort Summary, Schema & Binary Grading Criteria

From the rounded per-specimen values (ID lists duplicate-free, valid `"specimen_01"`..`"specimen_10"`, sorted lexicographically):
- `total_ossified_elements` (`int`, `0 <= total <= 250`): Sum of `ossified_element_count`.
- `unilateral_agenesis_specimen_ids`: IDs with `unilateral_agenesis_pair_count >= 1`.
- `broad_cephalic_span_specimen_ids`: IDs with `opercular_to_parasphenoid_span_ratio >= 1.178`.
- `hypermineralized_parasphenoid_specimen_ids`: IDs with `parasphenoid_alizarin_optical_density >= 0.283`.

### Binary Grading Criteria (`reward = 1` iff ALL hold, else `0`)
- All `10/10` specimens and all `4` `cohort_summary` fields must pass (`Decimal` inclusive `|pred - gt| <= tol`): exact `±0` on `ossified_element_count`, `unilateral_agenesis_pair_count`, `branchiostegal_ray_count`, `total_ossified_elements`, and exact equality on all 3 sorted ID lists; `±0.034` on `opercular_to_parasphenoid_span_ratio`; `±1.50` deg on `craniofacial_apex_angle_deg`; `±0.018` on `parasphenoid_alizarin_optical_density`.
- Strict UTF-8 JSON `<= 2 MiB`; numeric tokens `<= 64` chars (`|adjusted exponent| <= 200`); booleans, float-for-int, `NaN`, `Infinity`, duplicate/padded keys, UTF-16 surrogates, extra/missing keys, and out-of-domain values yield `reward = 0`.

```json
{
  "specimens": {
    "specimen_01": {
      "ossified_element_count": 0,
      "unilateral_agenesis_pair_count": 0,
      "branchiostegal_ray_count": 0,
      "opercular_to_parasphenoid_span_ratio": 1.0,
      "craniofacial_apex_angle_deg": 40.0,
      "parasphenoid_alizarin_optical_density": 0.25
    }
  },
  "cohort_summary": {
    "total_ossified_elements": 0,
    "unilateral_agenesis_specimen_ids": [],
    "broad_cephalic_span_specimen_ids": [],
    "hypermineralized_parasphenoid_specimen_ids": []
  }
}
```
