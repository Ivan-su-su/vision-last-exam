You are given **14 anonymized brightfield Giemsa-banded human peripheral-blood lymphocyte metaphase micrographs** located at `/workspace/spreads/spread_01.png` through `/workspace/spreads/spread_14.png` (each standardized to `1280×1280` RGB PNG).

Perform clinical cytogenetic metaphase enumeration across all 14 spreads to count every condensed mitotic metaphase chromosome, assign each spread to its numerical ISCN ploidy class relative to the normal human diploid complement (`2n = 46`), and compute cohort-level cytogenetic summary statistics.

### Cytogenetic Counting & Exclusion Rules

1. **Frame containment**: Each image depicts one complete mitotic metaphase plate fully contained inside the `1280×1280` frame with at least `45 px` clearance from all four image borders (zero border-clipped chromosomes).
2. **Bi-chromatid single-chromosome rule**: Two sister chromatids joined at a primary constriction (centromere) — whether metacentric (`X`-shaped), submetacentric, or acrocentric (`V`/`U`-shaped) — constitute **1** chromosome. Alternating dark G-positive bands and pale G-negative interbands along a chromatid arm are intrachromosomal banding patterns, not separate chromosomes.
3. **Touching and crossing chromosomes**: When two or more condensed chromosomes touch end-to-end, lie in parallel contact, or cross over one another (`+`, `X`, or `T` overlaps), trace sister-chromatid continuity through the overlap and count each individual chromosome separately.
4. **Non-chromosome exclusions**: Exclude uncondensed **interphase or leukocyte nuclei** (solid round, ovoid, bilobed, or polymorphonuclear dark-purple cell bodies lacking discrete sister chromatids), amorphous burst-chromatin smudges without chromatid arms, and unstained bright-ring optical phase droplets.

### ISCN Numerical Ploidy Partition

Classify each spread's integer chromosome complement `N` into exactly one of the four mutually exclusive categories:

- `"hypodiploid"`: `N <= 45`
- `"euploid"`: `N == 46`
- `"hyperdiploid"`: `47 <= N <= 68`
- `"polyploid"`: `N >= 69`

### Output Specification

Write `/workspace/answer.json` matching the exact JSON schema below:

```json
{
  "spreads": {
    "spread_01": {
      "chromosome_count": 0,
      "ploidy_class": "<ploidy_class>"
    },
    "...": "...",
    "spread_14": {
      "chromosome_count": 0,
      "ploidy_class": "<ploidy_class>"
    }
  },
  "cohort_summary": {
    "total_chromosomes": 0,
    "mean_chromosomes_per_spread": 0.0,
    "class_counts": {
      "hypodiploid": 0,
      "euploid": 0,
      "hyperdiploid": 0,
      "polyploid": 0
    },
    "aneuploid_or_polyploid_spread_ids": ["<spread_id>"],
    "top_3_highest_count_spreads": ["<spread_id>", "<spread_id>", "<spread_id>"]
  }
}
```

### Field Definitions & Binary Grading Rules (`Reward ∈ {0, 1}`)

**Reward = 1** if and only if **all** of the following conditions hold (**0** otherwise):

- **`spreads`** (`spread_01` through `spread_14`, all 14 keys required, no extra keys):
  - `chromosome_count`: integer metaphase chromosome count satisfying inclusive tolerance `|chromosome_count - gt_count| <= 1`.
  - `ploidy_class`: string in `{"hypodiploid", "euploid", "hyperdiploid", "polyploid"}` that **both** exactly matches the ground-truth ISCN ploidy class of that spread **and** satisfies the ISCN partition interval above for your reported `chromosome_count`.
- **`cohort_summary`** (all 5 keys required, no extra keys):
  - `total_chromosomes`: integer sum of metaphase chromosomes across all 14 spreads, satisfying inclusive tolerance `|total_chromosomes - gt_total| <= 4`.
  - `mean_chromosomes_per_spread`: floating-point arithmetic mean `total_chromosomes / 14` across the 14 spreads (report to 4 decimal places), satisfying inclusive `Decimal` tolerance `|mean_chromosomes_per_spread - gt_mean| <= 0.30`.
  - `class_counts`: exact integer count of spreads belonging to each of `"hypodiploid"`, `"euploid"`, `"hyperdiploid"`, and `"polyploid"` across the 14 spreads.
  - `aneuploid_or_polyploid_spread_ids`: exact list of all spread IDs whose true chromosome count is `!= 46`, sorted in ascending lexicographic order (`"spread_01"` < `"spread_02"` < ... < `"spread_14"`).
  - `top_3_highest_count_spreads`: exact 3-element list of spread IDs ordered strictly from 1st-highest to 3rd-highest chromosome count (`[highest_id, second_highest_id, third_highest_id]`; break any equal-count ties by ascending lexicographic `spread_id`).
