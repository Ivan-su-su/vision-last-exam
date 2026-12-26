# Embossed Interpoint Braille Shadow-Relief Decoding

## Objective
You are given **6 unprinted, white-on-white embossed Braille paper plate photographs** (`plates/plate_01.png` through `plates/plate_06.png`) captured under oblique grazing illumination from the left. Each plate shows a single slightly skewed (`±1.5°` to `±3.5°`) horizontal line of embossed Grade-1 Braille cells (`12–15` non-blank cells per plate), with real double-sided **interpoint reverse-page concave dimples** interleaved on the paper substrate (especially prominent in `plate_01.png`).

See `/workspace/manifest.json` for plate filenames, lighting polarity specification, and the complete Grade-1 Braille 6-dot decoding table.

Your task is to:
1. Separate **convex front-side raised Braille dots** (bright crescent highlight on the **left**, dark shadow on the **right**) from flat paper and **concave reverse-page interpoint dimples** (reversed shading polarity: dark on the left, bright on the right);
2. Estimate and rectify each plate's fine page skew angle;
3. Recover the regular `2 × 3` Braille dot-cell lattice and decode every active cell's 6-dot pattern into its character string, total active non-blank cell count (`cell_count`), and total front-side raised dot count (`raised_dot_count`).

## Braille 6-Dot Encoding Reference
Each Braille cell is a `2 × 3` matrix of dot positions numbered:
```text
1  4
2  5
3  6
```
A cell's raised-dot pattern is the sorted concatenation of its raised dot numbers (e.g., `"125"` for dots 1, 2, and 5). Blank (all-unraised) cells between words emit a single ASCII space `" "` and do **not** increment `cell_count`.

Complete Grade-1 symbol mapping (identical to `symbol_table` in `/workspace/manifest.json`):
- **Letters `a–z`:**
  - `a`: `1`, `b`: `12`, `c`: `14`, `d`: `145`, `e`: `15`, `f`: `124`, `g`: `1245`, `h`: `125`, `i`: `24`, `j`: `245`
  - `k`: `13`, `l`: `123`, `m`: `134`, `n`: `1345`, `o`: `135`, `p`: `1234`, `q`: `12345`, `r`: `1235`, `s`: `234`, `t`: `2345`
  - `u`: `136`, `v`: `1236`, `w`: `2456`, `x`: `1346`, `y`: `13456`, `z`: `1356`
- **Prefix & Punctuation:**
  - `^` (capital indicator): `6`
  - `,`: `2`, `;`: `23`, `:`: `25`, `.`: `256`, `!`: `235`, `?`: `236`, `'`: `3`, `-`: `36`, `"` (closing quote): `356`

*(Keep capital indicator cells as the explicit character `"^"` followed by lowercase letters, e.g. `"^then baby rabbit"`.)*

## Output Format
Write your final predictions to `/workspace/answer.json`:

```json
{
  "plates": {
    "plate_01": {
      "decoded_text": "example text.",
      "cell_count": 12,
      "raised_dot_count": 35
    },
    "plate_02": { ... },
    "plate_03": { ... },
    "plate_04": { ... },
    "plate_05": { ... },
    "plate_06": { ... }
  }
}
```

## Evaluation Criteria
- `cell_count`: exact integer match on **6 / 6** plates (counting active non-space Braille cells only).
- `raised_dot_count`: within **`±2` dots** on all 6 plates.
- `decoded_text`: normalized lowercase Grade-1 string with per-plate Levenshtein edit distance **`<= 1`** AND overall Character Error Rate **`CER <= 0.03`** across all 6 plates.
- Duplicate JSON keys, booleans masquerading as integers, missing/extra keys, or negative counts fail verification (`reward = 0`).
