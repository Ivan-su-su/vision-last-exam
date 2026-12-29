# Handwritten Polyphonic Music Manuscript Tied Pitch-Duration Chain, Accidental Carry-Over & Chord Verticality Audit

## Problem Overview

The directory `/workspace/` contains **10 high-resolution grayscale scans of handwritten polyphonic and multi-staff musical manuscripts** copied by 10 distinct human writers across diverse ensemble layouts (solo multi-voice, piano grand-staff, 3-staff trio, 4-staff chamber/quartet, 7-staff chamber, and 8-staff orchestral systems):

- `/workspace/score_01.png` through `/workspace/score_10.png` (8-bit grayscale lossless PNGs).

Your task is to read the notated music across every staff of all 10 manuscripts and write `/workspace/answer.json` containing, for each manuscript (`"score_01"` through `"score_10"`):
1. **`"tied_note_chains"`**: Every maximal chain of consecutively **tied** non-grace noteheads, reporting its written `"midi_pitch"`, `"note_count"`, `"barlines_crossed"`, and total sustained `"duration_ticks"` (at **`24` integer ticks per quarter-note beat**).
2. **`"accidental_carryover_pitches"`**: The sorted multiset of written `"midi_pitch"` values of all **in-measure accidental carry-over noteheads** (un-tied, un-annotated non-grace noteheads whose pitch is altered away from the active key signature by an earlier inline accidental on the exact same staff line or space within the same measure before the next barline).
3. **`"shared_stem_chord_count"`**: The total number of vertical chord stems on the manuscript page that connect **`>= 2` simultaneous non-grace noteheads**.

---

## Exact Music-Notation & Measurement Definitions

Apply standard Western staff notation strictly as written on each manuscript page:

### 1. Notehead Scope (Non-Grace Noteheads Only)
- Include all standard full, half (hollow stemmed), and whole (hollow unstemmed) noteheads.
- **Exclude small grace notes** (`acciaccatura` / `appoggiatura` miniature noteheads) from all three outputs (`"tied_note_chains"`, `"accidental_carryover_pitches"`, and `"shared_stem_chord_count"`).

### 2. Written MIDI Pitch (`C4 = 60`, `A4 = 69`, Zero Instrument Transposition)
Compute **written** MIDI pitch directly from each staff's active printed clef, active printed key signature, and active inline accidentals (do **not** apply orchestral transposing-instrument shifts such as Bb clarinet or F horn, and ignore any `8` octave-transposition numeral drawn above or below a clef):
- **Clefs** (including mid-staff clef changes, which take effect for all subsequent notes on that staff until changed again; ignore cautionary clef symbols placed after the final note at the extreme right end of a staff):
  - **G-clef (Treble)**: `G4` (`MIDI 67`) sits on the 2nd line from the bottom (middle 3rd line = `B4 = 71`).
  - **F-clef (Bass)**: `F3` (`MIDI 53`) sits on the 4th line from the bottom between the two clef dots (middle 3rd line = `D3 = 50`).
  - **C-clef (Movable Soprano / Alto / Tenor, etc.)**: Middle C (`C4`, `MIDI 60`) sits on the exact staff line enclosed by the C-clef's central inward notch/indent (for example, middle 3rd line = Alto clef where middle line is `C4 = 60`; 4th line from the bottom / 2nd line from the top = Tenor clef where 2nd line from the top is `C4 = 60`).
- **Key Signatures** (including mid-staff key signature changes, which replace the prior key signature from that horizontal position onward on that staff):
  - A key signature of $k$ sharps (`F#, C#, G#, D#, A#, E#, B#`) raises those $k$ diatonic pitch classes by `+1` semitone across **all octaves** on that staff.
  - A key signature of $k$ flats (`Bb, Eb, Ab, Db, Gb, Cb, Fb`) lowers those $k$ diatonic pitch classes by `-1` semitone across **all octaves** on that staff.
- **Inline Accidentals & Barline Scope**:
  - An inline accidental directly attached to a notehead (`sharp` = `+1`, `flat` = `-1`, `natural` = `0`, `double-sharp` = `+2`, `double-flat` = `-2` relative to the unaltered natural diatonic step `C, D, E, F, G, A, B`) overrides the key signature at **that exact staff line or space (octave-specific)** from that point rightward on the same staff **up to the next barline** (measure separator) on that staff.
  - Every barline (single, double, or repeat measure separator crossing that staff) **resets all inline accidentals** on that staff back to the active key signature.
  - **Cross-barline ties**: If a note is connected across a barline by a musical **tie** (and the rightward tied notehead carries no new explicit accidental), the rightward tied notehead sustains the **exact MIDI pitch** of its leftward tied predecessor, without keeping any prior inline accidental active for later untied notes in the new measure.

### 3. Tied Note Chains (`"tied_note_chains"`) vs. Legato Slurs
- A **tie** is a curved arc joining **two consecutive non-grace noteheads at the exact same staff line or space on the same staff**, merging them into a single sustained sound.
- Do **not** include **slurs** (curved phrasing/articulation arcs connecting noteheads of different pitches, or spanning `>= 3` noteheads under a single arc).
- Group consecutively tied noteheads into **maximal chains** $n_1 \to n_2 \to \dots \to n_m$ ($m \ge 2$). For example, if $n_1$ is tied to $n_2$ and $n_2$ is tied to $n_3$, report **one** chain with `"note_count": 3` (never split into sub-pairs). In polyphonic passages or tied chords, each independent tied pitch line forms its own chain.
- For each maximal tied chain, report:
  - `"midi_pitch"` *(integer `0..127`)*: Written MIDI pitch of the sustained tied chain.
  - `"note_count"` *(integer `>= 2`)*: Number of noteheads in the maximal chain ($m$).
  - `"barlines_crossed"` *(integer `>= 0`)*: Number of consecutive pairs $(n_j, n_{j+1})$ in the chain separated horizontally by a barline on that staff.
  - `"duration_ticks"` *(positive integer)*: Sum of the rhythmic durations of all $m$ noteheads in the chain, measured in exact integer ticks where **`1` quarter-note beat = `24` ticks**:
    - Unmodified base values: whole note = `96`, half note = `48`, quarter note = `24`, eighth (`1` flag/beam) = `12`, sixteenth (`2` flags/beams) = `6`, 32nd (`3` flags/beams) = `3`. (If a single unison notehead carries two opposing stems for two voices, use its upper stem's beam/flag count.)
    - Augmentation dots: $d$ dots multiply the notehead's base duration by $2 - 2^{-d}$ (`1` dot $\times \frac{3}{2}$, `2` dots $\times \frac{7}{4}$).
    - Tuplets: standard tuplet numeral markings scale duration by their exact rational ratio (`3`-tuplet / triplet $\times \frac{2}{3}$, so a triplet quarter = `16` ticks and a triplet eighth = `8` ticks; `5`-tuplet $\times \frac{4}{5}$; `6`-tuplet $\times \frac{2}{3}$; `7`-tuplet of 32nds $\times \frac{8}{7}$; `10`-tuplet $\times \frac{4}{5}$).
- Sort `"tied_note_chains"` in ascending lexicographical order of `(midi_pitch, duration_ticks, note_count, barlines_crossed)`.

### 4. In-Measure Accidental Carry-Over Pitches (`"accidental_carryover_pitches"`)
- Collect every non-grace notehead on the manuscript page that satisfies **all three** criteria:
  1. **No explicit accidental** (`sharp`, `flat`, `natural`, `double-sharp`, `double-flat`) is directly attached to this notehead;
  2. It is **not** the rightward continuation notehead of a tie ($n_2, \dots, n_m$ of any tied chain); **and**
  3. An earlier notehead in the **same measure** (after the most recent barline on the same staff) at the **exact same staff line or space** carried an inline accidental whose active modification alters this notehead's written MIDI pitch **away from the active key-signature pitch** (`midi_pitch != key_signature_pitch`, including an earlier `natural` that cancelled a key-signature sharp or flat and remains cancelled at this notehead).
- Output their written `"midi_pitch"` integers (with full multiplicity if multiple noteheads qualify) sorted in **ascending numerical order** (use `[]` if none occur on that page).

### 5. Simultaneous Shared-Stem Chord Verticalities (`"shared_stem_chord_count"`)
- Count the total number of single vertical stems on the manuscript page to which **`>= 2` simultaneous non-grace noteheads** are attached as a vertical chord (notehead centers horizontally aligned within a single vertical stem cluster, `max_x - min_x <= 45 px`; sequential horizontally separated notes joined only by a beam do **not** share a vertical stem).

---

## Output Format & Strict Pass Criteria

Write a single UTF-8 JSON file to `/workspace/answer.json` with exact top-level key `"scores"` mapping `"score_01"` through `"score_10"` to objects with exact keys `"tied_note_chains"`, `"accidental_carryover_pitches"`, and `"shared_stem_chord_count"`:

### Synthetic Schema Illustration (1-Score Toy Structure — Placeholder Values Only; Actual Output Must Include All `"score_01"`..`"score_10"`)

```json
{
  "scores": {
    "score_01": {
      "tied_note_chains": [
        {
          "midi_pitch": 61,
          "note_count": 2,
          "barlines_crossed": 0,
          "duration_ticks": 36
        },
        {
          "midi_pitch": 68,
          "note_count": 3,
          "barlines_crossed": 2,
          "duration_ticks": 120
        }
      ],
      "accidental_carryover_pitches": [59, 64, 64],
      "shared_stem_chord_count": 11
    }
  }
}
```

### Verification & Binary Grading Rule (`reward` $\in \{0, 1\}$)
The grader awards `reward = 1` if and only if **all 10 manuscripts (`"score_01"` through `"score_10"`) simultaneously satisfy**:
1. `"tied_note_chains"` matches ground truth **exactly** (exact chain count, exact integer `midi_pitch`, `note_count`, `barlines_crossed`, `duration_ticks`, and required ascending sort order `(midi_pitch, duration_ticks, note_count, barlines_crossed)`).
2. `"accidental_carryover_pitches"` matches ground truth **exactly** (exact integer multiset sorted in ascending order).
3. `"shared_stem_chord_count"` is an exact JSON integer within **`±1` inclusive** of ground truth (`|pred - gt| <= 1`).
4. Strict JSON compliance: standard UTF-8 JSON only (no `NaN`/`Infinity`, no duplicate or whitespace-padded keys, no extra or missing keys, and exact integer tokens rather than floats, strings, or booleans).
