You are given **18 double-sided hand-struck ancient Roman Republican silver coins** (`coin_01` through `coin_18`), presented as **36 high-resolution studio photographs** (`640x640` RGB PNGs) under `/workspace/coins/`:

- **Obverse (anvil-die) faces**: `/workspace/coins/coin_01_obv.png` through `/workspace/coins/coin_18_obv.png`
- **Reverse (punch-die) faces**: `/workspace/coins/coin_01_rev.png` through `/workspace/coins/coin_18_rev.png`

Each face image has been independently rotated in-plane by an unknown angle in $[0^\circ, 360^\circ)$ on a neutral studio background. Across specimens, physical flan diameter, off-center striking translation, peripheral flan-edge clipping, circulation wear, directional metallic specular highlights, and camera magnification (`px/mm`) vary naturally. Consequently, two coin faces struck from the **exact same physical die** have engraved interior relief geometry related by an orientation-preserving 2D similarity transform
$$x' = s\,R(\theta)\,x + t \qquad (s > 0,\;\theta \in [0, 2\pi),\;t \in \mathbb{R}^2,\;\det R(\theta) = +1),$$
never a mirror reflection, whereas coins belonging to the **same iconographic issue/series** but struck from **different hand-engraved dies** share the same motif and legend text while exhibiting subtle rigid geometric discrepancies in relative landmark positions, relief proportions, curl/lock geometry, and letter placement.

---

### Task & Mathematical Definitions

Let the ordered set of coin identifiers be
$$V = \{\texttt{"coin\_01"}, \texttt{"coin\_02"}, \dots, \texttt{"coin\_18"}\}$$
under standard lexicographic order ($\texttt{"coin\_01"} < \texttt{"coin\_02"} < \dots < \texttt{"coin\_18"}$).

1. **Obverse Physical Die Equivalence ($u \sim_{\mathrm{obv}} v$)**:
   Two coins $u, v \in V$ satisfy $u \sim_{\mathrm{obv}} v$ if and only if their obverse faces (`<id>_obv.png`) were struck from the **exact same physical obverse die** (reflexive, symmetric, transitive). Define the canonical obverse die representative of $u$ as the lexicographically smallest coin ID in its obverse equivalence class:
   $$\texttt{obverse\_rep}(u) = \min_{\mathrm{lex}}\,\{v \in V : u \sim_{\mathrm{obv}} v\}.$$

2. **Reverse Physical Die Equivalence ($u \sim_{\mathrm{rev}} v$)**:
   Two coins $u, v \in V$ satisfy $u \sim_{\mathrm{rev}} v$ if and only if their reverse faces (`<id>_rev.png`) were struck from the **exact same physical reverse die**. Define the canonical reverse die representative of $u$ as the lexicographically smallest coin ID in its reverse equivalence class:
   $$\texttt{reverse\_rep}(u) = \min_{\mathrm{lex}}\,\{v \in V : u \sim_{\mathrm{rev}} v\}.$$

3. **Bipartite Die-Link Graph & Connected Components ($u \sim_{\mathrm{comp}} v$)**:
   Because anvil and punch dies wear and fracture at different rates during minting, a single obverse die can be paired sequentially with multiple reverse dies, and a single reverse die can be paired with multiple obverse dies. Define the undirected die-link graph $G = (V, E)$ with edge set
   $$E = \bigl\{\{u, v\} \subseteq V : u \neq v \text{ and } \bigl(u \sim_{\mathrm{obv}} v \text{ or } u \sim_{\mathrm{rev}} v\bigr)\bigr\}.$$
   Let $C(u) \subseteq V$ denote the connected component containing $u$ in $G$ (a coin sharing neither its obverse die nor its reverse die with any other coin in $V$ forms a singleton component $C(u) = \{u\}$). Define the canonical connected-component representative of $u$ as:
   $$\texttt{component\_rep}(u) = \min_{\mathrm{lex}}\,C(u).$$

4. **Global Die-Graph Summary Counts**:
   - `distinct_obverse_dies`: exact integer count $|\{\texttt{obverse\_rep}(u) : u \in V\}|$.
   - `distinct_reverse_dies`: exact integer count $|\{\texttt{reverse\_rep}(u) : u \in V\}|$.
   - `connected_components`: exact integer count $|\{\texttt{component\_rep}(u) : u \in V\}|$.
   - `max_component_size`: exact integer maximum component cardinality $\max_{u \in V} |C(u)|$.

---

### Output Specification

Write your final result to `/workspace/answer.json` as strict UTF-8 JSON matching this exact schema (placeholder tokens shown below):

```json
{
  "coins": {
    "coin_01": {
      "obverse_rep": "<coin_id>",
      "reverse_rep": "<coin_id>",
      "component_rep": "<coin_id>"
    },
    "coin_02": {
      "obverse_rep": "<coin_id>",
      "reverse_rep": "<coin_id>",
      "component_rep": "<coin_id>"
    }
  },
  "summary": {
    "distinct_obverse_dies": 0,
    "distinct_reverse_dies": 0,
    "connected_components": 0,
    "max_component_size": 0
  }
}
```

### Strict Requirements & Grading

- Top-level keys must be `"coins"` and `"summary"` only (no extra, missing, duplicate, or whitespace-padded keys).
- `"coins"` must contain all 18 keys `"coin_01"` through `"coin_18"`. Each coin object must contain exact string keys `"obverse_rep"`, `"reverse_rep"`, and `"component_rep"`, each taking a valid coin ID string in `["coin_01", ..., "coin_18"]` satisfying canonical min-ID partition rules (`rep(u) <= u` and `rep(rep(u)) == rep(u)`).
- `"summary"` must contain exact JSON integer values (not strings, floats, or booleans) for `"distinct_obverse_dies"`, `"distinct_reverse_dies"`, `"connected_components"`, and `"max_component_size"`.
- **Reward is strict binary `{0, 1}`**: `1` if and only if all 18 obverse representatives, all 18 reverse representatives, all 18 connected-component representatives, and all 4 summary counts (`58/58` subchecks) exactly match physical die ground truth; `0` otherwise.
