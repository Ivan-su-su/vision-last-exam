# Uniform-Appearance Multi-Athlete Formation Identity Tracking (MOT)

## Objective

In `/workspace`, you are given **4 silent `20 fps` (`960x540`) dance-formation video clips** (`clips/formation_01.mp4` through `clips/formation_04.mp4`, each `3.80–5.05 s`) featuring groups of **4 to 7 uniformly or similarly dressed performers** executing rapid horizontal lane crossovers and partial occlusions, together with endpoint bounding boxes in `/workspace/formations.json`.

For each clip `formation_01` .. `formation_04`:
- `start_athletes` gives the bounding boxes `[x, y, w, h]` (in `960x540` pixel coordinates) of the `k` athletes `"A1"` .. `"Ak"` on **frame `0`**, ordered left-to-right.
- `end_boxes` gives the **unlabeled, non-trivially shuffled** bounding boxes `[x, y, w, h]` of the exact same `k` athletes `"B1"` .. `"Bk"` on the **final frame** (`frame_count - 1`).

Because the performers wear matching/similar uniforms and execute multiple horizontal crossovers during each clip, neither static start-vs-end appearance comparison nor nearest-neighbor endpoint box matching can recover the true identities. You must continuously track every athlete across the full video to recover the exact 1-to-1 bijection from `A1..Ak` to `B1..Bk` and the final left-to-right horizontal ordering of `A1..Ak`.

## Workspace Layout

- `/workspace/formations.json` — Manifest listing the 4 clips (`formation_01` .. `formation_04`), each with `clip_path`, `fps` (`20`), `frame_count`, `resolution` (`[960, 540]`), `start_athletes` (`A1..Ak` -> `[x, y, w, h]`), and `end_boxes` (`B1..Bk` -> `[x, y, w, h]`).
- `/workspace/clips/formation_01.mp4` .. `/workspace/clips/formation_04.mp4` — Silent H.264 `20 fps` videos (`960x540`).

## Output Format

Write your result to `/workspace/answer.json` with the exact schema:

```json
{
  "clips": {
    "formation_01": {
      "identity_mapping": {
        "A1": "B4",
        "A2": "B2",
        "A3": "B1",
        "A4": "B5",
        "A5": "B3",
        "A6": "B6"
      },
      "end_left_to_right_order": ["A3", "A2", "A5", "A1", "A4", "A6"]
    },
    "formation_02": { "...": "..." },
    "formation_03": { "...": "..." },
    "formation_04": { "...": "..." }
  }
}
```

Where:
- `identity_mapping`: a strict 1-to-1 bijection mapping every start athlete ID `"A1"` .. `"Ak"` to its exact final-frame box ID `"B1"` .. `"Bk"`.
- `end_left_to_right_order`: the exact permutation of `["A1", ..., "Ak"]` sorted in ascending order of their matched final-frame bounding-box horizontal center `x + 0.5 * w`.

## Evaluation

Binary pass/fail (`1` or `0`): you pass (`reward = 1`) if and only if `/workspace/answer.json` is valid JSON with no duplicate keys and **all 4/4 clips** match **every single athlete** (`23/23` exact `identity_mapping` entries and `4/4` exact `end_left_to_right_order` permutations).
