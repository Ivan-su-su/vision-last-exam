# Cross-Viewpoint Humanoid Robot Jigsaw Manipulation Synchronization

## Objective

In `/workspace`, you are given silent multi-view manipulation recordings (`640x480`, `15 fps`) of a Unitree G1 humanoid robot assembling a wooden tabletop jigsaw puzzle across **6 distinct manipulation episodes**:
- **6 overhead head-camera clips** (`episodes/head_01.mp4` through `episodes/head_06.mp4`, each exactly `150` frames = `10.00 s`), showing the full tabletop puzzle board and robot arms from above.
- **6 non-trivially shuffled, temporally offset left-wrist camera clips** (`wrist/wrist_A.mp4` through `wrist/wrist_F.mp4`, each exactly `60` frames = `4.00 s`), recorded simultaneously from the camera mounted directly on the robot's left gripper during a hidden contiguous 60-frame sub-window `[start_frame, start_frame + 59]` of one unique parent head clip.

Because every episode occurs at the exact same robot workstation with the same wooden puzzle board and identical robotic gripper, single-frame visual appearance alone cannot reliably match or temporally align the clips. You must cross-correlate the fine-grained **ego-exo dexterous motion kinematics** (arm/gripper acceleration bursts, micro-pauses during grasping, and translation trajectories seen exocentrically by the head camera vs. egocentrically by the wrist camera) to recover:
1. The exact **1-to-1 bijection** (`6! = 720`) matching each `wrist_A` .. `wrist_F` to its unique parent episode `head_01` .. `head_06`;
2. The exact integer **`start_frame`** (`0 .. 90`, 0-indexed frame inside the 150-frame parent head clip where frame `0` of the 60-frame wrist clip begins) for all 6 pairs.

## Workspace Layout

- `/workspace/sync_manifest.json` — Lists `fps` (`15`), `resolution` (`[640, 480]`), `head_frame_count` (`150`), `wrist_frame_count` (`60`), `head_clips` (`head_01` .. `head_06`), and `wrist_clips` (`wrist_A` .. `wrist_F`).
- `/workspace/episodes/head_01.mp4` .. `head_06.mp4` — 6 silent `10.00 s` (`150`-frame) overhead head-camera H.264 clips.
- `/workspace/wrist/wrist_A.mp4` .. `wrist_F.mp4` — 6 silent `4.00 s` (`60`-frame) shuffled left-wrist camera H.264 clips.

## Output Format

Write your final result to `/workspace/answer.json` with the exact schema:

```json
{
  "matches": {
    "wrist_A": {
      "matched_head_id": "head_05",
      "start_frame": 58
    },
    "wrist_B": { "...": "..." },
    "wrist_C": { "...": "..." },
    "wrist_D": { "...": "..." },
    "wrist_E": { "...": "..." },
    "wrist_F": { "...": "..." }
  }
}
```

Where `start_frame` is an integer in `[0, 90]`.

## Evaluation

Binary pass/fail (`1` or `0`): you pass (`reward = 1`) if and only if `/workspace/answer.json` is valid JSON with no duplicate keys and:
- All **6/6** `wrist_A` .. `wrist_F` bijectively match their exact parent `head_01` .. `head_06` (strict 1-to-1 permutation);
- Every pair's predicted integer `start_frame` satisfies `|pred_start_frame - gt_start_frame| <= 4` frames (`<= 0.267 s` at `15 fps`).
