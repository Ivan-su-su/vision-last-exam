# Provenance, Solvability & Verification Notes (`game-chess-oblique-chronology-001`)

## 1. Positioning & Novelty

- **Domain / Capability / Modality:** `D08 Games & Magic` × `II. Hyper-Capacity` × `multi_image` (`20` photos, `12.05 MiB`). The frozen `v0.1` set has no `D08` multi-image task and no chess task.
- **Closest `v0.1` tasks:** `game-card-shuffle-001`, `game-mahjong-shuffle-001`, and `game-rubik-blind-001` track object state through video. This task instead asks for **multi-photo chronology of a full chess board under free 3D camera motion**. Each photo shows 24–30 small 3D pieces on a planar 8×8 grid, viewed from a new oblique angle with perspective foreshortening and piece-on-piece occlusion. Ordering the photos and naming every half-move requires square-level recognition of all pieces in all 20 photos.

## 2. Solvability Reason

1. **Information source:** All 20 `1600x1600` photographs show the full mat, including the printed border coordinates (`a`–`h`, `1`–`8`). The light/cream and black Staunton sets are visible, with 24–30 pieces on the board in each photo.
2. **Extraction & derivation:** For each photo, rectify the planar 8×8 grid (four mat corners give a homography, oriented by the printed coordinates). Assign each piece's footprint to a square and classify piece type and colour to get one 64-square position per photo. Exactly one ordering of the 20 positions links every consecutive pair by a single legal FIDE half-move with alternating movers. Reading the vacated and occupied squares of each link gives its UCI move, its mover colour, and whether it captures.
3. **Uniqueness & tolerance:** `authoring/verify_chronology_uniqueness.py` enumerates every ordered pair of the 20 positions under both sides to move, with permissive castling rights and every en-passant square. Across all `20!` orderings it finds **exactly one** colour-alternating Hamiltonian chain, and it finds **zero** chains under the 180-degree `a1<->h8` coordinate rotation. The printed coordinates and pawn direction therefore fix orientation. All graded fields are discrete and scored by exact match, so no continuous tolerance is involved.
4. **Independent ground truth:** Positions come from the upstream ChessReD annotations. ChessReD was built by replaying an already-played game's PGN on a physical board and photographing after every move. Two independent derivations (legal-move replay from the standard start position, and a pure square set-difference rule) both reproduce all 19 UCI moves, `first_mover`, and `total_captures` exactly.

## 3. Ground Truth Provenance & Byte-Exact SHA-256 Table

- **Dataset:** Chess Recognition Dataset (ChessReD) v2, A. Masouris & J. van Gemert (TU Delft), 4TU.ResearchData, DOI `10.4121/99b5c721-280b-450b-b058-b2900b69a90f`, license `CC-BY-NC-SA-4.0` (the `v0.1` task `geo-multicam-layout-001` uses the same license).
- **Upstream archive:** `chessred.zip` (24,573,697,524 bytes, 4TU computed MD5 `32e23ed535239dc517a6499762d9847e`), with entries read by byte-range extraction. `annotations.json` (4TU computed MD5 `d34bca5ad46ec7a8df96a1d3c36784f3`, SHA-256 `16e99d7e8535c0fc56507caa2aa5f7594d7ca076ebab3f5a432cfd4aa10668cc`).
- **Game / window:** game `31` (Apple iPhone 12), plies `21`–`40`. The first position's placement is `r1b1k2r/ppqn1pb1/2pp1np1/7p/2PNP3/2N1BP2/PP1Q2PP/3RKB1R`, with Black to move. The window contains `6` captures and both sides' short castling.

| Asset | Chronological index (ply) | Upstream entry | Upstream SHA-256 | Asset SHA-256 | Pieces on board |
| :--- | :---: | :--- | :--- | :--- | :---: |
| `photos/photo_06.jpg` | 0 (21) | `chessred.zip:images/31/G031_IMG021.jpg` | `780d5bf056e173cb94abcc7d18e50f099584e29f22b19767c3469ca64bf6f975` | `be56f326085c378395fcfbf71136c5ba890006acb43cfc527ad91cf907e2e951` | 30 |
| `photos/photo_14.jpg` | 1 (22) | `chessred.zip:images/31/G031_IMG022.jpg` | `1710b293edbc730d70f947194d77ff82b99f97c0deed1c877d85ce7b45cf75cd` | `89a8bde212b640ecc515dba038161382553465eb424429e4937fc3f86bc57a3a` | 30 |
| `photos/photo_19.jpg` | 2 (23) | `chessred.zip:images/31/G031_IMG023.jpg` | `3938e79ea3fea4b6b09a951c9fda526d9483ce53f9c9ab95f32d8227e1d23300` | `6227267a8a2a536a979035ddcd887ee613a26b46d5a43b9e39c8cca8b3d108bf` | 30 |
| `photos/photo_10.jpg` | 3 (24) | `chessred.zip:images/31/G031_IMG024.jpg` | `6b9e9783bb300affacbec89fce7cd697cb9d60d4dcd95aab649bbfda1395cd8f` | `eeb8d51b0a8252225eb6c74906f1627b74305dca92f948d57e653ec6cd06f170` | 30 |
| `photos/photo_13.jpg` | 4 (25) | `chessred.zip:images/31/G031_IMG025.jpg` | `a684c41fdde2f4c45f192d29197ae59d8125997ed561b77e97315dd101e1bff5` | `f8df96efea41147734e34607535b650dcf6fd47849ffb143cb15e850a3c7f265` | 30 |
| `photos/photo_17.jpg` | 5 (26) | `chessred.zip:images/31/G031_IMG026.jpg` | `9124b76473f0c049daa0bff9063547638d3f58fd746f24f7fd17b63dc0f7d7b3` | `3638f62487fa007a27918f771fac2699c5577ee63ff682889ff9689f65c75819` | 30 |
| `photos/photo_11.jpg` | 6 (27) | `chessred.zip:images/31/G031_IMG027.jpg` | `9ce25eb7253a18ef9f9c3b5477d52a57492e8ec16c5d3f1ef02c257e43122f39` | `f5efb934cced8e22713df9ba0d03abc4a79ade61f1b92c73e185b0ce219c79f2` | 30 |
| `photos/photo_09.jpg` | 7 (28) | `chessred.zip:images/31/G031_IMG028.jpg` | `2dce79695e924a5dd23ce5dd6766372042e4ca22a8a79b1967cd06ee87df9353` | `f430e70744f03f52e713dc9fb0a02036fd8bd664c4b67b6f9562d3f252036857` | 30 |
| `photos/photo_07.jpg` | 8 (29) | `chessred.zip:images/31/G031_IMG029.jpg` | `53e449a1574058e36f152bb2dc595fc5a81bf102b7134a647a2c5ea7b615374c` | `68eaf9ba6974ba5e268d3b868ec3a1ec67cd7f64f54a61ba593e4f12f560a34c` | 29 |
| `photos/photo_02.jpg` | 9 (30) | `chessred.zip:images/31/G031_IMG030.jpg` | `976bd28eda4df54621443e8527da1eea93ae6aae0e096fd521a07e144e561c29` | `25475b81182be6481bc4152192e3a94925fb6433dcb0a6f0126c8eb25a5a5198` | 28 |
| `photos/photo_18.jpg` | 10 (31) | `chessred.zip:images/31/G031_IMG031.jpg` | `3e2a854b816f3e3dd9a7aef22edef968783fe50c54f00fac93798cf90eb42fba` | `9648b99eadb3d52ae0914305655ca4498c4f5bb6a9c1005fd9001d78509c546b` | 28 |
| `photos/photo_08.jpg` | 11 (32) | `chessred.zip:images/31/G031_IMG032.jpg` | `fdff6c3ca2498a9c4b31dc8201862bc6cb5d9675ad6115e8951e3d96cc93cca0` | `c1fa8ce7c09a3cf4869776004e310815d97c0f3f3a73fdd7807fae2a8313500c` | 28 |
| `photos/photo_15.jpg` | 12 (33) | `chessred.zip:images/31/G031_IMG033.jpg` | `903f89e95771f1462cb18fdf98c70da3c9f1c06b1c9a1cdec679199e925165bf` | `a236489b3d5f5bf8ac8a211ad26901efdca29acc301519c8d3fc4552d6b68b73` | 28 |
| `photos/photo_05.jpg` | 13 (34) | `chessred.zip:images/31/G031_IMG034.jpg` | `041e1be51f39f70fb898e9c3c38c89793cc644fb31d7fa7841ec2b1e3ff7f2f4` | `0c9feb882992d9465176cb6eda8b3797029e5e69fdd2325cbb7ebfaec2762e60` | 28 |
| `photos/photo_03.jpg` | 14 (35) | `chessred.zip:images/31/G031_IMG035.jpg` | `8034a28d1558be5e583828740ae5bfb5b3f6e90487313f574dc6df97bc956bad` | `5b5f6cf4040816a3fdb7cd2d938338c1e422dffb8f0b1e66db0b518634dcde39` | 27 |
| `photos/photo_04.jpg` | 15 (36) | `chessred.zip:images/31/G031_IMG036.jpg` | `80c5fc38724894536434d66aae7921c76008f5843d5e826bf7489925821d30b6` | `abd80272a15df52f10106e466032af33fc4aeee46aec27b81bdea559c3dcad45` | 26 |
| `photos/photo_12.jpg` | 16 (37) | `chessred.zip:images/31/G031_IMG037.jpg` | `c469e3e20cb5757d781d2c0ddf3f544be24b955e460b585df482cd69109f77a2` | `2d70be9de27e4989c2f3b38f22c2bc4ccbaea6f2c9b9598eab8555382c3f6fce` | 26 |
| `photos/photo_16.jpg` | 17 (38) | `chessred.zip:images/31/G031_IMG038.jpg` | `410045eb204fdbb2ea80253523946dda036ccf302be33f6d67b4c0be231c1487` | `a59b0d60f8047f4216527a349bd249f5a1d6462d890352381790679d8a4baa09` | 26 |
| `photos/photo_01.jpg` | 18 (39) | `chessred.zip:images/31/G031_IMG039.jpg` | `3fbb5a8f56db7ad64b3d401c7b844d843d970416adac5c17ee5b7fd33a6a2b8d` | `96ff06b0bc96405b0bd69ef96047d6ed57652d4d3debb0bcb3023a2d5faf8841` | 25 |
| `photos/photo_20.jpg` | 19 (40) | `chessred.zip:images/31/G031_IMG040.jpg` | `f027070da01e953f272fe0261bc3de6ede6e6052b65922fcb2c11496a26e3755` | `07433699c61b25a34e53900d7a76caeffa2620b6cad11f6b3dfb63c91cb9c56e` | 24 |

## 4. Verification Summary

- `authoring/verify_chronology_uniqueness.py <annotations.json> tests/gt.json`: estimator 1 (legal replay) and estimator 2 (set-difference) both match `19/19`; there is exactly `1` alternating Hamiltonian chronology and `0` under the 180-degree rotation.
- `authoring/ablation_baselines.py`: random guessing scores `<= 1/20! = 4.1e-19` (`0/300` Monte-Carlo trials). The blind text-only baseline scores `0`, and so does the colour-histogram nearest-neighbour chronology (`2/20` order positions correct). Near misses all score `0`: one adjacent swap, one wrong square, the wrong `first_mover`, and `total_captures` off by ±1. Adversarial JSON inputs score `0`.
- `vle_redteam_torture_test.py`: 0 defects. `scripts/validate_tasks.py`: 0 errors, 0 warnings. `scripts/prescreen_media.py`: Prompt Audit OK. Harbor `0.31.0`: oracle `1.0`, nop `0.0`.
## 5. Frontier Model Self-Evaluation (`authoring/frontier_self_eval.json`, `authoring/frontier_self_eval_trace.json`)

### Observed Run Behavior

- **Model / setting:** `Gemini Carbon (High)` ran as an Antigravity worker. Every command went through `docker exec` into a `--network=none` container that held only `/workspace/assets/photos/` and `instruction.md`, with zero host mounts. The scrubbed trace shows `web_search = 0` and `read_board = 0`.
- **Effort:** 25 minutes (`20:17`–`20:42` UTC) and 41 tool calls (`21` `run_command`, `15` `read_file` on self-rendered diagnostics, `4` `swarm_wait`, `1` `post_message`).
- **Pipeline (as reported by the model):** RANSAC fit of the mat edges, per-photo homographies, top-down rectified 8×8 grids, per-square occupancy differencing with zoomed crops, and a hand-written FIDE legality engine to simulate the 19 half-moves.
- **Outcome:** schema-valid answer, **`reward = 0`**. Chronological order: `16/20` positions correct, with two adjacent pairs swapped (`photo_09`/`photo_11` at chronological positions 6–7, and `photo_12`/`photo_04` at positions 15–16). Moves: `18/19` UCI moves correct; move 2 was predicted as `c1d1` against the true `f1e2` (`Be2`). `first_mover` and `total_captures` were correct. That makes **3 independent discrete errors**, and any single one fails the exact grading.

### Hypothesized Visual / 3D-Occlusion Bottleneck (not measured)

Every error is a one-square or one-piece confusion inside a crowded cluster seen at an oblique angle: `Rf8-e8` beside the castled king, `Nd4-b3` / `Bc8-e6` in the centre, and the white back rank `d1/e1/f1` seen nearly edge-on. Rectifying the mat plane does not move tall 3D pieces back onto their base squares; each piece leans differently in each new viewpoint. Piece silhouettes (bishop, rook, king) also foreshorten. As a result, base-to-square assignment and piece-type labels remain ambiguous. Note that the predicted `c1d1` leaves a piece on `f1`, which would make the later `e1g1` castling illegal. This suggests the model's legality check was not applied consistently to its own board reading.
