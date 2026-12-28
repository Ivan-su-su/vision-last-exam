#!/usr/bin/env python3
"""Ablation, baseline, and strict verifier boundary suite for vle/forensics-coin-dielink-001."""

from __future__ import annotations

from decimal import Decimal
import json
import random
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

TASK_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = TASK_DIR / "tests"
ASSETS_DIR = TASK_DIR / "environment" / "assets" / "coins"
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import evaluate as ev  # noqa: E402


def bell_number(n: int) -> int:
    bell = [[0] * (n + 1) for _ in range(n + 1)]
    bell[0][0] = 1
    for i in range(1, n + 1):
        bell[i][0] = bell[i - 1][i - 1]
        for j in range(1, i + 1):
            bell[i][j] = bell[i - 1][j - 1] + bell[i][j - 1]
    return bell[n][0]


def build_answer_from_partitions(
    obv_classes: dict[str, str], rev_classes: dict[str, str]
) -> dict:
    coin_ids = list(ev.COIN_IDS)
    parent = {c: c for c in coin_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(len(coin_ids)):
        u = coin_ids[i]
        for j in range(i + 1, len(coin_ids)):
            v = coin_ids[j]
            if obv_classes[u] == obv_classes[v] or rev_classes[u] == rev_classes[v]:
                union(u, v)

    comp_rep = {c: find(c) for c in coin_ids}
    comp_sizes: dict[str, int] = {}
    for c in coin_ids:
        r = comp_rep[c]
        comp_sizes[r] = comp_sizes.get(r, 0) + 1

    return {
        "coins": {
            c: {
                "obverse_rep": obv_classes[c],
                "reverse_rep": rev_classes[c],
                "component_rep": comp_rep[c],
            }
            for c in coin_ids
        },
        "summary": {
            "distinct_obverse_dies": len(set(obv_classes.values())),
            "distinct_reverse_dies": len(set(rev_classes.values())),
            "connected_components": len(set(comp_rep.values())),
            "max_component_size": max(comp_sizes.values()),
        },
    }


def score_dict(payload: dict, gt_path: Path) -> dict:
    with tempfile.TemporaryDirectory() as td:
        ans = Path(td) / "answer.json"
        ans.write_text(json.dumps(payload), encoding="utf-8")
        return ev.evaluate(ans, gt_path)


def score_raw_bytes(raw: bytes, gt_path: Path) -> dict:
    with tempfile.TemporaryDirectory() as td:
        ans = Path(td) / "answer.json"
        ans.write_bytes(raw)
        return ev.evaluate(ans, gt_path)


def verify_gt_axioms(gt_path: Path) -> None:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    obv = {c: gt["coins"][c]["obverse_rep"] for c in ev.COIN_IDS}
    rev = {c: gt["coins"][c]["reverse_rep"] for c in ev.COIN_IDS}
    reconstructed = build_answer_from_partitions(obv, rev)
    assert reconstructed == gt, "Independent bipartite closure disagrees with tests/gt.json"
    rep_oracle = score_dict(gt, gt_path)
    assert rep_oracle["valid_format"] is True and rep_oracle["reward"] == 1
    assert rep_oracle["passed_subchecks"] == 58 and rep_oracle["failed_subchecks"] == 0
    print("[PASS] Independent bipartite closure & oracle GT consistency: 58/58 subchecks (0 discrepancy)")


def test_random_and_text_priors(gt_path: Path) -> None:
    b18 = bell_number(18)
    exact_prob = Decimal(1) / (Decimal(b18) * Decimal(b18))
    print(f"[INFO] Analytical uniform random partition pass probability: 1 / ({b18}^2) = {exact_prob:.3e} (<< 1e-4)")
    assert exact_prob < Decimal("0.0001")

    rng = random.Random(42)
    wins = 0
    trials = 2000
    coin_ids = list(ev.COIN_IDS)
    for _ in range(trials):
        k_o = rng.randint(1, 18)
        k_r = rng.randint(1, 18)
        raw_o = [rng.randrange(k_o) for _ in coin_ids]
        raw_r = [rng.randrange(k_r) for _ in coin_ids]
        obv = {
            coin_ids[i]: min(coin_ids[j] for j in range(18) if raw_o[j] == raw_o[i])
            for i in range(18)
        }
        rev = {
            coin_ids[i]: min(coin_ids[j] for j in range(18) if raw_r[j] == raw_r[i])
            for i in range(18)
        }
        ans = build_answer_from_partitions(obv, rev)
        if score_dict(ans, gt_path)["reward"] == 1:
            wins += 1
    assert wins == 0, f"Monte Carlo random partitions unexpectedly passed {wins} times"
    print(f"[PASS] Monte Carlo random partition baseline: {wins}/{trials} (0.0000% < 0.01%)")

    # Text-only Baseline 1: All singletons
    singletons = build_answer_from_partitions(
        {c: c for c in coin_ids}, {c: c for c in coin_ids}
    )
    rep_sing = score_dict(singletons, gt_path)
    assert rep_sing["valid_format"] is True and rep_sing["reward"] == 0
    print(
        f"[PASS] Text-only all-singleton baseline: reward={rep_sing['reward']} "
        f"({rep_sing['passed_subchecks']}/58 subchecks)"
    )

    # Text-only Baseline 2: All merged into coin_01
    merged = build_answer_from_partitions(
        {c: "coin_01" for c in coin_ids}, {c: "coin_01" for c in coin_ids}
    )
    rep_merg = score_dict(merged, gt_path)
    assert rep_merg["valid_format"] is True and rep_merg["reward"] == 0
    print(
        f"[PASS] Text-only all-merged baseline: reward={rep_merg['reward']} "
        f"({rep_merg['passed_subchecks']}/58 subchecks)"
    )


def run_orb_ransac_baseline(gt_path: Path) -> None:
    """Naive classical-CV baseline 1: ORB keypoints + Lowe ratio + SimilarityRANSAC."""
    coin_ids = list(ev.COIN_IDS)
    orb = cv2.ORB_create(nfeatures=1200)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def cluster_side(suffix: str, min_inliers: int = 18) -> dict[str, str]:
        feats = []
        for cid in coin_ids:
            img = cv2.imread(str(ASSETS_DIR / f"{cid}_{suffix}.png"), cv2.IMREAD_GRAYSCALE)
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(img)
            kp, des = orb.detectAndCompute(clahe, None)
            feats.append((kp, des))

        parent = {c: c for c in coin_ids}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(18):
            kp1, des1 = feats[i]
            if des1 is None or len(kp1) < 10:
                continue
            for j in range(i + 1, 18):
                kp2, des2 = feats[j]
                if des2 is None or len(kp2) < 10:
                    continue
                matches = bf.knnMatch(des1, des2, k=2)
                good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.78 * n.distance]
                if len(good) < min_inliers:
                    continue
                p1 = np.float32([kp1[m.queryIdx].pt for m in good])
                p2 = np.float32([kp2[m.trainIdx].pt for m in good])
                M, inliers = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=4.5)
                n_in = int(inliers.sum()) if (M is not None and inliers is not None) else 0
                if n_in >= min_inliers:
                    ra, rb = find(coin_ids[i]), find(coin_ids[j])
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb
        return {c: find(c) for c in coin_ids}

    obv = cluster_side("obv")
    rev = cluster_side("rev")
    ans = build_answer_from_partitions(obv, rev)
    rep = score_dict(ans, gt_path)
    assert rep["valid_format"] is True and rep["reward"] == 0
    print(
        f"[PASS] Naive 2D ORB+SimilarityRANSAC baseline: reward={rep['reward']} "
        f"({rep['passed_subchecks']}/58 subchecks, obv_F1={rep['pairwise_obverse']['f1']}, rev_F1={rep['pairwise_reverse']['f1']})"
    )


def run_radial_ring_baseline(gt_path: Path) -> None:
    """Naive classical-CV baseline 2: Rotation-invariant concentric gradient-ring descriptor clustering."""
    coin_ids = list(ev.COIN_IDS)

    def ring_desc(img_gray: np.ndarray) -> np.ndarray:
        bg = float(np.median(img_gray[:6, :]))
        fg = (np.abs(img_gray.astype(np.float32) - bg) > 18.0).astype(np.uint8)
        ys, xs = np.nonzero(fg)
        cx, cy = float(np.mean(xs)), float(np.mean(ys))
        rad = float(np.percentile(np.hypot(xs - cx, ys - cy), 95))
        gx = cv2.Sobel(img_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img_gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        yy, xx = np.mgrid[0 : img_gray.shape[0], 0 : img_gray.shape[1]]
        rr = np.hypot(xx - cx, yy - cy) / max(rad, 1.0)
        bins = np.linspace(0.05, 0.90, 25)
        vec = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            mask = (rr >= b0) & (rr < b1)
            vec.append(float(np.mean(mag[mask])) if np.any(mask) else 0.0)
            vec.append(float(np.std(img_gray[mask])) if np.any(mask) else 0.0)
        arr = np.asarray(vec, dtype=np.float64)
        return arr / (np.linalg.norm(arr) + 1e-12)

    def cluster_side(suffix: str, cos_thresh: float = 0.996) -> dict[str, str]:
        vecs = [
            ring_desc(cv2.imread(str(ASSETS_DIR / f"{cid}_{suffix}.png"), cv2.IMREAD_GRAYSCALE))
            for cid in coin_ids
        ]
        parent = {c: c for c in coin_ids}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(18):
            for j in range(i + 1, 18):
                if float(np.dot(vecs[i], vecs[j])) >= cos_thresh:
                    ra, rb = find(coin_ids[i]), find(coin_ids[j])
                    if ra != rb:
                        if ra < rb:
                            parent[rb] = ra
                        else:
                            parent[ra] = rb
        return {c: find(c) for c in coin_ids}

    ans = build_answer_from_partitions(cluster_side("obv"), cluster_side("rev"))
    rep = score_dict(ans, gt_path)
    assert rep["valid_format"] is True and rep["reward"] == 0
    print(
        f"[PASS] Naive rotation-invariant radial-ring baseline: reward={rep['reward']} "
        f"({rep['passed_subchecks']}/58 subchecks, obv_F1={rep['pairwise_obverse']['f1']}, rev_F1={rep['pairwise_reverse']['f1']})"
    )


def test_strict_boundaries_and_malformed_json(gt_path: Path) -> None:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))

    # Exact integer boundary check: gt (reward=1) vs gt +/- 1 on every summary field (reward=0)
    for field in ev.SUMMARY_FIELDS:
        for delta in (-1, 1):
            mut = json.loads(json.dumps(gt))
            mut["summary"][field] = int(Decimal(gt["summary"][field]) + Decimal(delta))
            rep = score_dict(mut, gt_path)
            assert rep["reward"] == 0, f"Expected reward=0 for summary.{field} delta={delta}"

    # Single discrete representative perturbation -> reward=0
    mut_coin = json.loads(json.dumps(gt))
    target_cid = next(c for c in ev.COIN_IDS if gt["coins"][c]["obverse_rep"] != c)
    mut_coin["coins"][target_cid]["obverse_rep"] = target_cid
    rep_coin = score_dict(mut_coin, gt_path)
    assert rep_coin["valid_format"] is True and rep_coin["reward"] == 0 and rep_coin["passed_subchecks"] == 57

    # Malformed & adversarial JSON payloads -> valid_format=False, reward=0
    gt_str = json.dumps(gt)
    dup_raw = ('{"summary": ' + json.dumps(gt["summary"]) + ", " + gt_str[1:]).encode("utf-8")
    pad_raw = gt_str.replace('"coins"', '"coins "').encode("utf-8")
    bool_mut = json.loads(gt_str)
    bool_mut["summary"]["distinct_obverse_dies"] = True
    str_mut = json.loads(gt_str)
    str_mut["summary"]["distinct_obverse_dies"] = str(gt["summary"]["distinct_obverse_dies"])
    flt_mut = json.loads(gt_str)
    flt_mut["summary"]["distinct_obverse_dies"] = float(gt["summary"]["distinct_obverse_dies"])
    extra_mut = json.loads(gt_str)
    extra_mut["extra_key"] = 1
    nan_raw = gt_str.replace(
        f'"max_component_size": {gt["summary"]["max_component_size"]}',
        '"max_component_size": NaN',
    ).encode("utf-8")
    huge_raw = gt_str.replace(
        f'"max_component_size": {gt["summary"]["max_component_size"]}',
        '"max_component_size": ' + ("9" * 5000),
    ).encode("utf-8")
    surrogate_raw = gt_str.replace('"coin_01"', '"\\ud800"').encode("utf-8")
    bad_utf8 = b"\xff\xfe\x00\x00invalid"

    for name, rep in [
        ("duplicate_key", score_raw_bytes(dup_raw, gt_path)),
        ("whitespace_padded_key", score_raw_bytes(pad_raw, gt_path)),
        ("bool_for_int", score_dict(bool_mut, gt_path)),
        ("str_for_int", score_dict(str_mut, gt_path)),
        ("float_for_int", score_dict(flt_mut, gt_path)),
        ("extra_key", score_dict(extra_mut, gt_path)),
        ("nan_constant", score_raw_bytes(nan_raw, gt_path)),
        ("huge_5000_digit_int", score_raw_bytes(huge_raw, gt_path)),
        ("unpaired_surrogate", score_raw_bytes(surrogate_raw, gt_path)),
        ("invalid_utf8", score_raw_bytes(bad_utf8, gt_path)),
    ]:
        assert rep["reward"] == 0 and rep["valid_format"] is False, f"Failed strict rejection on {name}: {rep}"
    print("[PASS] All Decimal/integer boundary perturbations and 10 adversarial JSON probes rejected cleanly (reward=0)")


def test_frontier_blind_eval_replay(gt_path: Path) -> None:
    fse_path = TASK_DIR / "authoring" / "frontier_self_eval.json"
    if not fse_path.is_file():
        print("[INFO] authoring/frontier_self_eval.json not yet present (pre-blind-eval pass)")
        return
    fse = json.loads(fse_path.read_text(encoding="utf-8"))
    sub = fse.get("submitted_answer")
    if isinstance(sub, dict):
        rep = score_dict(sub, gt_path)
        assert rep["valid_format"] is True and rep["reward"] == 0, f"Unexpected blind eval replay score: {rep}"
        print(
            f"[PASS] Frontier blind self-eval replay verified: valid_format=True, reward=0 "
            f"({rep['passed_subchecks']}/58 subchecks)"
        )


def main() -> int:
    gt_path = TESTS_DIR / "gt.json"
    verify_gt_axioms(gt_path)
    test_random_and_text_priors(gt_path)
    run_orb_ransac_baseline(gt_path)
    run_radial_ring_baseline(gt_path)
    test_strict_boundaries_and_malformed_json(gt_path)
    test_frontier_blind_eval_replay(gt_path)
    print("ALL ABLATION & VERIFIER BOUNDARY CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
