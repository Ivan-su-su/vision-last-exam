#!/usr/bin/env python3
"""Ablation & verifier-boundary suite for game-chess-oblique-chronology-001.

  1. Analytical + Monte-Carlo random-guess baseline (random order + random legal-format UCI) -> reward 0.
  2. Blind text-only baseline (filename order photo_01..photo_20, placeholder moves) -> reward 0.
  3. Naive classical-CV baseline: order photos by a greedy nearest-neighbour chain over global
     colour-histogram distance (no board rectification / piece recognition) -> reward 0.
  4. Near-miss discrete boundaries: exact GT -> 1; one swapped adjacent pair, one wrong move square,
     wrong first_mover, total_captures +/- 1 -> 0.
  5. Adversarial JSON -> exit 0, reward 0.
"""
from __future__ import annotations

import copy
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image

TASK = Path(__file__).resolve().parent.parent
GT = json.loads((TASK / "tests" / "gt.json").read_text(encoding="utf-8"))
PHOTOS = TASK / "environment" / "assets" / "photos"


def score(payload: bytes) -> str:
    td = Path(tempfile.mkdtemp(prefix="vle_chess_abl_"))
    try:
        (td / "a.json").write_bytes(payload)
        proc = subprocess.run(
            [sys.executable, str(TASK / "tests" / "evaluate.py"), "--gt", str(TASK / "tests" / "gt.json"),
             "--pred", str(td / "a.json"), "--reward", str(td / "r.txt"), "--report", str(td / "rep.json")],
            capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        return (td / "r.txt").read_text().strip()
    finally:
        shutil.rmtree(td, ignore_errors=True)


def answer(order, moves, first, caps) -> bytes:
    return json.dumps({"chronological_order": order, "moves_uci": moves, "first_mover": first, "total_captures": caps}).encode()


def main() -> int:
    names = [f"photo_{i:02d}.jpg" for i in range(1, 21)]
    exact = answer(GT["chronological_order"], GT["moves_uci"], GT["first_mover"], GT["total_captures"])
    assert score(exact) == "1"
    print("[0] Exact GT -> reward 1")

    p = 1.0 / (math.factorial(20) / 1)  # order alone
    print(f"[1] Analytical random-order pass probability <= 1/20! = {p:.3e} (moves add >= 1/(64*63)^19 more)")
    rng = random.Random(7)
    files = "abcdefgh"
    for _ in range(300):
        o = names[:]
        rng.shuffle(o)
        mv = [f"{rng.choice(files)}{rng.randint(1,8)}{rng.choice(files)}{rng.randint(1,8)}" for _ in range(19)]
        assert score(answer(o, mv, rng.choice(["white", "black"]), rng.randint(0, 19))) == "0"
    print("    Monte-Carlo random baseline: 0 / 300")

    assert score(answer(names, ["e2e4"] * 19, "white", 0)) == "0"
    print("[2] Blind text-only baseline (filename order, placeholder moves) -> reward 0")

    hists = {}
    for n in names:
        a = np.asarray(Image.open(PHOTOS / n).convert("RGB").resize((256, 256)), dtype=np.float64)
        h, _ = np.histogramdd(a.reshape(-1, 3), bins=(8, 8, 8), range=((0, 256),) * 3)
        hists[n] = h.ravel() / h.sum()
    dist = lambda x, y: float(np.abs(hists[x] - hists[y]).sum())
    best = None
    for start in names:
        chain, left = [start], set(names) - {start}
        while left:
            nxt = min(left, key=lambda z: dist(chain[-1], z))
            chain.append(nxt)
            left.remove(nxt)
        cost = sum(dist(a, b) for a, b in zip(chain, chain[1:]))
        if best is None or cost < best[0]:
            best = (cost, chain)
    hits = sum(a == b for a, b in zip(best[1], GT["chronological_order"]))
    assert score(answer(best[1], ["e2e4"] * 19, "white", 0)) == "0"
    print(f"[3] Naive colour-histogram nearest-neighbour chronology -> reward 0 (order position hits {hits}/20)")

    o = GT["chronological_order"][:]
    o[7], o[8] = o[8], o[7]
    assert score(answer(o, GT["moves_uci"], GT["first_mover"], GT["total_captures"])) == "0"
    m = GT["moves_uci"][:]
    m[10] = m[10][:2] + ("a" if m[10][2] != "a" else "b") + m[10][3:]
    assert score(answer(GT["chronological_order"], m, GT["first_mover"], GT["total_captures"])) == "0"
    other = "white" if GT["first_mover"] == "black" else "black"
    assert score(answer(GT["chronological_order"], GT["moves_uci"], other, GT["total_captures"])) == "0"
    for dlt in (-1, 1):
        assert score(answer(GT["chronological_order"], GT["moves_uci"], GT["first_mover"], GT["total_captures"] + dlt)) == "0"
    print("[4] Near-miss boundaries (adjacent swap, one wrong square, wrong first_mover, captures +/-1) -> reward 0")

    bad = [
        b"", b"[]", b'{"chronological_order": NaN}',
        exact.replace(b'"first_mover"', b'" first_mover "'),
        exact[:-1] + b', "first_mover": "white"}',
        exact.replace(str(GT["total_captures"]).encode() + b"}", b"true}"),
        exact.replace(b'"total_captures": ' + str(GT["total_captures"]).encode(), b'"total_captures": "' + str(GT["total_captures"]).encode() + b'"'),
        exact.replace(b'"total_captures": ' + str(GT["total_captures"]).encode(), b'"total_captures": ' + b"9" * 5000),
    ]
    for b in bad:
        assert score(b) == "0", b[:80]
    print("[5] Adversarial JSON inputs -> exit 0, reward 0")
    print("ALL ABLATION & BOUNDARY CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
