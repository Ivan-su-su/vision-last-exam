#!/usr/bin/env python3
"""Exhaustive Hamiltonian-chronology uniqueness proof + independent move re-derivation.

Inputs: the upstream ChessReD `annotations.json` (4TU.ResearchData DOI 10.4121/99b5c721-280b-450b-b058-b2900b69a90f)
and this task's `tests/gt.json`. Requires `python-chess` (pip install chess).

Checks:
  1. Estimator 1 (python-chess legal-move replay from the standard start position of game 31) reproduces
     tests/gt.json moves_uci / first_mover / total_captures exactly.
  2. Estimator 2 (independent placement set-difference rule, no move generator) re-derives every UCI move.
  3. Over the 20 window positions, enumerates every ordered pair (i, j) admitting ANY legal half-move under
     either side to move (permissive castling rights, every en-passant square), and counts all Hamiltonian
     paths with strictly alternating mover colour: must equal exactly 1 (the ground-truth chronology).
  4. Repeats (3) under a 180-degree board-coordinate rotation (a1<->h8): must admit 0 Hamiltonian paths.

Usage: python3 verify_chronology_uniqueness.py <annotations.json> <tests/gt.json>
"""
from __future__ import annotations

import json
import sys
import chess

GAME_ID, FIRST_PLY, N = 31, 21, 20
SYM = {
    "white-pawn": "P", "white-rook": "R", "white-knight": "N", "white-bishop": "B", "white-queen": "Q", "white-king": "K",
    "black-pawn": "p", "black-rook": "r", "black-knight": "n", "black-bishop": "b", "black-queen": "q", "black-king": "k",
}


def load_positions(ann_path: str) -> list[dict[int, str]]:
    d = json.load(open(ann_path))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    imgs = sorted([im for im in d["images"] if im["game_id"] == GAME_ID], key=lambda x: x["move_id"])
    pcs: dict[int, dict[int, str]] = {}
    for a in d["annotations"]["pieces"]:
        nm = cats[a["category_id"]]
        if nm != "empty":
            pcs.setdefault(a["image_id"], {})[chess.parse_square(a["chessboard_position"])] = SYM[nm]
    return [pcs[im["id"]] for im in imgs]


def bmap(b: chess.Board) -> dict[int, str]:
    return {sq: b.piece_at(sq).symbol() for sq in chess.SQUARES if b.piece_at(sq)}


def estimator_1(all_pos: list[dict[int, str]]):
    b = chess.Board()
    assert bmap(b) == all_pos[0]
    moves = []
    for k in range(1, len(all_pos)):
        hits = []
        for mv in b.legal_moves:
            b.push(mv)
            if bmap(b) == all_pos[k]:
                hits.append(mv)
            b.pop()
        assert len(hits) == 1
        moves.append((hits[0].uci(), b.is_capture(hits[0]), "white" if b.turn else "black"))
        b.push(hits[0])
    return moves


def estimator_2(p0: dict[int, str], p1: dict[int, str]) -> str:
    """Pure set-difference: vacated squares / newly occupied squares of the moving colour."""
    gone = {sq for sq in p0 if p1.get(sq) != p0[sq]}
    came = {sq for sq in p1 if p0.get(sq) != p1[sq]}
    mover_white = any(p0[sq].isupper() for sq in gone if p0[sq] in "KQRBNP" and sq not in p1)
    side = str.isupper if mover_white else str.islower
    src = [sq for sq in gone if side(p0[sq]) and sq not in p1 or (sq in gone and side(p0[sq]) and not side(p1.get(sq, "x")))]
    dst = [sq for sq in came if side(p1[sq])]
    if len(src) == 2 and len(dst) == 2:  # castling: report king move
        ks = [s for s in src if p0[s].upper() == "K"][0]
        kd = [s for s in dst if p1[s].upper() == "K"][0]
        return chess.square_name(ks) + chess.square_name(kd)
    assert len(src) == 1 and len(dst) == 1, (src, dst)
    s, t = src[0], dst[0]
    promo = p1[t].lower() if p0[s].upper() == "P" and p1[t].upper() != "P" else ""
    return chess.square_name(s) + chess.square_name(t) + promo


def permissive_board(pl: dict[int, str], turn: bool) -> chess.Board:
    b = chess.Board(None)
    for sq, p in pl.items():
        b.set_piece_at(sq, chess.Piece.from_symbol(p))
    b.turn = turn
    r = ""
    if pl.get(chess.E1) == "K":
        r += "K" if pl.get(chess.H1) == "R" else ""
        r += "Q" if pl.get(chess.A1) == "R" else ""
    if pl.get(chess.E8) == "k":
        r += "k" if pl.get(chess.H8) == "r" else ""
        r += "q" if pl.get(chess.A8) == "r" else ""
    b.set_castling_fen(r or "-")
    return b


def legal_transitions(pa: dict[int, str], pb: dict[int, str]) -> set[tuple[bool, str]]:
    out = set()
    for turn in (chess.WHITE, chess.BLACK):
        for ep in [None] + [sq for sq in chess.SQUARES if chess.square_rank(sq) in (2, 5)]:
            b = permissive_board(pa, turn)
            b.ep_square = ep
            for mv in b.pseudo_legal_moves:
                if b.is_legal(mv):
                    b.push(mv)
                    if bmap(b) == pb:
                        out.add((turn, mv.uci()))
                    b.pop()
    return out


def count_paths(states: list[dict[int, str]]):
    n = len(states)
    edges = {(i, j): legal_transitions(states[i], states[j]) for i in range(n) for j in range(n) if i != j}
    edges = {k: v for k, v in edges.items() if v}
    layer = {(1 << i, i, -1): 1 for i in range(n)}
    for _ in range(n - 1):
        nxt: dict[tuple[int, int, int], int] = {}
        for (mask, last, side), cnt in layer.items():
            for j in range(n):
                if mask >> j & 1:
                    continue
                for turn, _uci in edges.get((last, j), ()):
                    t = int(turn)
                    if side != -1 and t == side:
                        continue
                    key = (mask | 1 << j, j, t)
                    nxt[key] = nxt.get(key, 0) + cnt
        layer = nxt
    return sum(layer.values()), edges


def main() -> int:
    ann, gt_path = sys.argv[1], sys.argv[2]
    gt = json.load(open(gt_path))
    all_pos = load_positions(ann)
    e1 = estimator_1(all_pos)[FIRST_PLY : FIRST_PLY + N - 1]
    assert [m[0] for m in e1] == gt["moves_uci"], "Estimator 1 mismatch"
    assert e1[0][2] == gt["first_mover"]
    assert sum(m[1] for m in e1) == gt["total_captures"]
    print(f"[1] Estimator 1 (legal replay) == gt.json: 19/19 moves, first_mover={gt['first_mover']}, captures={gt['total_captures']}")

    win = all_pos[FIRST_PLY : FIRST_PLY + N]
    e2 = [estimator_2(win[i], win[i + 1]) for i in range(N - 1)]
    assert e2 == gt["moves_uci"], ("Estimator 2 mismatch", e2)
    print("[2] Estimator 2 (placement set-difference) == gt.json: 19/19 moves")

    total, edges = count_paths(win)
    extra = sorted(k for k in edges if k[1] != k[0] + 1)
    print(f"[3] Alternating-colour Hamiltonian paths over all 20! orderings: {total} (legal edges={len(edges)}, non-adjacent edges={extra})")
    assert total == 1

    rot = [{63 - sq: p for sq, p in s.items()} for s in win]
    rtotal, redges = count_paths(rot)
    print(f"[4] Under 180-degree coordinate rotation: Hamiltonian paths={rtotal} (legal edges={len(redges)})")
    assert rtotal == 0
    print("UNIQUENESS PROOF PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
