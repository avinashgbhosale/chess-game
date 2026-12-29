"""Play one style against another and compare strength and playing style.

Every random opening is played twice with colours swapped, on several processes.

    python -m tools.defensive_report --style defensive --level medium --games 200
"""
from __future__ import annotations

import argparse
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor

import chess

from app.engine import LEVELS, choose_move
from app.evaluation import STYLES, _endgame

OPENING_PLIES = 4
METRICS = {
    "king_attackers": "Enemy pieces attacking own king zone",
    "king_shield": "Pawns in front of own king (0-3)",
    "weak_pawns": "Isolated + doubled + backward pawns",
}


def king_attackers(board: chess.Board, color: chess.Color) -> int:
    """How many enemy pieces (not pawns or the king) hit the squares around the king of `color`."""
    king = board.king(color)
    zone = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    pieces = board.occupied_co[not color] & ~board.pawns & ~board.kings
    return sum(1 for sq in chess.scan_forward(pieces) if board.attacks_mask(sq) & zone)


def king_shield(board: chess.Board, color: chess.Color) -> int:
    """Own pawns one or two ranks in front of the king, on its file and the two next to it."""
    king = board.king(color)
    file, rank = chess.square_file(king), chess.square_rank(king)
    forward = 1 if color == chess.WHITE else -1
    pawns = board.pieces(chess.PAWN, color)
    return sum(
        any(0 <= rank + step * forward <= 7 and chess.square(f, rank + step * forward) in pawns for step in (1, 2))
        for f in range(max(0, file - 1), min(7, file + 1) + 1)
    )


def weak_pawns(board: chess.Board, color: chess.Color) -> int:
    """Pawns that are isolated, doubled, or stuck behind their neighbours on a square an enemy pawn covers."""
    pawns = list(board.pieces(chess.PAWN, color))
    files = [chess.square_file(sq) for sq in pawns]
    weak = sum(files.count(f) - 1 for f in set(files))
    forward = 1 if color == chess.WHITE else -1
    for sq in pawns:
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        beside = [chess.square_rank(p) for p in pawns if abs(chess.square_file(p) - file) == 1]
        if not beside:
            weak += 1
        elif all((r - rank) * forward > 0 for r in beside):
            stop = sq + 8 * forward
            if board.attackers_mask(not color, stop) & board.pawns:
                weak += 1
    return weak


def play_game(white: str, black: str, level: str, seed: int, max_plies: int = 200) -> dict:
    """Play one game; per-side metrics are averages over the positions of the game."""
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(OPENING_PLIES):
        board.push(rng.choice(list(board.legal_moves)))
    totals = {color: dict.fromkeys(METRICS, 0) for color in chess.COLORS}
    counted = 0
    queens_off = None
    while board.outcome(claim_draw=True) is None and board.ply() < max_plies:
        style = white if board.turn == chess.WHITE else black
        board.push(choose_move(board, level, style, rng))
        if queens_off is None and not board.queens:
            queens_off = board.ply()
        # King safety only means something while there are pieces left to attack with.
        if not _endgame(board):
            counted += 1
            for color in chess.COLORS:
                totals[color]["king_attackers"] += king_attackers(board, color)
                totals[color]["king_shield"] += king_shield(board, color)
                totals[color]["weak_pawns"] += weak_pawns(board, color)
    outcome = board.outcome(claim_draw=True)
    winner = outcome.winner if outcome else None
    return {
        "score": 0.5 if winner is None else float(winner == chess.WHITE),
        "plies": board.ply(),
        "queens_off": queens_off is not None and queens_off <= 60,
        "sides": {c: {k: v / max(counted, 1) for k, v in totals[c].items()} for c in chess.COLORS},
    }


def _job(args: tuple[str, str, str, int, bool]) -> dict:
    style, opponent, level, seed, plays_white = args
    white, black = (style, opponent) if plays_white else (opponent, style)
    game = play_game(white, black, level, seed)
    color = chess.WHITE if plays_white else chess.BLACK
    return {
        "score": game["score"] if plays_white else 1 - game["score"],
        "plies": game["plies"],
        "queens_off": game["queens_off"],
        "own": game["sides"][color],
        "theirs": game["sides"][not color],
    }


def mean(values: list[float]) -> tuple[float, float]:
    """Average and its standard error."""
    average = sum(values) / len(values)
    if len(values) < 2:
        return average, 0.0
    variance = sum((v - average) ** 2 for v in values) / (len(values) - 1)
    return average, math.sqrt(variance / len(values))


def report(style: str, opponent: str, level: str, games: int, seed: int = 0, jobs: int | None = None) -> str:
    pairs = max(1, games // 2)
    tasks = [(style, opponent, level, seed + i, white) for i in range(pairs) for white in (True, False)]
    with ProcessPoolExecutor(jobs or os.cpu_count()) as pool:
        results = list(pool.map(_job, tasks))
    scores = [r["score"] for r in results]
    # The two games of a pair share an opening, so the pair is the independent sample.
    share, error = mean([(scores[i] + scores[i + 1]) / 2 for i in range(0, len(scores), 2)])
    lines = [
        f"{style} vs {opponent}, {level}, {len(results)} games",
        f"score {sum(scores)}/{len(scores)} = {share:.1%} +/- {1.96 * error:.1%} (95%)"
        f"  +{scores.count(1.0)} ={scores.count(0.5)} -{scores.count(0.0)}",
        f"average length {mean([r['plies'] for r in results])[0]:.0f} plies,"
        f" queens off by ply 60 in {mean([float(r['queens_off']) for r in results])[0]:.0%}",
        f"{'':40}{style:>12}{opponent:>12}  difference (95%)",
    ]
    for key, label in METRICS.items():
        own, theirs = [r["own"][key] for r in results], [r["theirs"][key] for r in results]
        gap, gap_error = mean([a - b for a, b in zip(own, theirs)])
        lines.append(f"{label:40}{mean(own)[0]:12.2f}{mean(theirs)[0]:12.2f}  {gap:+.2f} +/- {1.96 * gap_error:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--style", default="defensive", choices=list(STYLES))
    parser.add_argument("--opponent", default="balanced", choices=list(STYLES))
    parser.add_argument("--level", default="medium", choices=list(LEVELS))
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--jobs", type=int, default=None, help="parallel games (default: all cores)")
    args = parser.parse_args()
    print(report(args.style, args.opponent, args.level, args.games, args.seed, args.jobs))
