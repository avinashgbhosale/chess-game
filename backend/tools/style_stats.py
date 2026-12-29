"""Play one style against another over many games, in parallel, and report strength and style.

    python -m tools.style_stats --first aggressive --second balanced --level medium --games 200

Strength is the first style's score with a 95% interval and the matching Elo difference.
Style is measured from the games themselves, per side, over the middlegame positions:

- king attackers: own pieces (not pawns) attacking the enemy king or a square next to it
- pawn structure / king shield: the evaluation's own feature values for that side
- sacrifices per game: moves after which the side is at least a pawn poorer two plies
  later than it was before, without having been in check (so not simply forced)
- checks per game, game length, share of decisive games and of wins that end in mate

Games are played in pairs from the same random opening with colours swapped.
`--styles-json` adds or overrides entries of STYLES for the run, which is how candidate
weights are compared without editing the code.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from multiprocessing import Pool

import chess

from app.engine import LEVELS, choose_move
from app.evaluation import STYLES, _endgame, _side_features

_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
METRICS = ("king_attackers", "pawn_structure", "king_shield")


def material(board: chess.Board, color: chess.Color) -> int:
    """Material of `color` minus the opponent's, in pawns."""
    total = 0
    for piece_type, value in _VALUES.items():
        total += value * (chess.popcount(board.pieces_mask(piece_type, color))
                          - chess.popcount(board.pieces_mask(piece_type, not color)))
    return total


def king_attackers(board: chess.Board, color: chess.Color) -> int:
    """Pieces of `color`, pawns excluded, that attack the enemy king or a square next to it."""
    king = board.king(not color)
    if king is None:
        return 0
    zone = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    pieces = board.occupied_co[color] & ~board.pawns & ~board.kings
    return sum(1 for sq in chess.scan_forward(pieces) if board.attacks_mask(sq) & zone)


def play_game(white: str, black: str, level: str, seed: int, opening_seed: int, max_plies: int = 200) -> dict:
    """One game. Returns the result for White and the style statistics of both sides."""
    rng = random.Random(seed)
    board = chess.Board()
    opening = random.Random(opening_seed)
    for _ in range(4):
        board.push(opening.choice(list(board.legal_moves)))

    sides = {
        color: {"samples": 0, "sacrifices": 0, "checks": 0, **dict.fromkeys(METRICS, 0.0)}
        for color in (chess.WHITE, chess.BLACK)
    }
    # (mover, balance before the move, ply at which to look again)
    pending: list[tuple[chess.Color, int, int]] = []
    while board.outcome(claim_draw=True) is None and board.ply() < max_plies:
        mover = board.turn
        before = material(board, mover)
        was_in_check = board.is_check()
        board.push(choose_move(board, level, white if mover == chess.WHITE else black, rng))
        if board.is_check():
            sides[mover]["checks"] += 1
        if not was_in_check:
            pending.append((mover, before, board.ply() + 2))
        while pending and pending[0][2] <= board.ply():
            color, balance, _ = pending.pop(0)
            if material(board, color) <= balance - 1:
                sides[color]["sacrifices"] += 1
        if not _endgame(board):
            for color in (chess.WHITE, chess.BLACK):
                own = _side_features(board, color, False)
                stats = sides[color]
                stats["samples"] += 1
                stats["king_attackers"] += king_attackers(board, color)
                stats["pawn_structure"] += own["pawn_structure"]
                stats["king_shield"] += own["king_shield"]

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        result = 0.5
    else:
        result = 1.0 if outcome.winner == chess.WHITE else 0.0
    return {
        "result": result,
        "plies": board.ply(),
        "mate": bool(outcome and outcome.termination == chess.Termination.CHECKMATE),
        "white": sides[chess.WHITE],
        "black": sides[chess.BLACK],
    }


def _job(args: tuple) -> dict:
    index, first, second, level, seed = args
    first_is_white = index % 2 == 0
    white, black = (first, second) if first_is_white else (second, first)
    game = play_game(white, black, level, seed * 1_000_003 + index, seed * 1_000_003 + index // 2)
    return {
        "index": index,
        "score": game["result"] if first_is_white else 1.0 - game["result"],
        "plies": game["plies"],
        "mate": game["mate"],
        "first": game["white" if first_is_white else "black"],
        "second": game["black" if first_is_white else "white"],
    }


def summarise(games: list[dict]) -> dict:
    n = len(games)
    wins = sum(g["score"] == 1.0 for g in games)
    draws = sum(g["score"] == 0.5 for g in games)
    losses = n - wins - draws
    mean = (wins + 0.5 * draws) / n
    variance = (wins * (1 - mean) ** 2 + draws * (0.5 - mean) ** 2 + losses * mean ** 2) / n
    margin = 1.96 * math.sqrt(variance / n)

    def elo(p: float) -> float:
        p = min(max(p, 0.001), 0.999)
        return -400 * math.log10(1 / p - 1)

    def side(name: str) -> dict:
        samples = sum(g[name]["samples"] for g in games) or 1
        out = {metric: sum(g[name][metric] for g in games) / samples for metric in METRICS}
        out["sacrifices_per_game"] = sum(g[name]["sacrifices"] for g in games) / n
        out["checks_per_game"] = sum(g[name]["checks"] for g in games) / n
        return out

    first, second = side("first"), side("second")
    first["mate_share_of_wins"] = sum(g["mate"] and g["score"] == 1.0 for g in games) / max(wins, 1)
    second["mate_share_of_wins"] = sum(g["mate"] and g["score"] == 0.0 for g in games) / max(losses, 1)
    return {
        "games": n, "wins": wins, "draws": draws, "losses": losses,
        "score": mean, "score_low": mean - margin, "score_high": mean + margin,
        "elo": elo(mean), "elo_low": elo(mean - margin), "elo_high": elo(mean + margin),
        "plies": sum(g["plies"] for g in games) / n,
        "decisive": (wins + losses) / n,
        "first": first, "second": second,
    }


def run(first: str, second: str, level: str, games: int, seed: int = 0, workers: int = 4, verbose: bool = False) -> dict:
    jobs = [(index, first, second, level, seed) for index in range(games)]
    done = []
    with Pool(workers) as pool:
        for game in pool.imap_unordered(_job, jobs):
            done.append(game)
            if verbose:
                total = sum(g["score"] for g in done)
                print(f"game {len(done)}/{games}: {first} {game['score']} (running {total}/{len(done)})", flush=True)
    return summarise(done)


def report(first: str, second: str, level: str, s: dict) -> str:
    lines = [
        f"{first} vs {second} at {level}: {s['games']} games, +{s['wins']} ={s['draws']} -{s['losses']}",
        f"  score {100 * s['score']:.1f}% (95% {100 * s['score_low']:.1f}-{100 * s['score_high']:.1f}), "
        f"Elo {s['elo']:+.0f} ({s['elo_low']:+.0f} to {s['elo_high']:+.0f})",
        f"  average length {s['plies']:.0f} plies, decisive {100 * s['decisive']:.0f}%",
        f"  {'':22}{first:>12}{second:>12}",
    ]
    for key in (*METRICS, "sacrifices_per_game", "checks_per_game", "mate_share_of_wins"):
        lines.append(f"  {key:22}{s['first'][key]:12.2f}{s['second'][key]:12.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first", default="aggressive")
    parser.add_argument("--second", default="balanced")
    parser.add_argument("--level", default="medium", choices=list(LEVELS))
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--styles-json", help="file with extra or replacement STYLES entries")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    parser.add_argument("--verbose", action="store_true", help="print every game as it finishes")
    args = parser.parse_args()
    if args.styles_json:
        with open(args.styles_json) as handle:
            STYLES.update(json.load(handle))
    for name in (args.first, args.second):
        if name not in STYLES:
            parser.error(f"unknown style {name!r}")
    summary = run(args.first, args.second, args.level, args.games, args.seed, args.workers, args.verbose)
    print(json.dumps(summary, indent=2) if args.json else report(args.first, args.second, args.level, summary))
