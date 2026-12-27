"""Play engine configurations against each other and print the score.

    python -m tools.arena --white aggressive --black balanced --level medium --games 20
"""
from __future__ import annotations

import argparse
import random

import chess

from app.engine import LEVELS, choose_move
from app.evaluation import STYLES


def play_game(white: str, black: str, level: str, rng: random.Random, max_plies: int = 200) -> float:
    """Result for White: 1 win, 0.5 draw, 0 loss. Starts from a few random plies for variety."""
    board = chess.Board()
    for _ in range(4):
        board.push(rng.choice(list(board.legal_moves)))
    while board.outcome(claim_draw=True) is None and board.ply() < max_plies:
        style = white if board.turn == chess.WHITE else black
        board.push(choose_move(board, level, style, rng))
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == chess.WHITE else 0.0


def match(first: str, second: str, level: str, games: int, seed: int = 0) -> float:
    """Score of `first` out of `games`, alternating colours."""
    rng = random.Random(seed)
    score = 0.0
    for index in range(games):
        if index % 2 == 0:
            result = play_game(first, second, level, rng)
        else:
            result = 1.0 - play_game(second, first, level, rng)
        score += result
        print(f"game {index + 1}/{games}: {first} {result} (running {score}/{index + 1})", flush=True)
    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--white", default="aggressive", choices=list(STYLES), help="first style")
    parser.add_argument("--black", default="balanced", choices=list(STYLES), help="second style")
    parser.add_argument("--level", default="medium", choices=list(LEVELS))
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    total = match(args.white, args.black, args.level, args.games, args.seed)
    print(f"{args.white} scored {total}/{args.games} against {args.black} at {args.level}")
