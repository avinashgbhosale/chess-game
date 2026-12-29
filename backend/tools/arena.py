"""Play engine configurations against each other and print the score.

    python -m tools.arena --white aggressive --black balanced --level medium --games 20
    python -m tools.arena --white learned --black balanced --level hard --games 200 --workers 6

A player is a style name or the path of a learned-evaluation weights file. Games come in
pairs that share an opening with the colours swapped.
"""
from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Union

import chess

from app.engine import LEVELS, choose_move
from app.evaluation import STYLES

# A style name, or any evaluator accepted by choose_move.
Player = Union[str, Callable[[chess.Board], int]]


def player(spec: str) -> Player:
    """Turn a command-line value into a player."""
    if spec in STYLES:
        return spec
    from app.ml import load_evaluator

    return load_evaluator(spec)


def _move(board: chess.Board, who: Player, level: str, rng: random.Random) -> chess.Move:
    if isinstance(who, str):
        return choose_move(board, level, who, rng)
    return choose_move(board, level, rng=rng, evaluator=who)


def play_game(
    white: Player,
    black: Player,
    level: str,
    rng: random.Random,
    max_plies: int = 200,
    opening_rng: random.Random | None = None,
) -> float:
    """Result for White: 1 win, 0.5 draw, 0 loss. Starts from a few random plies for variety."""
    board = chess.Board()
    opening_rng = opening_rng or rng
    for _ in range(4):
        board.push(opening_rng.choice(list(board.legal_moves)))
    while board.outcome(claim_draw=True) is None and board.ply() < max_plies:
        board.push(_move(board, white if board.turn == chess.WHITE else black, level, rng))
    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.5
    return 1.0 if outcome.winner == chess.WHITE else 0.0


def _game(job) -> float:
    """Result for `first` in game `index` of a match."""
    first, second, level, seed, index = job
    rng = random.Random(f"{seed}/{index}")
    opening_rng = random.Random(f"{seed}/opening/{index // 2}")
    if index % 2 == 0:
        return play_game(first, second, level, rng, opening_rng=opening_rng)
    return 1.0 - play_game(second, first, level, rng, opening_rng=opening_rng)


def results(first: Player, second: Player, level: str, games: int, seed: int = 0, workers: int = 1) -> list[float]:
    """Result of every game for `first`, who is White in the even-numbered games."""
    jobs = [(first, second, level, seed, index) for index in range(games)]
    done: list[float] = []
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            outcomes = pool.map(_game, jobs)
            for result in outcomes:
                done.append(result)
                print(f"game {len(done)}/{games}: {result} (running {sum(done)}/{len(done)})", flush=True)
    else:
        for job in jobs:
            done.append(_game(job))
            print(f"game {len(done)}/{games}: {done[-1]} (running {sum(done)}/{len(done)})", flush=True)
    return done


def match(first: Player, second: Player, level: str, games: int, seed: int = 0, workers: int = 1) -> float:
    """Score of `first` out of `games`, alternating colours."""
    return sum(results(first, second, level, games, seed, workers))


def summary(outcomes: list[float]) -> str:
    """Wins, draws and losses overall and by colour."""
    def tally(part: list[float]) -> str:
        return f"+{part.count(1.0)} ={part.count(0.5)} -{part.count(0.0)}"

    return f"{tally(outcomes)} (as White {tally(outcomes[0::2])}, as Black {tally(outcomes[1::2])})"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--white", default="aggressive", help="first player: a style or a weights file")
    parser.add_argument("--black", default="balanced", help="second player: a style or a weights file")
    parser.add_argument("--level", default="medium", choices=list(LEVELS))
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1, help="games played at the same time")
    args = parser.parse_args()
    outcomes = results(player(args.white), player(args.black), args.level, args.games, args.seed, args.workers)
    print(f"{args.white} scored {sum(outcomes)}/{args.games} against {args.black} at {args.level}: {summary(outcomes)}")
