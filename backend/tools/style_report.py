"""Measure one playing style against another: strength and how differently it plays.

    python -m tools.style_report --style positional --against balanced --level hard --games 200

Games are played in pairs from the same random opening with colours swapped, on all CPU
cores. Besides the score it prints, for each side, the average over every position of the
game of a set of style metrics (pawn islands, outposts, mobility, king-zone attacks, ...),
so a style can be shown to play differently and not only to score differently.

`--variant NAME=JSON` registers a temporary style for an experiment: a copy of `--style`
with the given "weights" / "positional_weights" entries replaced, e.g.

    --variant nomob='{"positional_weights": {"mobility": 0}}' --style nomob
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from multiprocessing import Pool

import chess

from app.engine import LEVELS, choose_move
from app.evaluation import STYLES, _endgame, _side_features
from app.positional import POSITIONAL_FEATURES, _side, pawn_islands

# Per-side values sampled after every move. The first group is in the engine's own
# centipawn units, the rest are plain counts.
BASE_METRICS = ("pawn_structure", "king_shield", "king_attack", "bishop_pair", "center")
METRICS = BASE_METRICS + POSITIONAL_FEATURES + ("islands",)
OPENING_PLIES = 4


def add_variant(spec: str, base: str) -> str:
    name, _, overrides = spec.partition("=")
    style = copy.deepcopy(STYLES[base])
    for group, values in json.loads(overrides).items():
        style.setdefault(group, {}).update(values)
    STYLES[name] = style
    return name


def side_metrics(board: chess.Board, color: chess.Color) -> dict[str, float]:
    endgame = _endgame(board)
    base = _side_features(board, color, endgame)
    values = {name: base[name] for name in BASE_METRICS}
    values.update(zip(POSITIONAL_FEATURES, _side(board, color, not endgame)))
    values["islands"] = pawn_islands(board.pawns & board.occupied_co[color])
    return values


def play_game(white: str, black: str, level: str, opening: list[chess.Move], rng: random.Random, max_plies: int) -> dict:
    """One game. Returns White's result and the summed metrics of each colour."""
    board = chess.Board()
    for move in opening:
        board.push(move)
    totals = {chess.WHITE: dict.fromkeys(METRICS, 0.0), chess.BLACK: dict.fromkeys(METRICS, 0.0)}
    samples = captures = 0
    while board.outcome(claim_draw=True) is None and board.ply() < max_plies:
        move = choose_move(board, level, white if board.turn == chess.WHITE else black, rng)
        captures += board.is_capture(move)
        board.push(move)
        samples += 1
        for color in (chess.WHITE, chess.BLACK):
            for name, value in side_metrics(board, color).items():
                totals[color][name] += value
    outcome = board.outcome(claim_draw=True)
    result = 0.5 if outcome is None or outcome.winner is None else float(outcome.winner == chess.WHITE)
    return {
        "result": result, "plies": board.ply(), "samples": samples, "captures": captures,
        "unfinished": outcome is None, "white": totals[chess.WHITE], "black": totals[chess.BLACK],
    }


def play_pair(job: tuple) -> list[dict]:
    """Two games from one opening, `style` taking White first and then Black."""
    style, against, level, seed, max_plies, variants = job
    for spec, base in variants:
        add_variant(spec, base)
    rng = random.Random(seed)
    board = chess.Board()
    opening = []
    for _ in range(OPENING_PLIES):
        move = rng.choice(list(board.legal_moves))
        opening.append(move)
        board.push(move)
    games = []
    for style_is_white in (True, False):
        white, black = (style, against) if style_is_white else (against, style)
        game = play_game(white, black, level, opening, rng, max_plies)
        mine, theirs = ("white", "black") if style_is_white else ("black", "white")
        games.append({
            "score": game["result"] if style_is_white else 1.0 - game["result"],
            "plies": game["plies"], "samples": game["samples"], "captures": game["captures"],
            "unfinished": game["unfinished"], "style": game[mine], "against": game[theirs],
        })
    return games


def elo(score: float) -> float:
    score = min(max(score, 0.001), 0.999)
    return -400 * math.log10(1 / score - 1)


def summarize(pairs: list[list[dict]]) -> dict:
    games = [game for pair in pairs for game in pair]
    count = len(games)
    mean = sum(game["score"] for game in games) / count
    # The two games of a pair share an opening, so the error comes from pair averages.
    pair_scores = [sum(game["score"] for game in pair) / len(pair) for pair in pairs]
    spread = math.sqrt(sum((s - mean) ** 2 for s in pair_scores) / max(1, len(pairs) - 1))
    margin = 1.96 * spread / math.sqrt(len(pairs))
    samples = sum(game["samples"] for game in games)
    return {
        "games": count,
        "wins": sum(game["score"] == 1.0 for game in games),
        "draws": sum(game["score"] == 0.5 for game in games),
        "losses": sum(game["score"] == 0.0 for game in games),
        "score": mean, "margin": margin,
        "elo": elo(mean), "elo_low": elo(mean - margin), "elo_high": elo(mean + margin),
        "plies": sum(game["plies"] for game in games) / count,
        "captures": sum(game["captures"] for game in games) / count,
        "unfinished": sum(game["unfinished"] for game in games),
        "metrics": {
            name: (
                sum(game["style"][name] for game in games) / samples,
                sum(game["against"][name] for game in games) / samples,
            )
            for name in METRICS
        },
    }


def run(style: str, against: str, level: str, games: int, seed: int = 0, workers: int | None = None,
        max_plies: int = 200, variants: tuple = ()) -> dict:
    jobs = [(style, against, level, seed * 100_003 + index, max_plies, variants) for index in range((games + 1) // 2)]
    pairs = []
    with Pool(workers or max(1, (os.cpu_count() or 2) - 1)) as pool:
        for pair in pool.imap_unordered(play_pair, jobs):
            pairs.append(pair)
            done = [game["score"] for p in pairs for game in p]
            print(f"{len(done)}/{len(jobs) * 2} games: {style} {sum(done)}", flush=True)
    return summarize(pairs)


def report(style: str, against: str, level: str, summary: dict) -> str:
    s = summary
    lines = [
        f"{style} vs {against} at {level}: {s['games']} games, +{s['wins']} ={s['draws']} -{s['losses']}",
        f"score {100 * s['score']:.1f}% +/- {100 * s['margin']:.1f} (95%), "
        f"Elo {s['elo']:+.0f} [{s['elo_low']:+.0f}, {s['elo_high']:+.0f}]",
        f"average length {s['plies']:.0f} plies, {s['captures']:.1f} captures, "
        f"{s['unfinished']} games stopped at the ply limit",
        f"{'metric (average per position)':32}{style:>12}{against:>12}",
    ]
    for name, (mine, theirs) in s["metrics"].items():
        lines.append(f"{name:32}{mine:12.2f}{theirs:12.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--style", default="positional")
    parser.add_argument("--against", default="balanced")
    parser.add_argument("--level", default="medium", choices=list(LEVELS))
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--variant", action="append", default=[], metavar="NAME=JSON")
    parser.add_argument("--variant-base", default="positional", help="style the variants are copied from")
    parser.add_argument("--json", help="also write the summary to this file")
    args = parser.parse_args()
    variants = tuple((spec, args.variant_base) for spec in args.variant)
    for spec, base in variants:
        add_variant(spec, base)
    for name in (args.style, args.against):
        if name not in STYLES:
            parser.error(f"unknown style {name!r}")
    result = run(args.style, args.against, args.level, args.games, args.seed, args.workers, args.max_plies, variants)
    print(report(args.style, args.against, args.level, result))
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle, indent=2)
