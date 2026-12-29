"""Self-play games that produce labelled training positions.

Both sides search to a fixed depth (no clock, so a seed always gives the same game) and
play a random move now and then so that unbalanced positions are covered. Every quiet
position is stored with the search score of the move played and the game's result.
"""
from __future__ import annotations

import math
import random

import chess
import numpy as np

from app.engine import MATE, Searcher
from app.evaluation import evaluate
from app.ml.features import N_FEATURES, extract, phase

MAX_PLIES = 240
SCORE_LIMIT = 3000


def search(board: chess.Board, evaluator, depth: int) -> tuple[chess.Move | None, int]:
    searcher = Searcher(evaluator, math.inf)
    move, score = None, 0
    for d in range(1, depth + 1):
        move, score = searcher.best_move(board, d)
        if abs(score) > MATE - 1000:
            break
    return move, score


def play(seed: int, depth: int, explore: float):
    """One game: (positions as FEN, search score for White, whether the position is quiet, result for White).

    The result is NaN for a game that hit the move limit; only its search scores are used.
    """
    rng = random.Random(seed)
    board = chess.Board()
    for _ in range(rng.randint(2, 8)):
        if board.is_game_over():
            break
        board.push(rng.choice(list(board.legal_moves)))

    fens, scores, quiet = [], [], []
    while board.outcome(claim_draw=True) is None and board.ply() < MAX_PLIES:
        move, score = search(board, evaluate, depth)
        if move is None:
            move = rng.choice(list(board.legal_moves))
        elif abs(score) < SCORE_LIMIT:
            fens.append(board.fen())
            scores.append(score if board.turn == chess.WHITE else -score)
            quiet.append(not (board.is_check() or board.is_capture(move) or move.promotion))
        if rng.random() < explore:
            move = rng.choice(list(board.legal_moves))
        board.push(move)

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        result = math.nan
    else:
        result = 0.5 if outcome.winner is None else float(outcome.winner == chess.WHITE)
    return fens, scores, quiet, result


def featurize(fens: list[str]):
    """Model inputs for a batch of positions: (features int8 [n, F], phase uint8 [n])."""
    boards = [chess.Board(fen) for fen in fens]
    x = np.array([extract(b) for b in boards], dtype=np.int16).reshape(len(boards), N_FEATURES)
    return np.clip(x, -127, 127).astype(np.int8), np.array([phase(b) for b in boards], dtype=np.uint8)
