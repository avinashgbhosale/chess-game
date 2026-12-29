"""Move search: iterative-deepening alpha-beta with quiescence."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable

import chess

from .defensive import evaluate_defensive
from .evaluation import DEFAULT_STYLE, PIECE_VALUES, evaluate
from .ml import learned_evaluator

MATE = 100_000
Evaluator = Callable[[chess.Board], int]
LEARNED_STYLE = "learned"


def style_evaluator(style: str) -> Evaluator:
    """The evaluation a style plays with: the trained model for "learned", else the hand-written one."""
    learned = learned_evaluator() if style == LEARNED_STYLE else None
    return learned or (lambda board: evaluate(board, style))


@dataclass(frozen=True)
class Level:
    key: str
    label: str
    description: str
    depth: int
    seconds: float
    # Chance of playing a random legal move, and how far (centipawns) scores are blurred.
    blunder: float = 0.0
    noise: int = 0


LEVELS: dict[str, Level] = {
    level.key: level
    for level in (
        Level("beginner", "Beginner", "Often plays a random move.", 1, 0.5, blunder=0.5, noise=150),
        Level("easy", "Easy", "Sees one move ahead and makes mistakes.", 1, 0.5, blunder=0.15, noise=80),
        Level("medium", "Medium", "Sees two moves ahead.", 2, 1.5, noise=20),
        Level("hard", "Hard", "Sees three moves ahead.", 3, 3.0),
        Level("expert", "Expert", "Searches as deep as it can in a few seconds.", 6, 5.0),
    )
}
DEFAULT_LEVEL = "medium"


class _Timeout(Exception):
    pass


class Searcher:
    def __init__(self, evaluator: Evaluator, deadline: float):
        self.evaluator = evaluator
        self.deadline = deadline
        self.nodes = 0
        self.table: dict[tuple, tuple[int, int, int, chess.Move | None]] = {}

    def _tick(self) -> None:
        self.nodes += 1
        if self.nodes % 512 == 0 and time.monotonic() > self.deadline:
            raise _Timeout

    @staticmethod
    def _order(board: chess.Board, moves, first: chess.Move | None = None):
        def key(move: chess.Move) -> int:
            if move == first:
                return 1_000_000
            score = 0
            if board.is_capture(move):
                victim = board.piece_type_at(move.to_square) or chess.PAWN
                attacker = board.piece_type_at(move.from_square) or chess.PAWN
                score += 10_000 + 10 * PIECE_VALUES[victim] - PIECE_VALUES[attacker]
            if move.promotion:
                score += 9_000 + PIECE_VALUES[move.promotion]
            return score

        return sorted(moves, key=key, reverse=True)

    def quiesce(self, board: chess.Board, alpha: int, beta: int, ply: int) -> int:
        self._tick()
        if board.is_checkmate():
            return -MATE + ply
        stand = self.evaluator(board)
        if stand >= beta:
            return beta
        alpha = max(alpha, stand)
        if ply > 40:
            return alpha
        captures = [m for m in board.legal_moves if board.is_capture(m) or m.promotion]
        for move in self._order(board, captures):
            board.push(move)
            score = -self.quiesce(board, -beta, -alpha, ply + 1)
            board.pop()
            if score >= beta:
                return beta
            alpha = max(alpha, score)
        return alpha

    def negamax(self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int) -> int:
        self._tick()
        if ply and (board.is_repetition(2) or board.halfmove_clock >= 100 or board.is_insufficient_material()):
            return 0
        key = board._transposition_key()
        hit = self.table.get(key)
        best_first = None
        if hit is not None:
            hit_depth, flag, value, best_first = hit
            if hit_depth >= depth and ply:
                if flag == 0 or (flag == 1 and value >= beta) or (flag == -1 and value <= alpha):
                    return value
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if board.is_check() else 0
        if depth <= 0:
            return self.quiesce(board, alpha, beta, ply)

        original_alpha = alpha
        best, best_move = -MATE * 2, None
        for move in self._order(board, moves, best_first):
            board.push(move)
            extend = 1 if board.is_check() and ply < 12 else 0
            score = -self.negamax(board, depth - 1 + extend, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best, best_move = score, move
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        flag = 1 if best >= beta else (-1 if best <= original_alpha else 0)
        self.table[key] = (depth, flag, best, best_move)
        return best

    def root_scores(self, board: chess.Board, depth: int, ordered: list[chess.Move]) -> list[tuple[chess.Move, int]]:
        """Exact score of every root move, so the caller can blur them for weaker levels."""
        scored = []
        for move in ordered:
            board.push(move)
            try:
                score = -self.negamax(board, depth - 1, -MATE * 2, MATE * 2, 1)
            finally:
                board.pop()
            scored.append((move, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored

    def best_move(self, board: chess.Board, depth: int) -> tuple[chess.Move | None, int]:
        score = self.negamax(board, depth, -MATE * 2, MATE * 2, 0)
        entry = self.table.get(board._transposition_key())
        return (entry[3] if entry else None), score


def choose_move(
    board: chess.Board,
    level: str = DEFAULT_LEVEL,
    style: str = DEFAULT_STYLE,
    rng: random.Random | None = None,
    evaluator: Evaluator | None = None,
) -> chess.Move:
    """Pick the computer's move for the side to move. The board is left unchanged."""
    rng = rng or random.Random()
    settings = LEVELS[level]
    moves = list(board.legal_moves)
    if not moves:
        raise ValueError("no legal moves")
    if len(moves) == 1:
        return moves[0]
    if settings.blunder and rng.random() < settings.blunder:
        return rng.choice(moves)

    if evaluator is None and style == "defensive":
        computer = board.turn
        evaluator = lambda b: evaluate_defensive(b, computer)
    evaluator = evaluator or style_evaluator(style)
    board = board.copy()
    searcher = Searcher(evaluator, time.monotonic() + settings.seconds)

    if settings.noise:
        rng.shuffle(moves)
        scored = [(move, 0) for move in moves]
        for depth in range(1, settings.depth + 1):
            try:
                scored = searcher.root_scores(board, depth, [m for m, _ in scored])
            except _Timeout:
                break
        return max(scored, key=lambda item: item[1] + rng.uniform(-settings.noise, settings.noise))[0]

    rng.shuffle(moves)
    choice = moves[0]
    for depth in range(1, settings.depth + 1):
        try:
            move, score = searcher.best_move(board, depth)
        except _Timeout:
            break
        if move is not None:
            choice = move
        if abs(score) > MATE - 1000:
            break
    return choice
