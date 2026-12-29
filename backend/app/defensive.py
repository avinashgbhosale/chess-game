"""Extra evaluation for the "defensive" style.

The shared features treat both kings alike. A defender does not: the king-safety and
pawn penalties here weigh more on the side the computer plays, so it would rather swap
off the pieces aimed at its king than answer an attack with an attack.
"""
from __future__ import annotations

import chess

from .evaluation import evaluate

# How much of the safety penalties counts for the computer itself and for its opponent.
OWN_SHARE = 1.0
OPPONENT_SHARE = 0.4

ATTACKER_UNITS = {chess.KNIGHT: 2, chess.BISHOP: 2, chess.ROOK: 3, chess.QUEEN: 5}
# Penalty by total attacker units: one piece near the king is harmless, three are not.
DANGER = [min(150, units * units * 3 // 2) for units in range(64)]

OPEN_KING_FILE = 10
BACKWARD_PAWN = 8
PAWN_ISLAND = 6
# Restraint: value of each square a piece can go to without being taken by a pawn.
MOBILITY = {chess.KNIGHT: 4, chess.BISHOP: 4, chess.ROOK: 2, chess.QUEEN: 1}
LOOSE_PIECE = 15
PAWN_THREAT = 25
# Bonus for each enemy piece already exchanged, and for the enemy queen (the "Berlin" endgame).
TRADED_PIECE = 6
TRADED_QUEEN = 20

_NOT_FILE_A = chess.BB_ALL & ~chess.BB_FILE_A
_NOT_FILE_H = chess.BB_ALL & ~chess.BB_FILE_H


def _pawn_attacks(pawns: int, color: chess.Color) -> int:
    if color == chess.WHITE:
        return ((pawns & _NOT_FILE_A) << 7 | (pawns & _NOT_FILE_H) << 9) & chess.BB_ALL
    return (pawns & _NOT_FILE_A) >> 9 | (pawns & _NOT_FILE_H) >> 7


def survey(board: chess.Board, color: chess.Color) -> tuple[int, int, int]:
    """One pass over the pieces of `color`: squares attacked, mobility score, and danger to the enemy king."""
    own = board.occupied_co[color]
    enemy_king = board.king(not color)
    zone = 0 if enemy_king is None else chess.BB_KING_ATTACKS[enemy_king] | chess.BB_SQUARES[enemy_king]
    free = ~(own | _pawn_attacks(board.pawns & ~own, not color))
    attacked = _pawn_attacks(board.pawns & own, color)
    mobility = units = 0
    for mask, piece_type in (
        (board.knights, chess.KNIGHT), (board.bishops, chess.BISHOP),
        (board.rooks, chess.ROOK), (board.queens, chess.QUEEN),
    ):
        for sq in chess.scan_forward(mask & own):
            reach = board.attacks_mask(sq)
            attacked |= reach
            mobility += MOBILITY[piece_type] * chess.popcount(reach & free)
            if reach & zone:
                units += ATTACKER_UNITS[piece_type]
    king = board.king(color)
    if king is not None:
        attacked |= chess.BB_KING_ATTACKS[king]
    danger = DANGER[min(units, 63)] if own & (board.queens | board.rooks) else 0
    return attacked, mobility, danger


def open_king_files(board: chess.Board, color: chess.Color) -> int:
    """Penalty for files without own pawns next to the king while the enemy queen is on."""
    enemy = board.occupied_co[not color]
    king = board.king(color)
    if king is None or not enemy & board.queens:
        return 0
    penalty = 0
    file = chess.square_file(king)
    for f in range(max(0, file - 1), min(7, file + 1) + 1):
        on_file = board.pawns & chess.BB_FILES[f]
        if not on_file:
            penalty += 2 * OPEN_KING_FILE
        elif not on_file & ~enemy:
            penalty += OPEN_KING_FILE
    return penalty


def pawn_weakness(board: chess.Board, color: chess.Color) -> int:
    """Penalty for backward pawns and for every pawn island after the first."""
    pawns = board.pawns & board.occupied_co[color]
    if not pawns:
        return 0
    # Squares our pawns guard now or could guard later by advancing.
    cover = _pawn_attacks(pawns, color)
    if color == chess.WHITE:
        for shift in (8, 16, 32):
            cover |= cover << shift
        stops = pawns << 8
    else:
        for shift in (8, 16, 32):
            cover |= cover >> shift
        stops = pawns >> 8
    enemy_guard = _pawn_attacks(board.pawns & board.occupied_co[not color], not color)
    penalty = BACKWARD_PAWN * chess.popcount(stops & enemy_guard & ~cover)

    files = pawns
    for shift in (8, 16, 32):
        files |= files >> shift
    files &= 0xFF
    islands = chess.popcount(files & ~(files << 1))
    return penalty + PAWN_ISLAND * (islands - 1)


def loose_pieces(board: chess.Board, color: chess.Color, guarded: int, attacked: int) -> int:
    """Penalty for pieces of `color` that are attacked and unguarded, or attacked by a pawn."""
    own = board.occupied_co[color]
    pieces = own & ~board.pawns & ~board.kings
    by_pawn = pieces & _pawn_attacks(board.pawns & ~own, not color)
    return (
        LOOSE_PIECE * chess.popcount(pieces & attacked & ~guarded & ~by_pawn)
        + PAWN_THREAT * chess.popcount(by_pawn)
    )


def exchange_bonus(board: chess.Board, computer: chess.Color) -> int:
    """Reward for attackers the opponent no longer has."""
    enemy = board.occupied_co[not computer]
    pieces = chess.popcount(enemy & ~board.pawns & ~board.kings)
    bonus = TRADED_PIECE * max(0, 7 - pieces)
    return bonus if enemy & board.queens else bonus + TRADED_QUEEN


def defensive_score(board: chess.Board, computer: chess.Color) -> float:
    """The terms of this module in centipawns for White, when the computer plays `computer`."""
    white_attacks, white_mobility, black_danger = survey(board, chess.WHITE)
    black_attacks, black_mobility, white_danger = survey(board, chess.BLACK)
    white_risk = white_danger + open_king_files(board, chess.WHITE) + pawn_weakness(board, chess.WHITE)
    black_risk = black_danger + open_king_files(board, chess.BLACK) + pawn_weakness(board, chess.BLACK)
    score = (
        white_mobility - black_mobility
        - loose_pieces(board, chess.WHITE, white_attacks, black_attacks)
        + loose_pieces(board, chess.BLACK, black_attacks, white_attacks)
    )
    if computer == chess.WHITE:
        return score + OPPONENT_SHARE * black_risk - OWN_SHARE * white_risk + exchange_bonus(board, chess.WHITE)
    return score + OWN_SHARE * black_risk - OPPONENT_SHARE * white_risk - exchange_bonus(board, chess.BLACK)


def evaluate_defensive(board: chess.Board, computer: chess.Color) -> int:
    """Like evaluate(board, "defensive") plus the terms above, for the side to move."""
    score = defensive_score(board, computer)
    return evaluate(board, "defensive") + int(score if board.turn == chess.WHITE else -score)
