"""Inputs of the learned evaluation.

Every feature is a count for White minus the same count for Black. The model keeps two
weights per feature (middlegame and endgame) and blends them by the material left.
`extract` is the readable reference used for training; `model.LearnedEvaluator` computes
the same sum with precomputed tables, and the tests check that the two agree.
"""
from __future__ import annotations

import chess

from ..evaluation import KING_END, KING_MIDDLE, PIECE_VALUES, PST

PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
PHASE_WEIGHT = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}
MAX_PHASE = 24

# Layout: 6 x 64 piece-square counts, then the named extras.
N_PST = 6 * 64
EXTRAS = (
    "bishop_pair",
    "doubled_pawn",
    "isolated_pawn",
    "passed_rank_2", "passed_rank_3", "passed_rank_4", "passed_rank_5", "passed_rank_6", "passed_rank_7",
    "rook_open_file",
    "rook_half_open_file",
    "king_shield",
    # Squares a piece attacks that are not held by its own side or covered by an enemy pawn.
    "knight_mobility", "bishop_mobility", "rook_mobility", "queen_mobility",
    "king_zone_attacks",
    # Pieces that can be won: attacked by something cheaper, or attacked and undefended.
    # Counted separately for the side to move (it can save one) and the side that waits.
    "mover_pawn_threatened", "mover_minor_threatened", "mover_rook_threatened", "mover_queen_threatened",
    "mover_extra_threatened",
    "waiter_pawn_threatened", "waiter_minor_threatened", "waiter_rook_threatened", "waiter_queen_threatened",
    "tempo",
)
INDEX = {name: N_PST + i for i, name in enumerate(EXTRAS)}
N_FEATURES = N_PST + len(EXTRAS)
FEATURE_NAMES = tuple(
    f"{chess.piece_name(pt)}_{chess.square_name(sq)}" for pt in PIECE_TYPES for sq in chess.SQUARES
) + EXTRAS

_FILES = [chess.BB_FILES[f] for f in range(8)]
ADJACENT_FILES = [(_FILES[f - 1] if f > 0 else 0) | (_FILES[f + 1] if f < 7 else 0) for f in range(8)]


def _ahead(color: chess.Color, square: int) -> int:
    rank = chess.square_rank(square)
    ranks = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)
    mask = 0
    for r in ranks:
        mask |= chess.BB_RANKS[r]
    return mask


# Indexed [color][square]; chess.WHITE is True, so index 1 is White.
FRONT_FILE = [[_ahead(c, sq) & _FILES[chess.square_file(sq)] for sq in chess.SQUARES] for c in (False, True)]
FRONT_SPAN = [
    [_ahead(c, sq) & (_FILES[chess.square_file(sq)] | ADJACENT_FILES[chess.square_file(sq)]) for sq in chess.SQUARES]
    for c in (False, True)
]


def _shield(color: chess.Color, square: int) -> int:
    rank = chess.square_rank(square) + (1 if color == chess.WHITE else -1)
    if not 0 <= rank <= 7:
        return 0
    file = chess.square_file(square)
    return sum(chess.BB_SQUARES[chess.square(f, rank)] for f in range(max(0, file - 1), min(7, file + 1) + 1))


SHIELD = [[_shield(c, sq) for sq in chess.SQUARES] for c in (False, True)]
KING_ZONE = [chess.BB_KING_ATTACKS[sq] | chess.BB_SQUARES[sq] for sq in chess.SQUARES]
_MOBILITY = {
    chess.KNIGHT: INDEX["knight_mobility"],
    chess.BISHOP: INDEX["bishop_mobility"],
    chess.ROOK: INDEX["rook_mobility"],
    chess.QUEEN: INDEX["queen_mobility"],
}


def phase(board: chess.Board) -> int:
    """24 with all pieces on the board, 0 with only kings and pawns."""
    total = (
        chess.popcount(board.knights | board.bishops)
        + 2 * chess.popcount(board.rooks)
        + 4 * chess.popcount(board.queens)
    )
    return min(MAX_PHASE, total)


def pawn_attacks(pawns: int, color: chess.Color) -> int:
    if color == chess.WHITE:
        return ((pawns << 7) & ~chess.BB_FILE_H | (pawns << 9) & ~chess.BB_FILE_A) & chess.BB_ALL
    return (pawns >> 7) & ~chess.BB_FILE_A | (pawns >> 9) & ~chess.BB_FILE_H


def _threatened(board: chess.Board, color: chess.Color) -> list[int]:
    """How many of `color`'s pawns, minor pieces, rooks and queens can be won."""
    enemy = not color
    by = {pt: 0 for pt in PIECE_TYPES}
    for sq in chess.scan_forward(board.occupied_co[enemy]):
        by[board.piece_type_at(sq)] |= board.attacks_mask(sq)
    by_minor = by[chess.KNIGHT] | by[chess.BISHOP]
    attacked = by[chess.PAWN] | by_minor | by[chess.ROOK] | by[chess.QUEEN] | by[chess.KING]
    defended = 0
    for sq in chess.scan_forward(board.occupied_co[color]):
        defended |= board.attacks_mask(sq)
    hanging = attacked & ~defended
    counts = []
    for piece_types, cheaper in (
        ((chess.PAWN,), 0),
        ((chess.KNIGHT, chess.BISHOP), by[chess.PAWN]),
        ((chess.ROOK,), by[chess.PAWN] | by_minor),
        ((chess.QUEEN,), by[chess.PAWN] | by_minor | by[chess.ROOK]),
    ):
        pieces = 0
        for piece_type in piece_types:
            pieces |= board.pieces_mask(piece_type, color)
        counts.append(chess.popcount(pieces & (cheaper | hanging)))
    return counts


def extract(board: chess.Board) -> list[int]:
    """Feature counts, White minus Black."""
    x = [0] * N_FEATURES
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        counts = _threatened(board, color)
        role = "mover" if color == board.turn else "waiter"
        for kind, count in zip(("pawn", "minor", "rook", "queen"), counts):
            x[INDEX[f"{role}_{kind}_threatened"]] += sign * count
        if role == "mover":
            x[INDEX["mover_extra_threatened"]] += sign * max(0, sum(counts[1:]) - 1)
    for color, sign in ((chess.WHITE, 1), (chess.BLACK, -1)):
        own = board.occupied_co[color]
        pawns = board.pawns & own
        enemy_pawns = board.pawns & ~own
        enemy_king = board.king(not color)
        zone = KING_ZONE[enemy_king] if enemy_king is not None else 0
        safe = ~own & ~pawn_attacks(enemy_pawns, not color)

        for slot, piece_type in enumerate(PIECE_TYPES):
            for sq in board.pieces(piece_type, color):
                relative = sq if color == chess.WHITE else chess.square_mirror(sq)
                x[slot * 64 + relative] += sign
                if piece_type in _MOBILITY:
                    attacks = board.attacks_mask(sq)
                    x[_MOBILITY[piece_type]] += sign * chess.popcount(attacks & safe)
                    x[INDEX["king_zone_attacks"]] += sign * chess.popcount(attacks & zone)

        for sq in chess.scan_forward(pawns):
            file = chess.square_file(sq)
            if pawns & FRONT_FILE[color][sq]:
                x[INDEX["doubled_pawn"]] += sign
            if not pawns & ADJACENT_FILES[file]:
                x[INDEX["isolated_pawn"]] += sign
            if not enemy_pawns & FRONT_SPAN[color][sq]:
                rank = chess.square_rank(sq) if color == chess.WHITE else 7 - chess.square_rank(sq)
                x[INDEX[f"passed_rank_{rank + 1}"]] += sign

        if chess.popcount(board.bishops & own) >= 2:
            x[INDEX["bishop_pair"]] += sign
        for sq in chess.scan_forward(board.rooks & own):
            on_file = _FILES[chess.square_file(sq)]
            if not pawns & on_file:
                x[INDEX["rook_half_open_file" if enemy_pawns & on_file else "rook_open_file"]] += sign
        king = board.king(color)
        if king is not None:
            x[INDEX["king_shield"]] += sign * chess.popcount(pawns & SHIELD[color][king])

    x[INDEX["tempo"]] = 1 if board.turn == chess.WHITE else -1
    return x


def prior_weights() -> tuple[list[float], list[float]]:
    """The hand-written evaluation's material and tables, used to start and to regularise training."""
    middle, end = [0.0] * N_FEATURES, [0.0] * N_FEATURES
    for slot, piece_type in enumerate(PIECE_TYPES):
        for sq in chess.SQUARES:
            if piece_type == chess.KING:
                middle[slot * 64 + sq], end[slot * 64 + sq] = KING_MIDDLE[sq], KING_END[sq]
            else:
                middle[slot * 64 + sq] = end[slot * 64 + sq] = PIECE_VALUES[piece_type] + PST[piece_type][sq]
    both = {"bishop_pair": 30, "doubled_pawn": -12, "isolated_pawn": -10, "rook_open_file": 20, "rook_half_open_file": 10}
    for rank in range(2, 8):
        both[f"passed_rank_{rank}"] = 8 * (rank - 1)
    for name, value in both.items():
        middle[INDEX[name]] = end[INDEX[name]] = value
    middle[INDEX["king_shield"]] = 12
    return middle, end
