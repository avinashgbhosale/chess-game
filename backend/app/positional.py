"""Extra evaluation terms for the "positional" style.

The ideas come from the classical positional school (Nimzowitsch, Capablanca, Karpov):
occupy outposts, leave the opponent with backward pawns and few pawn islands, keep the
pawns connected, take space, blockade passed pawns, avoid a bad bishop, and improve the
worst-placed piece while restricting the opponent's (prophylaxis). Everything works on
raw bitboards because the evaluation runs at every leaf of the search.

A style opts in by listing weights under "positional_weights"; the other styles never
call into this module.
"""
from __future__ import annotations

import chess

POSITIONAL_FEATURES = (
    "outposts",
    "backward_pawns",
    "connected_pawns",
    "pawn_islands",
    "space",
    "bad_bishop",
    "mobility",
    "blockade",
    "rook_seventh",
)

_ALL = chess.BB_ALL
_NOT_A = _ALL & ~chess.BB_FILE_A
_NOT_H = _ALL & ~chess.BB_FILE_H
_LIGHT = chess.BB_LIGHT_SQUARES
_DARK = chess.BB_DARK_SQUARES
_CENTER_FILES = chess.BB_FILE_C | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_F
# Ranks where a piece is an outpost, and the home zone counted as space, per colour.
_OUTPOST_RANKS = {
    chess.WHITE: chess.BB_RANK_4 | chess.BB_RANK_5 | chess.BB_RANK_6,
    chess.BLACK: chess.BB_RANK_5 | chess.BB_RANK_4 | chess.BB_RANK_3,
}
_SPACE_ZONE = {
    chess.WHITE: _CENTER_FILES & (chess.BB_RANK_2 | chess.BB_RANK_3 | chess.BB_RANK_4),
    chess.BLACK: _CENTER_FILES & (chess.BB_RANK_7 | chess.BB_RANK_6 | chess.BB_RANK_5),
}
_SEVENTH = {chess.WHITE: chess.BB_RANK_7, chess.BLACK: chess.BB_RANK_2}
_EIGHTH = {chess.WHITE: chess.BB_RANK_8, chess.BLACK: chess.BB_RANK_1}

# Score by number of safe squares a piece can go to. The tables are concave: getting a
# piece from one square to three is worth more than from seven to nine, which is the
# "improve your worst piece" rule.
_MOBILITY = {
    chess.KNIGHT: (-30, -20, -10, -4, 0, 4, 8, 11, 13),
    chess.BISHOP: (-25, -15, -8, -3, 0, 3, 6, 9, 11, 13, 15, 16, 17, 18),
    chess.ROOK: (-20, -14, -9, -5, -2, 0, 2, 4, 6, 8, 10, 11, 12, 13, 14),
}


def _north_fill(bb: int) -> int:
    bb |= bb << 8
    bb |= bb << 16
    bb |= bb << 32
    return bb & _ALL


def _south_fill(bb: int) -> int:
    bb |= bb >> 8
    bb |= bb >> 16
    bb |= bb >> 32
    return bb


def _pawn_attacks(pawns: int, color: chess.Color) -> int:
    if color == chess.WHITE:
        return ((pawns << 7) & _NOT_H) | ((pawns << 9) & _NOT_A)
    return ((pawns >> 9) & _NOT_H) | ((pawns >> 7) & _NOT_A)


def pawn_islands(pawns: int) -> int:
    """Number of groups of adjacent files that hold at least one of the pawns."""
    files = _south_fill(pawns) & 0xFF
    return chess.popcount(files & ~(files << 1))


def _side(board: chess.Board, color: chess.Color, middlegame: bool) -> tuple[float, ...]:
    white = color == chess.WHITE
    own = board.occupied_co[color]
    pawns = board.pawns & own
    enemy_pawns = board.pawns & board.occupied_co[not color]
    knights = board.knights & own
    bishops = board.bishops & own
    rooks = board.rooks & own

    attacks = _pawn_attacks(pawns, color)
    enemy_attacks = _pawn_attacks(enemy_pawns, not color)
    if white:
        # Squares a pawn of each side could ever attack as the pawns advance.
        attack_span = _north_fill(attacks)
        enemy_attack_span = _south_fill(enemy_attacks)
        enemy_front = _south_fill(enemy_pawns >> 8)
        own_front = _north_fill((pawns << 8) & _ALL)
        behind_pawns = (pawns >> 8) | (pawns >> 16) | (pawns >> 24)
    else:
        attack_span = _south_fill(attacks)
        enemy_attack_span = _north_fill(enemy_attacks)
        enemy_front = _north_fill((enemy_pawns << 8) & _ALL)
        own_front = _south_fill(pawns >> 8)
        behind_pawns = ((pawns << 8) | (pawns << 16) | (pawns << 24)) & _ALL

    # Outposts: a minor piece on the 4th-6th rank that no enemy pawn can ever chase away.
    holes = _OUTPOST_RANKS[color] & ~enemy_attack_span
    outposts = (
        12 * chess.popcount(knights & holes)
        + 14 * chess.popcount(knights & holes & attacks)
        + 6 * chess.popcount(bishops & holes)
        + 6 * chess.popcount(bishops & holes & attacks)
    )

    # Backward pawns: the square in front is covered by an enemy pawn and no own pawn
    # can ever support the advance.
    stop_denied = enemy_attacks & ~attack_span
    backward = pawns & ((stop_denied >> 8) if white else (stop_denied << 8))
    half_open = backward & ~enemy_front
    backward_pawns = -8 * chess.popcount(backward) - 6 * chess.popcount(half_open)

    # Connected pawns: defended by a pawn, or side by side with one.
    phalanx = pawns & (((pawns << 1) & _NOT_A) | ((pawns >> 1) & _NOT_H))
    connected_pawns = 5 * chess.popcount(pawns & attacks) + 3 * chess.popcount(phalanx)

    islands = -7 * max(0, pawn_islands(pawns) - 1)

    space = 0
    if middlegame:
        safe = _SPACE_ZONE[color] & ~pawns & ~enemy_attacks
        space = 2 * (chess.popcount(safe) + chess.popcount(safe & behind_pawns))

    # Bad bishop: own pawns fixed on the bishop's colour, worst when they are in the centre.
    bad_bishop = 0
    for colour_squares in (_LIGHT, _DARK):
        if bishops & colour_squares:
            same = pawns & colour_squares
            bad_bishop -= 3 * chess.popcount(same) + 3 * chess.popcount(same & _CENTER_FILES)

    # Mobility counts squares not held by an own piece or covered by an enemy pawn, so a
    # pawn move that takes squares from an enemy piece (prophylaxis) shows up here too.
    safe_squares = ~own & ~enemy_attacks
    attacks_mask = board.attacks_mask
    mobility = 0
    for piece_type, pieces in ((chess.KNIGHT, knights), (chess.BISHOP, bishops), (chess.ROOK, rooks)):
        table = _MOBILITY[piece_type]
        for sq in chess.scan_forward(pieces):
            mobility += table[chess.popcount(attacks_mask(sq) & safe_squares)]

    # Blockade: a piece on the square in front of an enemy passed pawn, a knight best of all.
    blockade = 0
    enemy_passed = enemy_pawns & ~(own_front | ((own_front << 1) & _NOT_A) | ((own_front >> 1) & _NOT_H))
    if enemy_passed:
        stops = (enemy_passed >> 8) if white else ((enemy_passed << 8) & _ALL)
        blockade = (
            18 * chess.popcount(stops & knights)
            + 12 * chess.popcount(stops & bishops)
            + 5 * chess.popcount(stops & own & ~knights & ~bishops & ~pawns)
        )

    rook_seventh = 0
    on_seventh = rooks & _SEVENTH[color]
    if on_seventh and (enemy_pawns & _SEVENTH[color] or board.kings & board.occupied_co[not color] & _EIGHTH[color]):
        rook_seventh = 15 * chess.popcount(on_seventh)

    return (outposts, backward_pawns, connected_pawns, islands, space, bad_bishop, mobility, blockade, rook_seventh)


def _middlegame(board: chess.Board) -> bool:
    heavy = (
        9 * chess.popcount(board.queens)
        + 5 * chess.popcount(board.rooks)
        + 3 * chess.popcount(board.bishops | board.knights)
    )
    return heavy > 26


def positional_features(board: chess.Board) -> dict[str, float]:
    """Feature values for White minus the same values for Black."""
    middlegame = _middlegame(board)
    white = _side(board, chess.WHITE, middlegame)
    black = _side(board, chess.BLACK, middlegame)
    return {name: w - b for name, w, b in zip(POSITIONAL_FEATURES, white, black)}


def positional_score(board: chess.Board, weights: tuple[float, ...]) -> float:
    """Weighted sum from White's point of view; `weights` follows POSITIONAL_FEATURES."""
    middlegame = _middlegame(board)
    white = _side(board, chess.WHITE, middlegame)
    black = _side(board, chess.BLACK, middlegame)
    total = 0.0
    for weight, w, b in zip(weights, white, black):
        total += weight * (w - b)
    return total
