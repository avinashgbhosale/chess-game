"""Static evaluation: features of a position and the style weights applied to them."""
from __future__ import annotations

import chess

from .positional import POSITIONAL_FEATURES, positional_score

PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Piece-square tables from White's side, rank 8 first (as printed on a board).
_PST_ROWS = {
    chess.PAWN: [
        0, 0, 0, 0, 0, 0, 0, 0,
        50, 50, 50, 50, 50, 50, 50, 50,
        10, 10, 20, 30, 30, 20, 10, 10,
        5, 5, 10, 25, 25, 10, 5, 5,
        0, 0, 0, 20, 20, 0, 0, 0,
        5, -5, -10, 0, 0, -10, -5, 5,
        5, 10, 10, -20, -20, 10, 10, 5,
        0, 0, 0, 0, 0, 0, 0, 0,
    ],
    chess.KNIGHT: [
        -50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20, 0, 0, 0, 0, -20, -40,
        -30, 0, 10, 15, 15, 10, 0, -30,
        -30, 5, 15, 20, 20, 15, 5, -30,
        -30, 0, 15, 20, 20, 15, 0, -30,
        -30, 5, 10, 15, 15, 10, 5, -30,
        -40, -20, 0, 5, 5, 0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50,
    ],
    chess.BISHOP: [
        -20, -10, -10, -10, -10, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 10, 10, 5, 0, -10,
        -10, 5, 5, 10, 10, 5, 5, -10,
        -10, 0, 10, 10, 10, 10, 0, -10,
        -10, 10, 10, 10, 10, 10, 10, -10,
        -10, 5, 0, 0, 0, 0, 5, -10,
        -20, -10, -10, -10, -10, -10, -10, -20,
    ],
    chess.ROOK: [
        0, 0, 0, 0, 0, 0, 0, 0,
        5, 10, 10, 10, 10, 10, 10, 5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        -5, 0, 0, 0, 0, 0, 0, -5,
        0, 0, 0, 5, 5, 0, 0, 0,
    ],
    chess.QUEEN: [
        -20, -10, -10, -5, -5, -10, -10, -20,
        -10, 0, 0, 0, 0, 0, 0, -10,
        -10, 0, 5, 5, 5, 5, 0, -10,
        -5, 0, 5, 5, 5, 5, 0, -5,
        0, 0, 5, 5, 5, 5, 0, -5,
        -10, 5, 5, 5, 5, 5, 0, -10,
        -10, 0, 5, 0, 0, 0, 0, -10,
        -20, -10, -10, -5, -5, -10, -10, -20,
    ],
}
_KING_MIDDLE = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
]
_KING_END = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]


def _for_white(rows: list[int]) -> list[int]:
    """Re-index a table printed rank 8 first so it can be looked up by square."""
    return [rows[(7 - chess.square_rank(sq)) * 8 + chess.square_file(sq)] for sq in chess.SQUARES]


PST = {piece: _for_white(rows) for piece, rows in _PST_ROWS.items()}
KING_MIDDLE = _for_white(_KING_MIDDLE)
KING_END = _for_white(_KING_END)

CENTER = chess.SquareSet([chess.D4, chess.E4, chess.D5, chess.E5])
FILE_MASKS = [chess.BB_FILES[f] for f in range(8)]

FEATURES = (
    "material",
    "placement",
    "king_placement",
    "center",
    "pawn_structure",
    "passed_pawns",
    "king_shield",
    "king_attack",
    "bishop_pair",
    "rook_files",
)

# Each style is a set of multipliers on the features above. "balanced" is the reference.
STYLES: dict[str, dict] = {
    "balanced": {
        "label": "Balanced",
        "description": "Sound all-round play.",
        "weights": {name: 1.0 for name in FEATURES},
    },
    "aggressive": {
        "label": "Aggressive",
        "description": "Goes after your king and keeps pieces active.",
        "weights": {
            "material": 0.95, "placement": 1.2, "king_placement": 1.0, "center": 1.3,
            "pawn_structure": 0.6, "passed_pawns": 1.0, "king_shield": 0.7,
            "king_attack": 2.5, "bishop_pair": 1.0, "rook_files": 1.4,
        },
        # Weights on ATTACK_FEATURES (below), which only this style uses.
        "attack_weights": {
            "mobility": 0.3, "king_danger": 1.0, "king_lines": 1.0,
            "pawn_storm": 1.0, "development": 1.0,
        },
    },
    "positional": {
        "label": "Positional",
        "description": "Builds a healthy pawn structure and squeezes slowly.",
        "weights": {
            "material": 1.0, "placement": 1.0, "king_placement": 1.0, "center": 1.0,
            "pawn_structure": 1.5, "passed_pawns": 1.2, "king_shield": 1.2,
            "king_attack": 0.8, "bishop_pair": 1.8, "rook_files": 1.2,
        },
        # Terms from app/positional.py; only a style that lists them pays for them.
        "positional_weights": {
            "outposts": 1.0, "backward_pawns": 1.0, "connected_pawns": 1.0,
            "pawn_islands": 1.0, "space": 1.0, "bad_bishop": 1.0, "mobility": 1.0,
            "blockade": 1.0, "rook_seventh": 1.0,
        },
    },
    "defensive": {
        "label": "Defensive",
        "description": "Keeps its king safe and avoids weaknesses.",
        "weights": {
            "material": 1.0, "placement": 1.0, "king_placement": 1.2, "center": 1.0,
            "pawn_structure": 1.5, "passed_pawns": 1.0, "king_shield": 2.2,
            "king_attack": 0.6, "bishop_pair": 1.0, "rook_files": 0.9,
        },
    },
    # Played with the trained model in app/ml (see engine.style_evaluator). These weights are
    # the fallback when the model's weights file cannot be loaded.
    "learned": {
        "label": "Learned",
        "description": "Uses an evaluation trained from the engine's own games.",
        "weights": {name: 1.0 for name in FEATURES},
    },
}
DEFAULT_STYLE = "balanced"


def _endgame(board: chess.Board) -> bool:
    heavy = 0
    for piece_type, value in ((chess.QUEEN, 9), (chess.ROOK, 5), (chess.BISHOP, 3), (chess.KNIGHT, 3)):
        heavy += value * chess.popcount(board.pieces_mask(piece_type, chess.WHITE) | board.pieces_mask(piece_type, chess.BLACK))
    return heavy <= 26


def _side_features(board: chess.Board, color: chess.Color, endgame: bool) -> dict[str, float]:
    f = dict.fromkeys(FEATURES, 0.0)
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)

    for piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        table = PST[piece_type]
        for sq in board.pieces(piece_type, color):
            f["material"] += PIECE_VALUES[piece_type]
            f["placement"] += table[sq if color == chess.WHITE else chess.square_mirror(sq)]

    king = board.king(color)
    if king is not None:
        table = KING_END if endgame else KING_MIDDLE
        f["king_placement"] += table[king if color == chess.WHITE else chess.square_mirror(king)]
        if not endgame:
            forward = 1 if color == chess.WHITE else -1
            rank = chess.square_rank(king) + forward
            if 0 <= rank <= 7:
                for file in range(max(0, chess.square_file(king) - 1), min(7, chess.square_file(king) + 1) + 1):
                    if own_pawns & chess.BB_SQUARES[chess.square(file, rank)]:
                        f["king_shield"] += 12

    for sq in CENTER:
        f["center"] += 6 * chess.popcount(board.attackers_mask(color, sq))
        piece = board.piece_at(sq)
        if piece is not None and piece.color == color and piece.piece_type != chess.KING:
            f["center"] += 10

    enemy_king = board.king(not color)
    if enemy_king is not None and not endgame:
        zone = chess.BB_KING_ATTACKS[enemy_king] | chess.BB_SQUARES[enemy_king]
        for sq in chess.scan_forward(zone):
            f["king_attack"] += 5 * chess.popcount(board.attackers_mask(color, sq))

    for file in range(8):
        on_file = chess.popcount(own_pawns & FILE_MASKS[file])
        if not on_file:
            continue
        if on_file > 1:
            f["pawn_structure"] -= 12 * (on_file - 1)
        neighbours = (FILE_MASKS[file - 1] if file > 0 else 0) | (FILE_MASKS[file + 1] if file < 7 else 0)
        if not own_pawns & neighbours:
            f["pawn_structure"] -= 10 * on_file

    for sq in chess.scan_forward(own_pawns):
        file, rank = chess.square_file(sq), chess.square_rank(sq)
        span = FILE_MASKS[file] | (FILE_MASKS[file - 1] if file > 0 else 0) | (FILE_MASKS[file + 1] if file < 7 else 0)
        ahead = 0
        ranks = range(rank + 1, 8) if color == chess.WHITE else range(0, rank)
        for r in ranks:
            ahead |= chess.BB_RANKS[r]
        if not enemy_pawns & span & ahead:
            advance = rank if color == chess.WHITE else 7 - rank
            f["passed_pawns"] += 8 * advance

    if chess.popcount(board.pieces_mask(chess.BISHOP, color)) >= 2:
        f["bishop_pair"] += 30

    for sq in board.pieces(chess.ROOK, color):
        file_mask = FILE_MASKS[chess.square_file(sq)]
        if not own_pawns & file_mask:
            f["rook_files"] += 20 if not enemy_pawns & file_mask else 10

    return f


def features(board: chess.Board) -> dict[str, float]:
    """Feature values for White minus the same values for Black."""
    endgame = _endgame(board)
    white = _side_features(board, chess.WHITE, endgame)
    black = _side_features(board, chess.BLACK, endgame)
    return {name: white[name] - black[name] for name in FEATURES}


_positional_weights: dict[str, tuple[float, ...] | None] = {}


def _positional_weights_for(style: str) -> tuple[float, ...] | None:
    """The style's weights for app/positional.py in feature order, or None if it has none."""
    try:
        return _positional_weights[style]
    except KeyError:
        extra = STYLES[style].get("positional_weights")
        weights = tuple(extra.get(name, 0.0) for name in POSITIONAL_FEATURES) if extra else None
        _positional_weights[style] = weights
        return weights


def evaluate(board: chess.Board, style: str = DEFAULT_STYLE) -> int:
    """Score in centipawns from the point of view of the side to move."""
    if "attack_weights" in STYLES[style]:
        return _evaluate_attacking(board, style)
    weights = STYLES[style]["weights"]
    values = features(board)
    score = sum(weights[name] * values[name] for name in FEATURES)
    extra = _positional_weights_for(style)
    if extra is not None:
        score += positional_score(board, extra)
    return int(score if board.turn == chess.WHITE else -score)


# ---------------------------------------------------------------------------
# Attacking play. These features are only computed for a style that has an
# "attack_weights" entry (the aggressive style); other styles never pay for them.
# ---------------------------------------------------------------------------

ATTACK_FEATURES = (
    "mobility",      # squares the pieces can go to: activity, the raw material of an initiative
    "king_danger",   # pieces bearing on the enemy king, growing faster than linearly with their number
    "king_lines",    # open and half-open files in front of the enemy king, more so with a rook or queen on them
    "pawn_storm",    # pawns advancing on the enemy king when the kings are on opposite wings
    "development",   # minor pieces still at home lose time
)

_MAX_ATTACK_UNITS = 24
_HOME_MINORS = {
    chess.WHITE: chess.BB_B1 | chess.BB_C1 | chess.BB_F1 | chess.BB_G1,
    chess.BLACK: chess.BB_B8 | chess.BB_C8 | chess.BB_F8 | chess.BB_G8,
}


def _king_zone(king: chess.Square, attacker: chess.Color) -> int:
    """The king, the squares next to it, and one more row on the attacker's side."""
    ring = chess.BB_KING_ATTACKS[king] | chess.BB_SQUARES[king]
    toward = (ring >> 8) if attacker == chess.WHITE else (ring << 8) & chess.BB_ALL
    return ring | toward


# KING_ZONES[attacker][enemy king square]
KING_ZONES = [[_king_zone(sq, color) for sq in chess.SQUARES] for color in (chess.BLACK, chess.WHITE)]


def _attack_side(board: chess.Board, color: chess.Color, endgame: bool) -> tuple[float, float, float, float, float]:
    """ATTACK_FEATURES, in order, for `color` attacking the other king."""
    own = board.occupied_co[color]
    occupied = board.occupied
    free = ~own
    enemy_king = board.king(not color)
    attacking = enemy_king is not None and not endgame
    zone = KING_ZONES[color][enemy_king] if attacking else 0

    mobility = 0
    units = 0
    attackers = 0
    for sq in chess.scan_forward(board.knights & own):
        reach = chess.BB_KNIGHT_ATTACKS[sq]
        mobility += 4 * chess.popcount(reach & free)
        hits = reach & zone
        if hits:
            attackers += 1
            units += 2 + chess.popcount(hits)
    for sq in chess.scan_forward(board.bishops & own):
        reach = chess.BB_DIAG_ATTACKS[sq][chess.BB_DIAG_MASKS[sq] & occupied]
        mobility += 4 * chess.popcount(reach & free)
        hits = reach & zone
        if hits:
            attackers += 1
            units += 2 + chess.popcount(hits)
    for sq in chess.scan_forward(board.rooks & own):
        reach = (chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & occupied]
                 | chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & occupied])
        mobility += 2 * chess.popcount(reach & free)
        hits = reach & zone
        if hits:
            attackers += 1
            units += 3 + chess.popcount(hits)
    queens = board.queens & own
    for sq in chess.scan_forward(queens):
        reach = (chess.BB_DIAG_ATTACKS[sq][chess.BB_DIAG_MASKS[sq] & occupied]
                 | chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & occupied]
                 | chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & occupied])
        mobility += chess.popcount(reach & free)
        hits = reach & zone
        if hits:
            attackers += 1
            units += 5 + chess.popcount(hits)
    if not attacking:
        return mobility, 0, 0, 0, 0

    own_pawns = board.pawns & own
    enemy_pawns = board.pawns & board.occupied_co[not color]
    heavy = (board.rooks | board.queens) & own
    king_file = chess.square_file(enemy_king)
    lines = 0
    storm = 0
    own_king = board.king(color)
    storming = own_king is not None and abs(chess.square_file(own_king) - king_file) >= 3
    for file in range(max(0, king_file - 1), min(7, king_file + 1) + 1):
        mask = FILE_MASKS[file]
        if not enemy_pawns & mask:
            lines += 8
        if not own_pawns & mask:
            lines += 6
            if heavy & mask:
                lines += 12
        elif storming:
            for sq in chess.scan_forward(own_pawns & mask):
                advance = (chess.square_rank(sq) if color == chess.WHITE else 7 - chess.square_rank(sq)) - 3
                if advance > 0:
                    storm += 6 * advance

    # A king still in the middle is a target in itself.
    if 3 <= king_file <= 4:
        units += 3
    if not queens:
        units //= 2
    units = min(units, _MAX_ATTACK_UNITS)
    danger = units * units / 4 if attackers >= 2 else units * units / 12

    minors = (board.knights | board.bishops) & own
    development = -10 * chess.popcount(minors & _HOME_MINORS[color])
    return mobility, danger, lines, storm, development


def attack_features(board: chess.Board) -> dict[str, float]:
    """Attack feature values for White minus the same values for Black."""
    endgame = _endgame(board)
    white = _attack_side(board, chess.WHITE, endgame)
    black = _attack_side(board, chess.BLACK, endgame)
    return {name: w - b for name, w, b in zip(ATTACK_FEATURES, white, black)}


def attack_score(board: chess.Board, weights: dict[str, float]) -> float:
    """Weighted attack features from White's point of view."""
    endgame = _endgame(board)
    white = _attack_side(board, chess.WHITE, endgame)
    black = _attack_side(board, chess.BLACK, endgame)
    return sum(weights[name] * (w - b) for name, w, b in zip(ATTACK_FEATURES, white, black))


# The attack features make this evaluation slower than the plain one, and a search that runs
# out of time plays a shallower move. Remembering scores of positions already seen (the same
# position is reached again by other move orders and at the next search depth) pays that back.
_ATTACK_CACHE: dict[tuple, int] = {}
_ATTACK_CACHE_SIZE = 50_000


def clear_attack_cache() -> None:
    """Forget remembered scores; needed only after changing a style's weights."""
    _ATTACK_CACHE.clear()


def _evaluate_attacking(board: chess.Board, style: str) -> int:
    """`evaluate` for a style with attack weights: the base features plus the attack features."""
    key = (style, board._transposition_key())
    cached = _ATTACK_CACHE.get(key)
    if cached is not None:
        return cached
    entry = STYLES[style]
    weights = entry["weights"]
    values = features(board)
    score = sum(weights[name] * values[name] for name in FEATURES)
    score += attack_score(board, entry["attack_weights"])
    result = int(score if board.turn == chess.WHITE else -score)
    if len(_ATTACK_CACHE) >= _ATTACK_CACHE_SIZE:
        _ATTACK_CACHE.clear()
    _ATTACK_CACHE[key] = result
    return result
