"""Loading the trained weights and scoring positions with them."""
from __future__ import annotations

import json
import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable

import chess
from chess import (
    BB_DIAG_ATTACKS,
    BB_DIAG_MASKS,
    BB_FILE_ATTACKS,
    BB_ALL,
    BB_FILE_MASKS,
    BB_KING_ATTACKS,
    BB_KNIGHT_ATTACKS,
    BB_RANK_ATTACKS,
    BB_RANK_MASKS,
    popcount,
    scan_forward,
)

from .features import (
    ADJACENT_FILES,
    FRONT_FILE,
    FRONT_SPAN,
    INDEX,
    KING_ZONE,
    MAX_PHASE,
    N_FEATURES,
    SHIELD,
)

log = logging.getLogger(__name__)

DEFAULT_WEIGHTS = Path(__file__).with_name("weights.json")
WEIGHTS_ENV = "CHESS_ML_WEIGHTS"
FORMAT = "tapered-linear-v1"  # bump when the feature list changes
_FILES = [chess.BB_FILES[f] for f in range(8)]
_NOT_FILE_A, _NOT_FILE_H = ~chess.BB_FILE_A, ~chess.BB_FILE_H
_MOVER, _WAITER, _TEMPO = INDEX["mover_pawn_threatened"], INDEX["waiter_pawn_threatened"], INDEX["tempo"]


class LearnedEvaluator:
    """Callable `board -> centipawns for the side to move`, as `engine.choose_move` expects."""

    def __init__(self, middle: list[float], end: list[float]):
        if len(middle) != N_FEATURES or len(end) != N_FEATURES:
            raise ValueError(f"expected {N_FEATURES} weights per phase")
        self.middle, self.end = list(middle), list(end)
        # Piece-square tables indexed [slot][color][square] with Black's squares already mirrored.
        self._tables = []
        for weights in (self.middle, self.end):
            per_slot = []
            for slot in range(6):
                white = weights[slot * 64:(slot + 1) * 64]
                black = [white[chess.square_mirror(sq)] for sq in chess.SQUARES]
                per_slot.append((black, white))
            self._tables.append(per_slot)

    def _pair(self, name: str) -> tuple[float, float]:
        return self.middle[INDEX[name]], self.end[INDEX[name]]

    def __call__(self, board: chess.Board) -> int:
        mid_tables, end_tables = self._tables
        occupied = board.occupied
        all_pawns, knights, bishops, rooks, queens = board.pawns, board.knights, board.bishops, board.rooks, board.queens
        kings = board.kings
        white, black = board.occupied_co[True], board.occupied_co[False]
        white_pawns, black_pawns = all_pawns & white, all_pawns & black
        # Indexed by colour (False/0 is Black): squares attacked by pawns, minor pieces, rooks, anything.
        by_pawn = [
            (black_pawns >> 7) & _NOT_FILE_A | (black_pawns >> 9) & _NOT_FILE_H,
            ((white_pawns << 7) & _NOT_FILE_H | (white_pawns << 9) & _NOT_FILE_A) & BB_ALL,
        ]
        by_minor, by_rook, by_any = [0, 0], [0, 0], [0, 0]
        mid = end = 0.0
        # Counts for the features that are not piece-square lookups, White minus Black.
        doubled = isolated = pair = open_file = half_open = shield = 0
        mob_n = mob_b = mob_r = mob_q = zone_attacks = 0
        passed = [0] * 8

        for color, sign in ((True, 1), (False, -1)):
            own = white if color else black
            pawns = all_pawns & own
            enemy_pawns = all_pawns & ~own
            enemy_king = kings & ~own
            zone = KING_ZONE[enemy_king.bit_length() - 1] if enemy_king else 0
            safe = ~own & ~by_pawn[not color]
            side_mid = side_end = 0.0
            minor_attacks = rook_attacks = 0

            table_m, table_e = mid_tables[0][color], end_tables[0][color]
            front_file, front_span = FRONT_FILE[color], FRONT_SPAN[color]
            for sq in scan_forward(pawns):
                side_mid += table_m[sq]
                side_end += table_e[sq]
                if pawns & front_file[sq]:
                    doubled += sign
                if not pawns & ADJACENT_FILES[sq & 7]:
                    isolated += sign
                if not enemy_pawns & front_span[sq]:
                    passed[(sq >> 3) if color else 7 - (sq >> 3)] += sign

            table_m, table_e = mid_tables[1][color], end_tables[1][color]
            for sq in scan_forward(knights & own):
                side_mid += table_m[sq]
                side_end += table_e[sq]
                attacks = BB_KNIGHT_ATTACKS[sq]
                minor_attacks |= attacks
                mob_n += sign * popcount(attacks & safe)
                zone_attacks += sign * popcount(attacks & zone)

            table_m, table_e = mid_tables[2][color], end_tables[2][color]
            own_bishops = bishops & own
            for sq in scan_forward(own_bishops):
                side_mid += table_m[sq]
                side_end += table_e[sq]
                attacks = BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occupied]
                minor_attacks |= attacks
                mob_b += sign * popcount(attacks & safe)
                zone_attacks += sign * popcount(attacks & zone)
            if own_bishops & (own_bishops - 1):
                pair += sign

            table_m, table_e = mid_tables[3][color], end_tables[3][color]
            for sq in scan_forward(rooks & own):
                side_mid += table_m[sq]
                side_end += table_e[sq]
                attacks = BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occupied] | BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occupied]
                rook_attacks |= attacks
                mob_r += sign * popcount(attacks & safe)
                zone_attacks += sign * popcount(attacks & zone)
                on_file = _FILES[sq & 7]
                if not pawns & on_file:
                    if enemy_pawns & on_file:
                        half_open += sign
                    else:
                        open_file += sign

            any_attacks = by_pawn[color] | minor_attacks | rook_attacks
            table_m, table_e = mid_tables[4][color], end_tables[4][color]
            for sq in scan_forward(queens & own):
                side_mid += table_m[sq]
                side_end += table_e[sq]
                attacks = (
                    BB_DIAG_ATTACKS[sq][BB_DIAG_MASKS[sq] & occupied]
                    | BB_RANK_ATTACKS[sq][BB_RANK_MASKS[sq] & occupied]
                    | BB_FILE_ATTACKS[sq][BB_FILE_MASKS[sq] & occupied]
                )
                any_attacks |= attacks
                mob_q += sign * popcount(attacks & safe)
                zone_attacks += sign * popcount(attacks & zone)

            king = kings & own
            if king:
                sq = king.bit_length() - 1
                side_mid += mid_tables[5][color][sq]
                side_end += end_tables[5][color][sq]
                shield += sign * popcount(pawns & SHIELD[color][sq])
                any_attacks |= BB_KING_ATTACKS[sq]

            by_minor[color], by_rook[color], by_any[color] = minor_attacks, rook_attacks, any_attacks
            mid += sign * side_mid
            end += sign * side_end

        turn = board.turn
        m, e = self.middle, self.end
        for color, sign in ((True, 1), (False, -1)):
            own, enemy = (white, not color) if color else (black, not color)
            hanging = by_any[enemy] & ~by_any[color]
            cheaper = by_pawn[enemy]
            n_pawn = popcount(all_pawns & own & hanging)
            n_minor = popcount((knights | bishops) & own & (cheaper | hanging))
            cheaper |= by_minor[enemy]
            n_rook = popcount(rooks & own & (cheaper | hanging))
            n_queen = popcount(queens & own & (cheaper | by_rook[enemy] | hanging))
            if not (n_pawn or n_minor or n_rook or n_queen):
                continue
            if color == turn:
                base = _MOVER
                extra = n_minor + n_rook + n_queen - 1
                if extra > 0:
                    mid += sign * extra * m[base + 4]
                    end += sign * extra * e[base + 4]
            else:
                base = _WAITER
            mid += sign * (n_pawn * m[base] + n_minor * m[base + 1] + n_rook * m[base + 2] + n_queen * m[base + 3])
            end += sign * (n_pawn * e[base] + n_minor * e[base + 1] + n_rook * e[base + 2] + n_queen * e[base + 3])

        base = INDEX["bishop_pair"]
        counts = (pair, doubled, isolated, *passed[1:7], open_file, half_open, shield, mob_n, mob_b, mob_r, mob_q, zone_attacks)
        for offset, count in enumerate(counts):
            if count:
                mid += count * m[base + offset]
                end += count * e[base + offset]
        if turn:
            mid += m[_TEMPO]
            end += e[_TEMPO]
        else:
            mid -= m[_TEMPO]
            end -= e[_TEMPO]

        phase = popcount(knights | bishops) + 2 * popcount(rooks) + 4 * popcount(queens)
        if phase > MAX_PHASE:
            phase = MAX_PHASE
        score = (mid * phase + end * (MAX_PHASE - phase)) / MAX_PHASE
        return int(score) if turn else int(-score)


def load_evaluator(path: str | os.PathLike | None = None) -> LearnedEvaluator:
    """Read a weights file; raises if it is missing or malformed."""
    path = Path(path or os.environ.get(WEIGHTS_ENV) or DEFAULT_WEIGHTS)
    data = json.loads(path.read_text())
    if data.get("format") != FORMAT:
        raise ValueError(f"unsupported weights format {data.get('format')!r}")
    return LearnedEvaluator([float(v) for v in data["middle"]], [float(v) for v in data["end"]])


@lru_cache(maxsize=1)
def learned_evaluator() -> Callable[[chess.Board], int] | None:
    """The shipped model, or None when its weights cannot be used (callers fall back to the hand-written evaluation)."""
    try:
        return load_evaluator()
    except Exception as exc:  # a broken weights file must never stop the game
        log.warning("Learned evaluation unavailable (%s); using the hand-written evaluation.", exc)
        return None
