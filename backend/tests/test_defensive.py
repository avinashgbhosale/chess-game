import chess
import pytest

from app import defensive
from app.engine import choose_move
from app.evaluation import STYLES

MIDDLEGAME = "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8"


@pytest.mark.parametrize("computer", chess.COLORS)
def test_score_is_the_same_with_colours_swapped(computer):
    board = chess.Board(MIDDLEGAME)
    score = defensive.evaluate_defensive(board, computer)
    assert score == defensive.evaluate_defensive(board.mirror(), not computer)


@pytest.mark.parametrize("computer", chess.COLORS)
def test_start_is_level_whichever_side_the_computer_plays(computer):
    assert defensive.evaluate_defensive(chess.Board(), computer) == 0


@pytest.mark.parametrize("style", list(STYLES))
def test_only_the_defensive_style_uses_the_extra_terms(style, monkeypatch):
    calls = []
    monkeypatch.setattr(defensive, "survey", lambda *args: calls.append(args) or (0, 0, 0))
    choose_move(chess.Board(MIDDLEGAME), "medium", style)
    assert bool(calls) == (style == "defensive")


def test_danger_grows_faster_than_the_number_of_pieces_near_the_king():
    def danger_to_white(fen):
        return defensive.survey(chess.Board(fen), chess.BLACK)[2]

    queen = danger_to_white("4k3/5ppp/8/r7/6q1/8/5PPP/3Q1RK1 w - - 0 1")
    queen_and_rook = danger_to_white("4k3/5ppp/7r/8/6q1/8/5PPP/3Q1RK1 w - - 0 1")
    rook = danger_to_white("4k3/5ppp/7r/8/8/8/5PPP/3Q1RK1 w - - 0 1")
    assert 0 < rook < queen
    assert queen_and_rook > queen + rook


def test_danger_to_the_own_king_counts_more_than_danger_to_the_enemy_king():
    attacked = chess.Board("4k3/5ppp/7r/8/6q1/8/5PPP/3Q1RK1 w - - 0 1")
    as_white = defensive.defensive_score(attacked, chess.WHITE) - defensive.exchange_bonus(attacked, chess.WHITE)
    as_black = defensive.defensive_score(attacked, chess.BLACK) + defensive.exchange_bonus(attacked, chess.BLACK)
    assert as_white < as_black


def test_open_files_beside_the_king_matter_only_with_queens_on():
    closed = chess.Board("3qk3/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1")
    half_open = chess.Board("3qk3/5ppp/8/8/8/8/5P1P/3Q2K1 w - - 0 1")
    no_queens = chess.Board("4k3/5ppp/8/8/8/8/5P1P/6K1 w - - 0 1")
    assert defensive.open_king_files(closed, chess.WHITE) == 0
    assert defensive.open_king_files(half_open, chess.WHITE) == defensive.OPEN_KING_FILE
    assert defensive.open_king_files(no_queens, chess.WHITE) == 0


def test_backward_pawns_and_islands_are_weak():
    chain = chess.Board("4k3/8/8/8/3P4/2P1P3/8/4K3 w - - 0 1")
    # d3 cannot advance past the e5 pawn's guard and its neighbours have already moved on.
    backward = chess.Board("4k3/8/8/4p3/2P1P3/3P4/8/4K3 w - - 0 1")
    islands = chess.Board("4k3/8/8/8/P2P2P1/8/8/4K3 w - - 0 1")
    assert defensive.pawn_weakness(chain, chess.WHITE) == 0
    assert defensive.pawn_weakness(backward, chess.WHITE) == defensive.BACKWARD_PAWN
    assert defensive.pawn_weakness(backward.mirror(), chess.BLACK) == defensive.BACKWARD_PAWN
    assert defensive.pawn_weakness(islands, chess.WHITE) == 2 * defensive.PAWN_ISLAND


def test_exchanges_are_rewarded_and_nothing_is_owed_at_the_start():
    start = chess.Board()
    assert defensive.exchange_bonus(start, chess.WHITE) == 0
    without_queen = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1")
    assert defensive.exchange_bonus(without_queen, chess.WHITE) == defensive.TRADED_PIECE + defensive.TRADED_QUEEN


def test_attacked_pieces_without_a_guard_are_penalised():
    def penalty(fen):
        board = chess.Board(fen)
        guarded, attacked = (defensive.survey(board, color)[0] for color in (chess.WHITE, chess.BLACK))
        return defensive.loose_pieces(board, chess.WHITE, guarded, attacked)

    assert penalty("3rk3/8/8/8/3N4/8/8/4K3 w - - 0 1") == defensive.LOOSE_PIECE
    assert penalty("3rk3/8/8/8/3N4/2P5/8/4K3 w - - 0 1") == 0
    assert penalty("4k3/8/8/4p3/3N4/2P5/8/4K3 w - - 0 1") == defensive.PAWN_THREAT


def test_defensive_computer_shelters_its_king():
    assert choose_move(chess.Board(MIDDLEGAME), "hard", "defensive").uci() == "e1g1"
