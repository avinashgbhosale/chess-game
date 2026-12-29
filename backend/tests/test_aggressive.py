import chess
import pytest

from app.evaluation import (
    ATTACK_FEATURES,
    FEATURES,
    STYLES,
    attack_features,
    attack_score,
    evaluate,
    features,
)
from tools import style_stats

# White has a queen, rook, bishop and knight pointed at a castled king; Black's pieces are far away.
ATTACK = "r4rk1/ppp2ppp/8/n7/3P2Q1/3B1N2/PP3PPP/4R1K1 w - - 0 1"
QUIET = "r4rk1/ppp2ppp/8/n7/3P4/3B1N2/PP1Q1PPP/R5K1 w - - 0 1"
MIDDLEGAMES = [
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8",
    "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P1b1/2NP1N2/PPP2PPP/R2Q1RK1 b - - 0 8",
    ATTACK,
]


def test_only_the_aggressive_style_uses_attack_features():
    assert set(STYLES["aggressive"]["attack_weights"]) == set(ATTACK_FEATURES)
    for style, entry in STYLES.items():
        if style != "aggressive":
            assert "attack_weights" not in entry


@pytest.mark.parametrize("style", [s for s in STYLES if s not in ("aggressive", "positional")])
@pytest.mark.parametrize("fen", MIDDLEGAMES)
def test_other_styles_are_scored_from_the_base_features_alone(style, fen):
    board = chess.Board(fen)
    values = features(board)
    expected = sum(STYLES[style]["weights"][name] * values[name] for name in FEATURES)
    assert evaluate(board, style) == int(expected if board.turn == chess.WHITE else -expected)


def test_attack_features_are_level_at_the_start_and_flip_with_the_colours():
    assert attack_features(chess.Board()) == dict.fromkeys(ATTACK_FEATURES, 0)
    for fen in MIDDLEGAMES:
        board = chess.Board(fen)
        mirrored = attack_features(board.mirror())
        for name, value in attack_features(board).items():
            assert mirrored[name] == pytest.approx(-value)
        assert evaluate(board.mirror(), "aggressive") == evaluate(board, "aggressive")


def test_king_danger_grows_faster_than_the_number_of_attackers():
    queen_only = chess.Board("6k1/5ppp/8/8/6Q1/8/5PPP/6K1 w - - 0 1")
    with_knight = chess.Board("6k1/5ppp/8/5N2/6Q1/8/5PPP/6K1 w - - 0 1")
    with_rook_too = chess.Board("6k1/5ppp/8/5N2/6Q1/7R/5PPP/6K1 w - - 0 1")
    # Add heavy pieces for Black far from the action so these count as middlegames.
    for board in (queen_only, with_knight, with_rook_too):
        board.set_piece_at(chess.A8, chess.Piece(chess.ROOK, chess.BLACK))
        board.set_piece_at(chess.B8, chess.Piece(chess.ROOK, chess.BLACK))
        board.set_piece_at(chess.A7, chess.Piece(chess.QUEEN, chess.BLACK))
    one, two, three = (attack_features(b)["king_danger"] for b in (queen_only, with_knight, with_rook_too))
    assert 0 < one < two < three
    assert three - two > two - one


def test_open_files_in_front_of_the_king_count_as_lines_of_attack():
    closed = chess.Board("r2q1rk1/ppp2ppp/8/8/8/8/PPP2PPP/R2Q1RK1 w - - 0 1")
    opened = chess.Board("r2q1rk1/ppp2pp1/8/8/8/8/PPP2PP1/R2Q1RK1 w - - 0 1")
    rook_on_it = chess.Board("r2q1rk1/ppp2pp1/8/8/8/8/PPP2PP1/3Q1K1R w - - 0 1")
    assert attack_features(closed)["king_lines"] == 0
    assert attack_features(opened)["king_lines"] == 0  # the same hole on both sides
    assert attack_features(rook_on_it)["king_lines"] > 0


def test_pawn_storm_needs_kings_on_opposite_wings():
    opposite = chess.Board("r2q1rk1/ppp2ppp/8/6P1/7P/8/PPP5/2KR3Q w - - 0 1")
    same_side = chess.Board("r2q1rk1/ppp2ppp/8/6P1/7P/8/PPP5/3R2KQ w - - 0 1")
    assert attack_features(opposite)["pawn_storm"] > 0
    assert attack_features(same_side)["pawn_storm"] == 0


def test_undeveloped_minor_pieces_cost_time():
    board = chess.Board("r1bqkb1r/pppppppp/2n2n2/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert attack_features(board)["development"] < 0


def test_attack_features_switch_off_in_the_endgame_except_mobility():
    board = chess.Board("6k1/5ppp/8/8/8/5N2/5PPP/3R2K1 w - - 0 1")
    values = attack_features(board)
    assert values["mobility"] > 0
    assert all(values[name] == 0 for name in ATTACK_FEATURES if name != "mobility")


def test_aggressive_likes_an_attack_more_than_balanced_does():
    attack, quiet = chess.Board(ATTACK), chess.Board(QUIET)
    gain_aggressive = evaluate(attack, "aggressive") - evaluate(quiet, "aggressive")
    gain_balanced = evaluate(attack, "balanced") - evaluate(quiet, "balanced")
    assert gain_aggressive > gain_balanced > 0
    weights = STYLES["aggressive"]["attack_weights"]
    assert attack_score(attack, weights) > attack_score(quiet, weights)


def test_style_stats_counts_material_and_king_attackers():
    board = chess.Board(ATTACK)
    assert style_stats.material(board, chess.WHITE) == 9 - 5 - 3 + 3 + 3  # queen and minors for a rook and knight
    assert style_stats.material(board, chess.BLACK) == -style_stats.material(board, chess.WHITE)
    assert style_stats.king_attackers(board, chess.WHITE) == 2  # queen on g7, bishop on h7
    assert style_stats.king_attackers(board, chess.BLACK) == 0


def test_style_stats_plays_a_game_and_summarises_a_match():
    game = style_stats.play_game("aggressive", "balanced", "beginner", seed=1, opening_seed=1, max_plies=30)
    assert game["result"] in (0.0, 0.5, 1.0) and 4 < game["plies"] <= 30
    assert game["white"]["samples"] == game["black"]["samples"] > 0

    side = {"samples": 10, "sacrifices": 1, "checks": 2, "king_attackers": 5.0, "pawn_structure": -20.0, "king_shield": 100.0}
    games = [
        {"score": 1.0, "plies": 60, "mate": True, "first": side, "second": side},
        {"score": 0.5, "plies": 80, "mate": False, "first": side, "second": side},
        {"score": 0.5, "plies": 100, "mate": False, "first": side, "second": side},
        {"score": 0.0, "plies": 80, "mate": False, "first": side, "second": side},
    ]
    summary = style_stats.summarise(games)
    assert (summary["wins"], summary["draws"], summary["losses"]) == (1, 2, 1)
    assert summary["score"] == 0.5 and summary["elo"] == pytest.approx(0)
    assert summary["score_low"] < 0.5 < summary["score_high"]
    assert summary["plies"] == 80 and summary["decisive"] == 0.5
    assert summary["first"]["king_attackers"] == 0.5 and summary["first"]["sacrifices_per_game"] == 1
    assert summary["first"]["mate_share_of_wins"] == 1.0 and summary["second"]["mate_share_of_wins"] == 0.0
    assert "aggressive vs balanced at medium" in style_stats.report("aggressive", "balanced", "medium", summary)


def test_remembered_scores_match_fresh_ones_and_the_memory_is_bounded(monkeypatch):
    from app import evaluation

    evaluation.clear_attack_cache()
    boards = [chess.Board(fen) for fen in MIDDLEGAMES]
    fresh = [evaluate(board, "aggressive") for board in boards]
    assert len(evaluation._ATTACK_CACHE) == len(boards)
    assert [evaluate(board, "aggressive") for board in boards] == fresh
    # The side to move is part of the position: the same pieces score the opposite way.
    board = chess.Board(QUIET)
    other = chess.Board(QUIET.replace(" w ", " b "))
    assert evaluate(other, "aggressive") == -evaluate(board, "aggressive")

    monkeypatch.setattr(evaluation, "_ATTACK_CACHE_SIZE", 2)
    evaluation.clear_attack_cache()
    for board in boards:
        evaluate(board, "aggressive")
    assert len(evaluation._ATTACK_CACHE) <= 2
    evaluate(chess.Board(), "balanced")
    assert all(style == "aggressive" for style, _ in evaluation._ATTACK_CACHE)
