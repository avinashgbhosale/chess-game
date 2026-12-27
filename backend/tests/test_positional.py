import random

import chess
import pytest

from app.evaluation import FEATURES, STYLES, evaluate, features
from app.positional import POSITIONAL_FEATURES, pawn_islands, positional_features
from tools.style_report import play_pair, summarize


def only(fen, name):
    return positional_features(chess.Board(fen))[name]


def test_other_styles_do_not_use_the_positional_terms():
    assert set(STYLES["positional"]["positional_weights"]) == set(POSITIONAL_FEATURES)
    board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8")
    values = features(board)
    for style in ("balanced", "aggressive", "defensive"):
        assert "positional_weights" not in STYLES[style]
        weights = STYLES[style]["weights"]
        assert evaluate(board, style) == int(sum(weights[name] * values[name] for name in FEATURES))


def test_positional_evaluation_is_the_same_for_both_colours():
    rng = random.Random(3)
    for _ in range(20):
        board = chess.Board()
        for _ in range(60):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
            mirrored = board.mirror()
            assert evaluate(board, "positional") == evaluate(mirrored, "positional"), board.fen()
            flipped = positional_features(mirrored)
            assert all(value == -flipped[name] for name, value in positional_features(board).items())


def test_knight_outpost_needs_a_square_no_enemy_pawn_can_attack():
    supported = only("4k3/8/8/3N4/4P3/8/8/4K3 w - - 0 1", "outposts")
    unsupported = only("4k3/8/8/3N4/8/8/8/4K3 w - - 0 1", "outposts")
    assert supported > unsupported > 0
    assert only("4k3/2p5/8/3N4/4P3/8/8/4K3 w - - 0 1", "outposts") == 0
    assert only("4k3/8/8/8/8/3N4/8/4K3 w - - 0 1", "outposts") == 0


def test_backward_pawn_is_penalised():
    # White's d3 pawn cannot advance past c5 and has no neighbour to support it; Black's
    # pawns support each other.
    assert only("4k3/8/1p6/2p5/8/3P4/8/4K3 w - - 0 1", "backward_pawns") < 0
    assert only("4k3/8/8/2p5/8/3PP3/8/4K3 w - - 0 1", "backward_pawns") > 0


def test_pawn_islands_and_connected_pawns():
    assert pawn_islands(chess.Board("4k3/8/8/8/8/8/P1PP2PP/4K3 w - - 0 1").pawns) == 3
    assert pawn_islands(0) == 0
    together = "4k3/8/8/8/8/8/PPPP4/4K3 w - - 0 1"
    scattered = "4k3/8/8/8/8/8/P1P1P1P1/4K3 w - - 0 1"
    assert only(together, "pawn_islands") > only(scattered, "pawn_islands")
    assert only(together, "connected_pawns") > only(scattered, "connected_pawns") == 0


def test_space_counts_only_in_the_middlegame():
    advanced = chess.Board("rnbqkbnr/pppppppp/8/8/2PPPP2/8/PP4PP/RNBQKBNR w KQkq - 0 1")
    assert positional_features(advanced)["space"] > 0
    assert only("4k3/pppppppp/8/8/2PPPP2/8/PP4PP/4K3 w - - 0 1", "space") == 0


def test_bad_bishop_has_its_own_pawns_on_its_colour():
    bad = only("4k3/8/8/8/3P4/4P3/8/2B1K3 w - - 0 1", "bad_bishop")
    good = only("4k3/8/8/8/4P3/3P4/8/2B1K3 w - - 0 1", "bad_bishop")
    assert bad < good == 0


def test_mobility_rewards_freeing_the_worst_piece_most():
    cornered = only("4k3/8/8/8/8/8/8/N3K3 w - - 0 1", "mobility")
    rim = only("4k3/8/8/8/N7/8/8/4K3 w - - 0 1", "mobility")
    centre = only("4k3/8/8/8/3N4/8/8/4K3 w - - 0 1", "mobility")
    assert cornered < rim < centre
    # Two, four and eight squares: each extra square is worth less the more there are.
    assert (rim - cornered) / 2 > (centre - rim) / 4
    # Squares covered by an enemy pawn do not count.
    assert only("4k3/8/2p5/8/3N4/8/8/4K3 w - - 0 1", "mobility") < centre


def test_blockading_a_passed_pawn_and_rook_on_the_seventh():
    assert only("4k3/8/8/8/3p4/3N4/8/4K3 w - - 0 1", "blockade") > 0
    assert only("4k3/8/8/8/3p4/3N4/4P3/4K3 w - - 0 1", "blockade") == 0
    assert only("4k3/R7/8/8/8/8/8/4K3 w - - 0 1", "rook_seventh") > 0
    assert only("8/R7/4k3/8/8/8/8/4K3 w - - 0 1", "rook_seventh") == 0


def test_positional_style_prefers_the_sound_structure():
    # Same material; White either keeps a pawn chain or has doubled, isolated pawns.
    healthy = chess.Board("r3k2r/ppp2ppp/8/8/8/2P1P3/PP3PPP/R3K2R w KQkq - 0 1")
    damaged = chess.Board("r3k2r/ppp2ppp/8/8/8/2P1P3/P1P2P1P/R3K2R w KQkq - 0 1")
    gap = evaluate(healthy, "positional") - evaluate(damaged, "positional")
    assert gap > evaluate(healthy, "balanced") - evaluate(damaged, "balanced") > 0


def test_style_report_plays_a_pair_and_summarises_it():
    pair = play_pair(("positional", "balanced", "easy", 1, 30, ()))
    assert len(pair) == 2 and all(game["plies"] <= 30 for game in pair)
    summary = summarize([pair])
    assert summary["games"] == 2
    assert summary["wins"] + summary["draws"] + summary["losses"] == 2
    assert set(summary["metrics"]) >= {"islands", "outposts", "king_attack"}
