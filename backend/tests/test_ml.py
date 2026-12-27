import json
import random

import chess
import pytest

from app import engine
from app.engine import choose_move
from app.ml import model
from app.ml.features import INDEX, MAX_PHASE, N_FEATURES, extract, phase, prior_weights
from app.ml.model import DEFAULT_WEIGHTS, LearnedEvaluator, learned_evaluator, load_evaluator
from tools import arena


def random_positions(count, seed=0):
    rng = random.Random(seed)
    board = chess.Board()
    while count:
        if board.is_game_over() or board.ply() > 120:
            board = chess.Board()
        board.push(rng.choice(list(board.legal_moves)))
        count -= 1
        yield board


@pytest.fixture
def fresh_cache():
    learned_evaluator.cache_clear()
    yield
    learned_evaluator.cache_clear()


def test_fast_evaluator_matches_the_reference_features():
    rng = random.Random(1)
    middle, end = ([w + rng.uniform(-20, 20) for w in part] for part in prior_weights())
    evaluator = LearnedEvaluator(middle, end)
    for board in random_positions(400):
        x, p = extract(board), phase(board)
        white = (
            sum(a * w for a, w in zip(x, middle)) * p + sum(a * w for a, w in zip(x, end)) * (MAX_PHASE - p)
        ) / MAX_PHASE
        expected = white if board.turn == chess.WHITE else -white
        assert abs(evaluator(board) - expected) <= 1, board.fen()


def test_features_are_symmetric_between_the_colours():
    for board in random_positions(100, seed=2):
        mirrored = board.mirror()
        assert extract(mirrored) == [-v for v in extract(board)], board.fen()
    start = extract(chess.Board())
    assert [i for i, v in enumerate(start) if v] == [INDEX["tempo"]]


def test_shipped_weights_load_and_prefer_extra_material():
    evaluator = load_evaluator(DEFAULT_WEIGHTS)
    assert len(evaluator.middle) == len(evaluator.end) == N_FEATURES
    assert abs(evaluator(chess.Board())) < 60
    up_a_queen = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert evaluator(up_a_queen) > 500
    up_a_queen.turn = chess.BLACK
    assert evaluator(up_a_queen) < -500


def test_learned_style_uses_the_model(fresh_cache, monkeypatch):
    calls = []
    real = learned_evaluator()
    assert real is not None
    monkeypatch.setattr(engine, "learned_evaluator", lambda: lambda board: calls.append(1) or real(board))
    board = chess.Board()
    assert choose_move(board, "medium", "learned", random.Random(0)) in board.legal_moves
    assert calls


@pytest.mark.parametrize("content", [None, "not json", json.dumps({"format": "other"}), json.dumps({"format": model.FORMAT, "middle": [1], "end": [1]})])
def test_missing_or_broken_weights_fall_back_to_the_hand_written_evaluation(content, tmp_path, monkeypatch, fresh_cache):
    path = tmp_path / "weights.json"
    if content is not None:
        path.write_text(content)
    monkeypatch.setenv(model.WEIGHTS_ENV, str(path))
    assert learned_evaluator() is None
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    assert choose_move(board, "medium", "learned", random.Random(0)) == chess.Move.from_uci("a1a8")


@pytest.mark.parametrize("level", ["medium", "hard"])
def test_learned_evaluator_finds_mate_in_one_and_wins_material(level):
    evaluator = load_evaluator()
    mate = chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1")
    assert choose_move(mate, level, rng=random.Random(0), evaluator=evaluator) == chess.Move.from_uci("a1a8")
    hanging = chess.Board("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1")
    assert choose_move(hanging, level, rng=random.Random(0), evaluator=evaluator) == chess.Move.from_uci("d1d5")


def test_arena_plays_evaluators_and_styles():
    evaluator = load_evaluator()
    outcomes = arena.results(evaluator, "balanced", "easy", games=2, seed=3)
    assert len(outcomes) == 2 and all(r in (0.0, 0.5, 1.0) for r in outcomes)
    assert arena.match(evaluator, evaluator, "easy", games=1, seed=3) in (0.0, 0.5, 1.0)
    assert arena.player("balanced") == "balanced"
    assert isinstance(arena.player(str(DEFAULT_WEIGHTS)), LearnedEvaluator)


def test_training_is_reproducible_and_improves_on_its_labels(tmp_path):
    np = pytest.importorskip("numpy")
    from training.selfplay import featurize, play
    from training.train import fit, fit_scale, save

    assert play(7, 1, 0.1) == play(7, 1, 0.1)

    fens, scores, results = [], [], []
    for seed in range(12):
        game_fens, game_scores, quiet, result = play(seed, 1, 0.2)
        fens += [f for f, q in zip(game_fens, quiet) if q]
        scores += [s for s, q in zip(game_scores, quiet) if q]
        results += [result] * sum(quiet)
    x, phases = featurize(fens)
    data = {
        "x": x,
        "phase": phases,
        "score": np.array(scores, dtype=np.int16),
        "result": np.array(results, dtype=np.float32),
        "game": np.zeros(len(fens), dtype=np.int32),
    }
    data["game"][:] = np.arange(len(data["game"]))  # spread the hold-out over the few games
    assert data["x"].shape[1] == N_FEATURES
    scale = fit_scale(data["score"], data["result"])
    middle, end, metrics = fit(data, scale, mix=1.0, l2=1e-10, steps=5, log=lambda *_: None)
    assert metrics["valid_loss"] <= metrics["prior_valid_loss"]

    path = tmp_path / "weights.json"
    save(path, middle, end, {"seed": 0})
    assert abs(load_evaluator(path)(chess.Board()) - LearnedEvaluator(middle, end)(chess.Board())) <= 2
