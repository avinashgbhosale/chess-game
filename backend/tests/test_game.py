import random
import time

import chess
import pytest
from fastapi.testclient import TestClient

from app.engine import LEVELS, choose_move
from app.evaluation import STYLES, evaluate
from app.main import app

client = TestClient(app)


def new_game(**body):
    response = client.post("/api/games", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def play(game_id, *moves):
    state = None
    for move in moves:
        response = client.post(
            f"/api/games/{game_id}/move",
            json={"from_square": move[:2], "to_square": move[2:4], "promotion": move[4:] or None},
        )
        assert response.status_code == 200, response.text
        state = response.json()
    return state


def test_options_list_levels_and_styles():
    data = client.get("/api/options").json()
    assert [l["key"] for l in data["levels"]] == list(LEVELS)
    assert [s["key"] for s in data["styles"]] == list(STYLES)


def test_two_player_game_alternates_turns_and_rejects_illegal_moves():
    game = new_game(mode="pvp")
    assert game["turn"] == "white" and game["level"] is None and not game["computers_turn"]
    assert {m["to"] for m in game["legal_moves"]["e2"]} == {"e3", "e4"}
    state = play(game["id"], "e2e4")
    assert state["turn"] == "black" and state["history"] == ["e4"]
    assert state["last_move"] == {"from": "e2", "to": "e4"}
    bad = client.post(f"/api/games/{game['id']}/move", json={"from_square": "e7", "to_square": "e4"})
    assert bad.status_code == 400


def test_fools_mate_ends_the_game():
    game = new_game(mode="pvp")
    state = play(game["id"], "f2f3", "e7e5", "g2g4", "d8h4")
    assert state["status"] == "checkmate" and state["winner"] == "black"
    assert state["legal_moves"] == {} and state["check_square"] == "e1"
    assert client.post(f"/api/games/{game['id']}/move", json={"from_square": "a2", "to_square": "a3"}).status_code == 400


def test_promotion_needs_a_piece_and_captures_are_tracked():
    game = new_game(mode="pvp")
    state = play(game["id"], "a2a4", "b7b5", "a4b5", "a7a6", "b5a6", "c8b7", "a6b7", "h7h6")
    assert state["captured"]["white"] == ["p", "p", "b"]
    assert any(m["promotion"] for m in state["legal_moves"]["b7"])
    missing = client.post(f"/api/games/{game['id']}/move", json={"from_square": "b7", "to_square": "a8"})
    assert missing.status_code == 400 and "promote" in missing.json()["detail"]
    state = play(game["id"], "b7a8n")
    assert state["pieces"]["a8"] == "N"


def test_computer_game_plays_and_undo_returns_to_the_human():
    game = new_game(mode="pvc", level="easy", style="aggressive", human_color="white")
    state = play(game["id"], "e2e4")
    assert state["computers_turn"]
    assert client.post(f"/api/games/{game['id']}/move", json={"from_square": "d2", "to_square": "d4"}).status_code == 400
    state = client.post(f"/api/games/{game['id']}/computer-move").json()
    assert len(state["history"]) == 2 and state["turn"] == "white"
    state = client.post(f"/api/games/{game['id']}/undo").json()
    assert state["history"] == [] and state["turn"] == "white"


def test_computer_moves_first_when_human_is_black():
    game = new_game(mode="pvc", level="beginner", human_color="black")
    assert game["computers_turn"]
    state = client.post(f"/api/games/{game['id']}/computer-move").json()
    assert len(state["history"]) == 1 and not state["computers_turn"]


def test_resign_and_unknown_inputs():
    game = new_game(mode="pvc", level="easy", human_color="black")
    state = client.post(f"/api/games/{game['id']}/resign").json()
    assert state["status"] == "resigned" and state["winner"] == "white"
    assert client.post("/api/games", json={"mode": "pvc", "level": "godlike"}).status_code == 400
    assert client.get("/api/games/nope").status_code == 404


@pytest.mark.parametrize("style", list(STYLES))
def test_every_style_scores_the_start_as_level_and_likes_extra_material(style):
    assert evaluate(chess.Board(), style) == 0
    up_a_queen = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    assert evaluate(up_a_queen, style) > 700


@pytest.mark.parametrize("level", ["medium", "hard", "expert"])
def test_stronger_levels_find_mate_in_one_and_win_material(level):
    mate = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert choose_move(mate, level).uci() == "a1a8"
    hanging = chess.Board("rnb1kbnr/pppp1ppp/8/4p1q1/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3")
    assert choose_move(hanging, level).uci() == "c1g5"


@pytest.mark.parametrize("level", list(LEVELS))
def test_every_level_returns_a_legal_move_in_time(level):
    board = chess.Board("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 0 8")
    started = time.monotonic()
    move = choose_move(board, level, rng=random.Random(1))
    assert move in board.legal_moves
    assert time.monotonic() - started < LEVELS[level].seconds + 1.5
