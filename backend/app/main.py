"""HTTP API for the chess game. Also serves the built frontend when it is present."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .engine import DEFAULT_LEVEL, LEVELS
from .evaluation import DEFAULT_STYLE, STYLES
from .game import Game, GameError, GameStore

app = FastAPI(title="Chess")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)
store = GameStore()


class NewGame(BaseModel):
    mode: Literal["pvp", "pvc"]
    level: str | None = None
    style: str | None = None
    human_color: Literal["white", "black"] = "white"


class MoveRequest(BaseModel):
    from_square: str
    to_square: str
    promotion: Literal["q", "r", "b", "n"] | None = None


def _game(game_id: str) -> Game:
    game = store.get(game_id)
    if game is None:
        raise HTTPException(404, "Game not found. Start a new game.")
    return game


def _apply(game: Game, action) -> dict:
    with game.lock:
        try:
            action()
        except GameError as exc:
            raise HTTPException(400, str(exc)) from exc
        return game.to_dict()


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/options")
def options() -> dict:
    return {
        "levels": [{"key": l.key, "label": l.label, "description": l.description} for l in LEVELS.values()],
        "styles": [{"key": key, "label": s["label"], "description": s["description"]} for key, s in STYLES.items()],
        "default_level": DEFAULT_LEVEL,
        "default_style": DEFAULT_STYLE,
    }


@app.post("/api/games", status_code=201)
def create_game(body: NewGame) -> dict:
    try:
        game = store.create(body.mode, body.level, body.style, body.human_color)
    except GameError as exc:
        raise HTTPException(400, str(exc)) from exc
    return game.to_dict()


@app.get("/api/games/{game_id}")
def get_game(game_id: str) -> dict:
    game = _game(game_id)
    with game.lock:
        return game.to_dict()


@app.post("/api/games/{game_id}/move")
def make_move(game_id: str, body: MoveRequest) -> dict:
    game = _game(game_id)
    return _apply(game, lambda: game.move(body.from_square, body.to_square, body.promotion))


@app.post("/api/games/{game_id}/computer-move")
def computer_move(game_id: str) -> dict:
    game = _game(game_id)
    return _apply(game, game.computer_move)


@app.post("/api/games/{game_id}/undo")
def undo(game_id: str) -> dict:
    game = _game(game_id)
    return _apply(game, game.undo)


@app.post("/api/games/{game_id}/resign")
def resign(game_id: str) -> dict:
    game = _game(game_id)
    return _apply(game, game.resign)


STATIC_DIR = Path(os.environ.get("STATIC_DIR", Path(__file__).resolve().parents[2] / "frontend" / "dist"))
if (STATIC_DIR / "index.html").is_file():
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str) -> FileResponse:
        target = (STATIC_DIR / path).resolve()
        if path and target.is_file() and STATIC_DIR.resolve() in target.parents:
            return FileResponse(target)
        return FileResponse(STATIC_DIR / "index.html")
