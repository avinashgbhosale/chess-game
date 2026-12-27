"""Game state, rules and the in-memory store behind the API."""
from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field

import chess

from .engine import DEFAULT_LEVEL, LEVELS, choose_move
from .evaluation import DEFAULT_STYLE, STYLES

MODES = ("pvp", "pvc")
MAX_GAMES = 500


class GameError(Exception):
    """A request the rules or the game state do not allow."""


@dataclass
class Game:
    id: str
    mode: str
    level: str | None = None
    style: str | None = None
    human_color: chess.Color = chess.WHITE
    board: chess.Board = field(default_factory=chess.Board)
    resigned: chess.Color | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def computer_color(self) -> chess.Color | None:
        return None if self.mode == "pvp" else not self.human_color

    def is_over(self) -> bool:
        return self.resigned is not None or self.board.outcome(claim_draw=True) is not None

    def computers_turn(self) -> bool:
        return self.mode == "pvc" and not self.is_over() and self.board.turn == self.computer_color

    def move(self, from_square: str, to_square: str, promotion: str | None = None) -> None:
        if self.is_over():
            raise GameError("The game is over.")
        if self.computers_turn():
            raise GameError("It is the computer's turn.")
        try:
            move = chess.Move(
                chess.parse_square(from_square),
                chess.parse_square(to_square),
                chess.Piece.from_symbol(promotion).piece_type if promotion else None,
            )
        except ValueError as exc:
            raise GameError("That is not a valid move.") from exc
        if move not in self.board.legal_moves:
            if not promotion and chess.Move(move.from_square, move.to_square, chess.QUEEN) in self.board.legal_moves:
                raise GameError("Choose a piece to promote to.")
            raise GameError("That move is not legal.")
        self.board.push(move)

    def computer_move(self) -> None:
        if not self.computers_turn():
            raise GameError("It is not the computer's turn.")
        self.board.push(choose_move(self.board, self.level or DEFAULT_LEVEL, self.style or DEFAULT_STYLE))

    def undo(self) -> None:
        if not self.board.move_stack:
            raise GameError("There is nothing to undo.")
        self.resigned = None
        self.board.pop()
        # Against the computer, go back to the human's own previous turn.
        if self.mode == "pvc" and self.board.turn != self.human_color and self.board.move_stack:
            self.board.pop()

    def resign(self, color: chess.Color | None = None) -> None:
        if self.is_over():
            raise GameError("The game is over.")
        if self.mode == "pvc":
            color = self.human_color
        elif color is None:
            color = self.board.turn
        self.resigned = color

    def _result(self) -> dict:
        if self.resigned is not None:
            return {"status": "resigned", "winner": _name(not self.resigned)}
        outcome = self.board.outcome(claim_draw=True)
        if outcome is None:
            return {"status": "in_progress", "winner": None}
        status = {
            chess.Termination.CHECKMATE: "checkmate",
            chess.Termination.STALEMATE: "stalemate",
            chess.Termination.INSUFFICIENT_MATERIAL: "insufficient_material",
            chess.Termination.THREEFOLD_REPETITION: "threefold_repetition",
            chess.Termination.FIVEFOLD_REPETITION: "threefold_repetition",
            chess.Termination.FIFTY_MOVES: "fifty_moves",
            chess.Termination.SEVENTYFIVE_MOVES: "fifty_moves",
        }.get(outcome.termination, "draw")
        return {"status": status, "winner": None if outcome.winner is None else _name(outcome.winner)}

    def to_dict(self) -> dict:
        board = self.board
        over = self.is_over()
        legal: dict[str, list[dict]] = {}
        if not over:
            seen = set()
            for move in board.legal_moves:
                pair = (move.from_square, move.to_square)
                if pair in seen:
                    continue
                seen.add(pair)
                legal.setdefault(chess.square_name(move.from_square), []).append(
                    {
                        "to": chess.square_name(move.to_square),
                        "promotion": move.promotion is not None,
                        "capture": board.is_capture(move),
                    }
                )

        replay = chess.Board()
        history, captured = [], {"white": [], "black": []}
        for move in board.move_stack:
            if replay.is_capture(move):
                taken = chess.PAWN if replay.is_en_passant(move) else replay.piece_type_at(move.to_square)
                # Listed under the side that made the capture.
                captured[_name(replay.turn)].append(chess.piece_symbol(taken))
            history.append(replay.san(move))
            replay.push(move)

        last = board.peek() if board.move_stack else None
        king = board.king(board.turn)
        return {
            "id": self.id,
            "mode": self.mode,
            "level": self.level,
            "style": self.style,
            "human_color": _name(self.human_color) if self.mode == "pvc" else None,
            "fen": board.fen(),
            "pieces": {chess.square_name(sq): piece.symbol() for sq, piece in board.piece_map().items()},
            "turn": _name(board.turn),
            "in_check": board.is_check(),
            "check_square": chess.square_name(king) if board.is_check() and king is not None else None,
            "legal_moves": legal,
            "history": history,
            "captured": captured,
            "last_move": {"from": chess.square_name(last.from_square), "to": chess.square_name(last.to_square)} if last else None,
            "computers_turn": self.computers_turn(),
            "can_undo": bool(board.move_stack),
            **self._result(),
        }


def _name(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


class GameStore:
    def __init__(self) -> None:
        self._games: dict[str, Game] = {}
        self._lock = threading.Lock()

    def create(self, mode: str, level: str | None = None, style: str | None = None, human_color: str = "white") -> Game:
        if mode not in MODES:
            raise GameError("Unknown game mode.")
        if human_color not in ("white", "black"):
            raise GameError("Unknown colour.")
        if mode == "pvc":
            level = level or DEFAULT_LEVEL
            style = style or DEFAULT_STYLE
            if level not in LEVELS:
                raise GameError("Unknown difficulty level.")
            if style not in STYLES:
                raise GameError("Unknown playing style.")
        else:
            level = style = None
        game = Game(id=uuid.uuid4().hex, mode=mode, level=level, style=style, human_color=human_color == "white")
        with self._lock:
            while len(self._games) >= MAX_GAMES:
                self._games.pop(next(iter(self._games)))
            self._games[game.id] = game
        return game

    def get(self, game_id: str) -> Game | None:
        with self._lock:
            return self._games.get(game_id)
