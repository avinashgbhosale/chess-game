# Chess

A chess game with a Python backend and a React + MUI interface.

- **Two players** take turns on the same screen.
- **Against the computer** you pick the difficulty (Beginner, Easy, Medium, Hard, Expert), the computer's playing style (Balanced, Aggressive, Positional, Defensive, or Learned, which uses an evaluation trained from the engine's own games; see `backend/training/README.md`) and your colour before the game starts.
- All the rules are enforced: castling, en passant, promotion, check, checkmate, stalemate and the draw rules.
- Legal moves are shown when you pick up a piece. You can click or drag, undo, resign and flip the board. A game survives a page reload.

The computer opponent is a classical chess engine written in Python (alpha-beta search with a hand-written evaluation). It runs inside the backend and needs no external service.

## Run with Docker

```bash
docker compose up --build
```

Open <http://localhost:8000>.

To use another port:

```bash
PORT=9000 docker compose up --build
```

Without Compose:

```bash
docker build -t chess-game .
docker run --rm -p 8000:8000 chess-game
```

## Run locally

You need Python 3.10+ and Node.js 20+.

### One server (same as Docker)

```bash
# 1. Build the interface
cd frontend
npm install
npm run build
cd ..

# 2. Start the backend, which also serves the built interface
cd backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Open <http://localhost:8000>.

### Development (auto-reload)

Terminal 1, the backend:

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000
```

Terminal 2, the interface:

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. Requests to `/api` are forwarded to the backend on port 8000.

## Tests

```bash
cd backend
pytest
```

## Layout

```
backend/
  app/main.py         HTTP API (FastAPI)
  app/game.py         game state and rules (python-chess)
  app/engine.py       move search and difficulty levels
  app/evaluation.py   position evaluation and playing styles
  tools/arena.py      plays the styles against each other
  tests/
frontend/
  src/App.jsx         page, game controls, move list
  src/Board.jsx       the board
  src/SetupDialog.jsx new-game options
Dockerfile            builds the interface and serves it from the backend
docker-compose.yml
```

Engine strength can be compared from the command line:

```bash
cd backend
python -m tools.arena --white aggressive --black balanced --level medium --games 20
```

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/options` | Difficulty levels and playing styles |
| POST | `/api/games` | Start a game: `{"mode": "pvp"}` or `{"mode": "pvc", "level": "medium", "style": "balanced", "human_color": "white"}` |
| GET | `/api/games/{id}` | Current state |
| POST | `/api/games/{id}/move` | `{"from_square": "e2", "to_square": "e4", "promotion": null}` |
| POST | `/api/games/{id}/computer-move` | Let the computer play its turn |
| POST | `/api/games/{id}/undo` | Take back the last move (both moves against the computer) |
| POST | `/api/games/{id}/resign` | Resign |

Games are kept in memory, so they are lost when the backend restarts.
