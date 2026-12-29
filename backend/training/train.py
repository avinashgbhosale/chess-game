"""Train the learned evaluation from scratch.

    python -m training.train            # self-play, fit, write app/ml/weights.json

Stages: (1) self-play games with the hand-written evaluation give positions labelled with
the score of a depth-2 search and the game result; (2) a tapered linear model is fitted to
those labels by Gauss-Newton steps. Games are cached under training/data, so re-running
only repeats the fit. Self-play takes about 75 minutes on 8 cores; the fit takes a minute.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import time
from pathlib import Path

import numpy as np

from app.ml.features import FEATURE_NAMES, MAX_PHASE, N_FEATURES, prior_weights
from app.ml.model import DEFAULT_WEIGHTS, FORMAT
from training.selfplay import featurize, play

DATA_DIR = Path(__file__).with_name("data")


def _play(job):
    return play(*job)


def generate(games: int, depth: int, explore: float, seed: int, workers: int) -> dict:
    """Positions of the self-play games, cached on disk."""
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / f"gen0-games{games}-depth{depth}-explore{explore}-seed{seed}.npz"
    if cache.exists():
        print(f"using cached {cache.name}", flush=True)
        return dict(np.load(cache))
    jobs = [(seed * 1_000_003 + g, depth, explore) for g in range(games)]
    parts, started = [], time.time()
    with multiprocessing.Pool(workers) as pool:
        for done, part in enumerate(pool.imap(_play, jobs, chunksize=4), 1):
            parts.append(part)
            if done % 100 == 0 or done == games:
                print(f"self-play: {done}/{games} games, {time.time() - started:.0f}s", flush=True)
    data = {
        "fen": np.array([fen for p in parts for fen in p[0]]),
        "score": np.array([v for p in parts for v in p[1]], dtype=np.int16),
        "quiet": np.array([v for p in parts for v in p[2]], dtype=bool),
        "result": np.array([p[3] for p in parts for _ in p[0]], dtype=np.float32),
        "game": np.array([g for g, p in enumerate(parts) for _ in p[0]], dtype=np.int32),
    }
    np.savez_compressed(cache, **data)
    return data


def with_features(data: dict, workers: int) -> dict:
    """Keep the quiet positions and add the model inputs for them."""
    keep = data["quiet"]
    fens = data["fen"][keep].tolist()
    chunks = [fens[i:i + 2000] for i in range(0, len(fens), 2000)]
    with multiprocessing.Pool(workers) as pool:
        parts = pool.map(featurize, chunks)
    out = {key: data[key][keep] for key in ("score", "result", "game")}
    out["x"] = np.concatenate([p[0] for p in parts])
    out["phase"] = np.concatenate([p[1] for p in parts])
    return out


def _sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


def fit_scale(score: np.ndarray, result: np.ndarray) -> float:
    """Centipawns per logit that makes search scores predict results best."""
    known = ~np.isnan(result)
    candidates = np.arange(100, 801, 10)
    errors = [np.mean((_sigmoid(score[known] / k) - result[known]) ** 2) for k in candidates]
    return float(candidates[int(np.argmin(errors))])


def fit(data: dict, scale: float, mix: float, l2: float, steps: int, log=print):
    """Fit middlegame and endgame weights by damped Gauss-Newton steps. Returns (middle, end, metrics).

    The loss is the squared error between sigmoid(prediction / scale) and the target win
    probability, plus `l2` times the squared distance from the hand-written tables.
    """
    mid_share = (data["phase"].astype(np.float32) / MAX_PHASE)[:, None]
    x = data["x"].astype(np.float32)
    inputs = np.hstack([x * mid_share, x * (1.0 - mid_share)])  # [n, 2F]
    del x
    score, result = data["score"].astype(np.float32), data["result"]
    from_search = _sigmoid(score / scale)
    target = np.where(np.isnan(result), from_search, mix * from_search + (1 - mix) * result).astype(np.float32)

    # Hold out whole games so validation positions are not neighbours of training ones.
    held = data["game"] % 10 == 9
    known = ~np.isnan(result)
    train_in, train_target = inputs[~held], target[~held]
    valid_in, valid_target = inputs[held], target[held]
    n = len(train_in)

    prior = np.concatenate(prior_weights()).astype(np.float64)

    def error(weights, rows_in, rows_target):
        return float(np.mean((_sigmoid(rows_in @ weights.astype(np.float32) / scale) - rows_target) ** 2))

    def objective(weights):
        return error(weights, train_in, train_target) + l2 * float(np.sum((weights - prior) ** 2))

    def result_error(weights):
        rows = held & known
        return error(weights, inputs[rows], result[rows])

    metrics = {
        "prior_valid_loss": error(prior, valid_in, valid_target),
        "prior_valid_result_error": result_error(prior),
    }
    w, damping = prior.copy(), 1e-8
    current = objective(w)
    for step in range(1, steps + 1):
        p = _sigmoid(train_in @ w.astype(np.float32) / scale)
        slope = p * (1 - p) / scale
        jac = train_in * slope[:, None]
        gradient = (2.0 / n) * (jac.T @ (p - train_target)).astype(np.float64) + 2 * l2 * (w - prior)
        hessian = (2.0 / n) * (jac.T @ jac).astype(np.float64) + 2 * l2 * np.eye(len(w))
        del jac
        while True:
            candidate = w - np.linalg.solve(hessian + damping * np.eye(len(w)), gradient)
            value = objective(candidate)
            if value < current or damping > 1e3:
                break
            damping *= 10
        improved = current - value
        if value < current:
            w, current, damping = candidate, value, max(damping / 10, 1e-12)
        log(f"step {step}: train {current:.6f} valid {error(w, valid_in, valid_target):.6f}")
        if improved < 1e-9:
            break
    metrics.update(
        valid_loss=error(w, valid_in, valid_target),
        valid_result_error=result_error(w),
        positions=int(len(inputs)),
        train_positions=int(n),
    )
    half = len(w) // 2
    return w[:half].tolist(), w[half:].tolist(), metrics


def save(path: Path, middle, end, meta: dict) -> None:
    payload = {
        "format": FORMAT,
        "features": N_FEATURES,
        "meta": meta,
        "middle": [round(float(v), 1) for v in middle],
        "end": [round(float(v), 1) for v in end],
    }
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=3000, help="self-play games")
    parser.add_argument("--depth", type=int, default=2, help="search depth of the self-play games")
    parser.add_argument("--explore", type=float, default=0.05, help="chance of a random move")
    parser.add_argument("--mix", type=float, default=1.0, help="weight of the search score against the game result")
    parser.add_argument("--l2", type=float, default=1e-10, help="pull towards the hand-written tables")
    parser.add_argument("--steps", type=int, default=30, help="most Gauss-Newton steps per fit")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out", type=Path, default=DEFAULT_WEIGHTS)
    args = parser.parse_args()

    data = generate(args.games, args.depth, args.explore, args.seed, args.workers)
    data = with_features(data, args.workers)
    scale = fit_scale(data["score"], data["result"])
    middle, end, metrics = fit(data, scale, args.mix, args.l2, args.steps)
    print(f"scale {scale:.0f}, {json.dumps(metrics)}", flush=True)

    meta = {k: v for k, v in vars(args).items() if k not in ("workers", "out")}
    meta.update(scale=scale, **metrics)
    save(args.out, middle, end, meta)
    print(f"wrote {args.out} ({len(FEATURE_NAMES)} features x 2 phases)")


if __name__ == "__main__":
    main()
