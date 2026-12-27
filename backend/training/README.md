# Learned evaluation

The "learned" playing style scores positions with a model trained in this repository from
the engine's own games. No pretrained weights, external engine or hosted model is involved.

## Model

A tapered linear model: 411 features, each with a middlegame and an endgame weight that are
blended by the material left on the board (`app/ml/features.py`).

- 384 piece-square counts (6 piece types x 64 squares), which also carry material.
- Pawn structure: doubled, isolated and passed pawns by rank.
- Bishop pair, rooks on open and half-open files, pawn shield, attacks near the enemy king.
- Mobility of knights, bishops, rooks and queens, ignoring squares covered by enemy pawns.
- Pieces that can be won (attacked by something cheaper, or attacked and undefended), counted
  separately for the side to move and the side that waits.

Inference is plain Python over python-chess bitboards (`app/ml/model.py`), with no numpy.
It takes about 23 microseconds per position against about 80 for the hand-written evaluation.

## Training

    cd backend
    pip install -r requirements-train.txt
    python -m training.train

This plays 3000 self-play games (seed 0) with the hand-written "balanced" evaluation at a
fixed depth of 2, with a 5% chance of a random move. Every quiet position is labelled with
the score of the depth-2 search made there. The weights start from the hand-written tables
and are fitted by Gauss-Newton steps to those scores, on a win-probability scale. The result
is written to `app/ml/weights.json` (about 5 kB). Self-play takes about 75 minutes on 8
cores and is cached in `training/data/`; the fit takes about a minute.

A static evaluation that predicts what a 2-ply search would find sees a little further than
the search it is used in, which is where the gain in play comes from.

## Measurements

Fit, on the 10% of games held out (201,275 quiet positions in total):

| Evaluation | Error against the depth-2 score (win-probability MSE) |
| --- | --- |
| Hand-written tables | 0.00265 |
| Learned | 0.00179 |

Play against the hand-written "balanced" style at the same level, colours alternating,
openings of 4 random plies shared by each pair of games, 7 games at a time on 8 cores:

    python -m tools.arena --white learned --black balanced --level medium --games 200 --seed 1 --workers 7

| Level | Games | Won | Drawn | Lost | Score |
| --- | --- | --- | --- | --- | --- |
| Medium | 200 | 142 | 30 | 28 | 157/200 (78.5%) |
| Hard | 200 | 125 | 22 | 53 | 136/200 (68%) |

Choices that were tried and measured on the way (100 or 60 games, seed 0):

| Variant | Medium | Hard |
| --- | --- | --- |
| Shipped: all features, search-score labels | 73.5/100 | 68/100 |
| 70% search score + 30% game result as the label | 54/100 | not played |
| First version: no "can be won" features, half game-result labels, weights held close to the hand-written tables | 30.5/60 | 36.5/60 |

As White it scored 82.5/100 at medium and 70/100 at hard; as Black 74.5/100 and 66/100.
The easy, beginner and expert levels were not measured.
