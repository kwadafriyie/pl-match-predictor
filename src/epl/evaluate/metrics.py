"""Scores for home/draw/away probability forecasts, and bookmaker odds as
probabilities.

`probs` is an (n, 3) array with columns in the order home, draw, away.
`outcomes` holds the actual results as "H", "D" or "A". Every score is the
mean over matches, and lower is better.
"""

import numpy as np

OUTCOME_ORDER = ["H", "D", "A"]


def _check(probs, outcomes) -> tuple[np.ndarray, np.ndarray]:
    """Return probs as an (n, 3) float array and outcomes as one-hot (n, 3)."""
    probs = np.asarray(probs, dtype=float)
    outcomes = np.asarray(outcomes)
    if probs.ndim != 2 or probs.shape[1] != 3:
        raise ValueError(f"probs must have shape (n, 3), got {probs.shape}")
    if len(probs) != len(outcomes) or len(probs) == 0:
        raise ValueError("probs and outcomes must have the same, non-zero length")
    unknown = set(outcomes) - set(OUTCOME_ORDER)
    if unknown:
        raise ValueError(f"outcomes must be H, D or A, got {sorted(unknown)}")
    one_hot = (outcomes[:, None] == np.array(OUTCOME_ORDER)).astype(float)
    return probs, one_hot


def rps(probs, outcomes) -> float:
    """Ranked Probability Score, with outcomes ordered home > draw > away.

    Per match: sum over the first two cumulative steps of
    (cumulative forecast - cumulative outcome)^2, divided by 2 (number of
    outcomes - 1). So it runs from 0 (certain and right) to 1 (certain and
    wrong at the far end, e.g. 100% home when the away team won). Unlike
    log loss and Brier, predicting a draw when the away team won costs less
    than predicting a home win.
    """
    probs, one_hot = _check(probs, outcomes)
    cum_diff = np.cumsum(probs, axis=1)[:, :2] - np.cumsum(one_hot, axis=1)[:, :2]
    return float(np.mean(np.sum(cum_diff**2, axis=1) / 2))


def log_loss(probs, outcomes) -> float:
    """Mean of -ln(probability given to the actual result), natural log.

    No clipping: a probability of 0 for what happened gives infinity.
    """
    probs, one_hot = _check(probs, outcomes)
    with np.errstate(divide="ignore"):
        return float(np.mean(-np.log(np.sum(probs * one_hot, axis=1))))


def brier(probs, outcomes) -> float:
    """Multiclass Brier score: per match, the sum over home, draw and away of
    (forecast - outcome)^2, where outcome is 1 for what happened and 0
    otherwise. Summed over the three outcomes, not averaged, so it runs from
    0 to 2.
    """
    probs, one_hot = _check(probs, outcomes)
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def odds_to_probs(home, draw, away) -> np.ndarray:
    """Turn decimal odds into probabilities with the bookmaker margin removed.

    Implied probability is 1 / odds. These add up to more than 1 (the margin),
    so each is divided by their sum (proportional normalisation). Takes
    scalars or arrays; returns an (n, 3) array in the order home, draw, away.
    Missing odds give NaN for that match.
    """
    odds = np.column_stack([np.atleast_1d(np.asarray(x, dtype=float)) for x in (home, draw, away)])
    implied = 1.0 / odds
    return implied / implied.sum(axis=1, keepdims=True)
