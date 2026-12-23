"""Turn expected goals into match probabilities.

Assumes each team's goals are independent Poisson counts.
"""

import math

import numpy as np
from scipy.stats import poisson


def scoreline_matrix(home_xg: float, away_xg: float, max_goals: int = 10) -> np.ndarray:
    """Probability of every score from 0-0 to max_goals-max_goals.

    Entry [h, a] is P(home scores h) * P(away scores a). Scores above
    max_goals are left out, so the matrix is divided by its sum to make it
    add up to 1.
    """
    for name, xg in (("home_xg", home_xg), ("away_xg", away_xg)):
        if not (math.isfinite(xg) and xg > 0):
            raise ValueError(f"{name} must be a positive number, got {xg}")
    goals = np.arange(max_goals + 1)
    matrix = np.outer(poisson.pmf(goals, home_xg), poisson.pmf(goals, away_xg))
    return matrix / matrix.sum()


def match_probabilities(home_xg: float, away_xg: float) -> dict:
    """Outcome and market probabilities for one fixture, from its scoreline matrix."""
    matrix = scoreline_matrix(home_xg, away_xg)
    home_goals, away_goals = np.indices(matrix.shape)
    best_home, best_away = np.unravel_index(np.argmax(matrix), matrix.shape)
    return {
        "p_home": float(matrix[home_goals > away_goals].sum()),
        "p_draw": float(matrix[home_goals == away_goals].sum()),
        "p_away": float(matrix[home_goals < away_goals].sum()),
        "p_over_2_5": float(matrix[home_goals + away_goals >= 3].sum()),
        "p_btts": float(matrix[(home_goals >= 1) & (away_goals >= 1)].sum()),
        "most_likely_score": f"{best_home}-{best_away}",
        "most_likely_score_prob": float(matrix[best_home, best_away]),
        "home_xg": float(home_xg),
        "away_xg": float(away_xg),
    }
