"""Poisson regression on goals: an attack and a defense rating per team,
plus one home-advantage term.

Each match gives two rows (see training_data.to_team_rows). For a row where
`team` attacks `opponent`, the model says

    log(expected goals) = intercept + attack[team] + defense[opponent]
                          + home * is_home

Every team gets its own attack and defense column; none is dropped. The
L2 penalty (alpha) pulls every coefficient toward 0, which makes the fit
unique and makes 0 mean "about league average". A team with no training
data is therefore given 0 for both ratings.

The home column holds is_home * HOME_SCALE rather than is_home. The fitted
coefficient is then 1/HOME_SCALE of the real home effect, so the penalty on
the home effect is HOME_SCALE**2 times weaker: home advantage is effectively
unpenalised, while team ratings are still shrunk. `home_` stores the real
effect (coefficient * HOME_SCALE), so outputs don't depend on the scale.
"""

import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from epl.model.training_data import (
    select_training_window,
    time_decay_weights,
    to_team_rows,
)

logger = logging.getLogger(__name__)

HOME_SCALE = 10.0
# The scaled home column makes lbfgs slower to converge at small alpha;
# sklearn's default of 100 iterations is not enough.
MAX_ITER = 1000


@dataclass(frozen=True)
class FitSettings:
    """What a fitted model was trained with."""

    cutoff_date: date
    half_life_days: float
    alpha: float
    n_training_matches: int
    first_match_date: date
    last_match_date: date
    seasons: tuple[str, ...]


def design_matrix(rows: pd.DataFrame, teams: list[str]) -> pd.DataFrame:
    """One row per team row: attack_<team> = 1 for the attacking team,
    defense_<team> = 1 for the defending team, and is_home * HOME_SCALE."""
    attack = pd.DataFrame(
        (rows["team"].to_numpy()[:, None] == np.array(teams)).astype(float),
        columns=[f"attack_{t}" for t in teams],
    )
    defense = pd.DataFrame(
        (rows["opponent"].to_numpy()[:, None] == np.array(teams)).astype(float),
        columns=[f"defense_{t}" for t in teams],
    )
    is_home = pd.DataFrame({"is_home": rows["is_home"].to_numpy(dtype=float) * HOME_SCALE})
    return pd.concat([attack, defense, is_home], axis=1)


class PoissonGoalsModel:
    """Fit with `fit`, then use `expected_goals`, `ratings` and `home_advantage`."""

    def __init__(self):
        self.settings_: FitSettings | None = None
        self.regressor_: PoissonRegressor | None = None
        self.teams_: list[str] = []
        self.intercept_: float = 0.0
        self.attack_: dict[str, float] = {}
        self.defense_: dict[str, float] = {}
        self.home_: float = 0.0

    def fit(
        self,
        matches: pd.DataFrame,
        cutoff_date: date,
        half_life_days: float,
        alpha: float,
    ) -> "PoissonGoalsModel":
        """Fit on matches before `cutoff_date` (see select_training_window),
        weighting each match by time_decay_weights. Returns self."""
        window = select_training_window(matches, cutoff_date)
        if window.empty:
            raise ValueError(f"No training matches before {cutoff_date}")
        rows = to_team_rows(window)
        weights = time_decay_weights(rows["match_date"], cutoff_date, half_life_days)
        teams = sorted(set(rows["team"]))
        X = design_matrix(rows, teams)

        regressor = PoissonRegressor(alpha=alpha, max_iter=MAX_ITER)
        regressor.fit(X, rows["goals"], sample_weight=weights)

        coefs = dict(zip(X.columns, regressor.coef_))
        self.regressor_ = regressor
        self.teams_ = teams
        self.intercept_ = float(regressor.intercept_)
        self.attack_ = {t: float(coefs[f"attack_{t}"]) for t in teams}
        self.defense_ = {t: float(coefs[f"defense_{t}"]) for t in teams}
        # Undo the column scaling: real log home effect.
        self.home_ = float(coefs["is_home"]) * HOME_SCALE
        self.settings_ = FitSettings(
            cutoff_date=cutoff_date,
            half_life_days=half_life_days,
            alpha=alpha,
            n_training_matches=len(window),
            first_match_date=window["match_date"].min().date(),
            last_match_date=window["match_date"].max().date(),
            seasons=tuple(sorted(window["season"].unique())),
        )
        return self

    def _check_fitted(self) -> None:
        if self.settings_ is None:
            raise RuntimeError("Call fit() before using the model")

    def _coef(self, ratings: dict[str, float], team: str) -> float:
        """The team's coefficient, or 0 (league average) with a warning if
        the team had no training data."""
        if team not in ratings:
            logger.warning(
                "%s has no training data before %s; treating it as league average",
                team,
                self.settings_.cutoff_date,
            )
            return 0.0
        return ratings[team]

    def expected_goals(self, home_team: str, away_team: str) -> tuple[float, float]:
        """Return (home_xg, away_xg) for `home_team` hosting `away_team`."""
        self._check_fitted()
        home_attack = self._coef(self.attack_, home_team)
        home_defense = self._coef(self.defense_, home_team)
        away_attack = self._coef(self.attack_, away_team)
        away_defense = self._coef(self.defense_, away_team)
        home_xg = np.exp(self.intercept_ + home_attack + away_defense + self.home_)
        away_xg = np.exp(self.intercept_ + away_attack + home_defense)
        return float(home_xg), float(away_xg)

    @property
    def home_advantage(self) -> float:
        """Multiplier on the home team's expected goals: exp(home coefficient)."""
        self._check_fitted()
        return float(np.exp(self.home_))

    def ratings(self) -> pd.DataFrame:
        """Each training team's attack and defense as multipliers on expected goals.

        attack = exp(attack coef): above 1 scores more than average.
        defense = exp(-defense coef): above 1 concedes fewer goals than
        average, so higher is better for both. Example: defense 1.25 means
        opponents score 1 / 1.25 = 0.8 times their usual goals.
        Sorted by attack, highest first.
        """
        self._check_fitted()
        table = pd.DataFrame({
            "team": self.teams_,
            "attack": [np.exp(self.attack_[t]) for t in self.teams_],
            "defense": [np.exp(-self.defense_[t]) for t in self.teams_],
        })
        return table.sort_values("attack", ascending=False, ignore_index=True)
