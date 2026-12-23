import itertools
import logging
from datetime import date

import numpy as np
import pandas as pd
import pytest

from epl.model.poisson import FitSettings, PoissonGoalsModel, design_matrix
from epl.model.training_data import to_team_rows

TEAMS = ["Alpha", "Bravo", "Charlie", "Delta"]
CUTOFF = date(2026, 6, 1)  # in the 2025-26 season


def synthetic_matches():
    """Double round-robin in 2024-25 and 2025-26.

    Goals are exactly multiplicative, like the model: 1 goal base, x3 for
    Alpha, x2 at home. So Alpha always outscores its opponent (6-1 at home,
    3-2 away) and home teams score more.
    """
    rows = []
    for season, start in [("2425", "2024-09-01"), ("2526", "2025-09-01")]:
        day = pd.Timestamp(start)
        for home, away in itertools.permutations(TEAMS, 2):
            home_goals = 2 * (3 if home == "Alpha" else 1)
            away_goals = 1 * (3 if away == "Alpha" else 1)
            rows.append((season, day, home, away, home_goals, away_goals))
            day += pd.Timedelta(days=3)
    return pd.DataFrame(
        rows,
        columns=["season", "match_date", "home_team", "away_team", "home_goals", "away_goals"],
    )


@pytest.fixture
def model():
    return PoissonGoalsModel().fit(
        synthetic_matches(), CUTOFF, half_life_days=180, alpha=0.001
    )


def test_design_matrix_marks_attacker_defender_and_home():
    rows = pd.DataFrame({"team": ["Alpha", "Bravo"], "opponent": ["Bravo", "Alpha"], "is_home": [1, 0]})
    X = design_matrix(rows, ["Alpha", "Bravo"])
    assert list(X.columns) == ["attack_Alpha", "attack_Bravo", "defense_Alpha", "defense_Bravo", "is_home"]
    assert X.values.tolist() == [[1, 0, 0, 1, 1], [0, 1, 1, 0, 0]]


def test_team_that_always_scores_more_gets_highest_attack(model):
    ratings = model.ratings()
    assert ratings.iloc[0]["team"] == "Alpha"
    assert ratings.iloc[0]["attack"] > 1


def test_home_advantage_above_1_when_home_teams_score_more(model):
    assert model.home_advantage > 1


def test_ratings_columns_and_sorted_by_attack(model):
    ratings = model.ratings()
    assert list(ratings.columns) == ["team", "attack", "defense"]
    assert sorted(ratings["team"]) == TEAMS
    assert ratings["attack"].is_monotonic_decreasing
    assert (ratings[["attack", "defense"]] > 0).all().all()


def test_expected_goals_matches_sklearn_predict(model):
    rows = to_team_rows(synthetic_matches().head(1))  # Alpha hosts Bravo
    predicted = model.regressor_.predict(design_matrix(rows, model.teams_))
    assert model.expected_goals("Alpha", "Bravo") == pytest.approx(tuple(predicted))


def test_expected_goals_fits_synthetic_scores(model):
    # Alpha at home scores 6, Bravo away scores 1. Low alpha, so close fit.
    home_xg, away_xg = model.expected_goals("Alpha", "Bravo")
    assert home_xg == pytest.approx(6, rel=0.05)
    assert away_xg == pytest.approx(1, rel=0.05)


def test_unknown_team_gets_league_average_and_a_warning(model, caplog):
    with caplog.at_level(logging.WARNING, logger="epl.model.poisson"):
        home_xg, away_xg = model.expected_goals("Newcomers", "Bravo")
    assert "Newcomers" in caplog.text
    # League average = 0 coefficients for Newcomers.
    assert home_xg == pytest.approx(
        np.exp(model.intercept_ + model.defense_["Bravo"] + model.home_)
    )
    assert away_xg == pytest.approx(np.exp(model.intercept_ + model.attack_["Bravo"]))


def test_fit_stores_settings(model):
    assert model.settings_ == FitSettings(
        cutoff_date=CUTOFF,
        half_life_days=180,
        alpha=0.001,
        n_training_matches=24,
        first_match_date=date(2024, 9, 1),
        last_match_date=date(2025, 10, 4),
        seasons=("2425", "2526"),
    )


def test_fit_uses_only_matches_before_cutoff():
    matches = synthetic_matches()
    cutoff = date(2025, 9, 1)  # first match day of 2025-26
    fitted = PoissonGoalsModel().fit(matches, cutoff, half_life_days=180, alpha=0.001)
    assert fitted.settings_.n_training_matches == 12
    assert fitted.settings_.last_match_date < cutoff


def test_fit_with_no_training_matches_raises():
    with pytest.raises(ValueError, match="No training matches"):
        PoissonGoalsModel().fit(synthetic_matches(), date(2020, 1, 1), 180, 1.0)


def test_unfitted_model_raises():
    model = PoissonGoalsModel()
    with pytest.raises(RuntimeError):
        model.expected_goals("Alpha", "Bravo")
    with pytest.raises(RuntimeError):
        model.ratings()
    with pytest.raises(RuntimeError):
        model.home_advantage
