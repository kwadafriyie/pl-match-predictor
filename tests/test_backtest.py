import itertools

import numpy as np
import pandas as pd
import pytest

from epl.evaluate.backtest import base_rates, walk_forward, weekly_cutoffs
from epl.evaluate.metrics import odds_to_probs

TEAMS = ["Alpha", "Bravo", "Charlie", "Delta"]
PRED_COLUMNS = ["home_xg", "away_xg", "p_home", "p_draw", "p_away"]


def result_of(home_goals, away_goals):
    return "H" if home_goals > away_goals else "A" if home_goals < away_goals else "D"


def league(seed=0):
    """Double round-robins in 2023-24 and 2024-25, a match every 2 days, so
    each week has several match days. Random goals and odds."""
    rng = np.random.default_rng(seed)
    rows = []
    for season, start in [("2324", "2023-09-01"), ("2425", "2024-09-01")]:
        day = pd.Timestamp(start)
        for home, away in itertools.permutations(TEAMS, 2):
            hg, ag = rng.poisson(1.5), rng.poisson(1.1)
            rows.append({
                "season": season, "match_date": day,
                "home_team": home, "away_team": away,
                "home_goals": hg, "away_goals": ag, "result": result_of(hg, ag),
                "bet365_home": 2.2, "bet365_draw": 3.4, "bet365_away": 3.3,
                "avg_close_home": 2.1, "avg_close_draw": 3.5, "avg_close_away": 3.6,
            })  # fmt: skip
            day += pd.Timedelta(days=2)
    return pd.DataFrame(rows)


def run(matches):
    return walk_forward(matches, "2425", half_life_days=120, alpha=0.01)


def test_weekly_cutoffs_start_on_first_match_and_step_7_days():
    season = league().query("season == '2425'")  # 2024-09-01 to 2024-09-23
    assert weekly_cutoffs(season) == list(
        pd.to_datetime(["2024-09-01", "2024-09-08", "2024-09-15", "2024-09-22"])
    )


def test_one_row_per_season_match_in_date_order():
    out = run(league())
    season = league().query("season == '2425'")
    assert len(out) == len(season) == 12
    assert out["match_date"].is_monotonic_increasing
    assert set(PRED_COLUMNS) <= set(out.columns)


def test_no_prediction_uses_a_match_on_or_after_its_own_date():
    out = run(league())
    assert (out["train_last_date"] < out["match_date"]).all()
    assert (out["cutoff_date"] <= out["match_date"]).all()
    assert (out["match_date"] < out["cutoff_date"] + pd.Timedelta(days=7)).all()


def test_changing_later_results_does_not_change_earlier_predictions():
    matches = league()
    original = run(matches)

    # Rewrite every result from the second cutoff onward.
    boundary = pd.Timestamp("2024-09-08")
    later = matches["match_date"] >= boundary
    tampered = matches.copy()
    tampered.loc[later, "home_goals"] = 9
    tampered.loc[later, "away_goals"] = 0
    tampered.loc[later, "result"] = "H"
    changed = run(tampered)

    before = original["match_date"] < boundary
    assert before.sum() == 4
    pd.testing.assert_frame_equal(
        original.loc[before, PRED_COLUMNS], changed.loc[before, PRED_COLUMNS]
    )
    # Sanity check that the tampering does reach later predictions.
    assert not np.allclose(
        original.loc[~before, "home_xg"], changed.loc[~before, "home_xg"]
    )


def test_base_rates_are_result_shares_of_the_training_window():
    matches = league()
    rates = base_rates(matches, pd.Timestamp("2024-09-01").date())
    shares = matches.query("season == '2324'")["result"].value_counts(normalize=True)
    assert rates == pytest.approx({
        "base_home": shares.get("H", 0), "base_draw": shares.get("D", 0), "base_away": shares.get("A", 0),
    })  # fmt: skip
    assert sum(rates.values()) == pytest.approx(1)


def test_output_has_base_rates_and_margin_free_bookmaker_probs():
    out = run(league())
    for prefix in ["base", "bet365", "avg_close", "p"]:
        cols = [f"{prefix}_home", f"{prefix}_draw", f"{prefix}_away"]
        assert np.allclose(out[cols].sum(axis=1), 1)
    assert out.loc[0, ["bet365_home", "bet365_draw", "bet365_away"]].tolist() == pytest.approx(
        odds_to_probs(2.2, 3.4, 3.3)[0].tolist()
    )


def test_unknown_season_raises():
    with pytest.raises(ValueError, match="No matches"):
        walk_forward(league(), "1920", 120, 0.01)
