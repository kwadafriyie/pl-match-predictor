from datetime import date

import pandas as pd
import pytest

from epl.model.training_data import (
    TEAM_ROW_COLUMNS,
    select_training_window,
    time_decay_weights,
    to_team_rows,
)


def make_matches(rows):
    """rows: (season, 'YYYY-MM-DD', home, away, home_goals, away_goals)."""
    return pd.DataFrame(
        rows,
        columns=["season", "match_date", "home_team", "away_team", "home_goals", "away_goals"],
    ).assign(match_date=lambda df: pd.to_datetime(df["match_date"]))


# --- to_team_rows -----------------------------------------------------------


def test_to_team_rows_gives_two_rows_per_match_with_right_goals_and_is_home():
    matches = make_matches([
        ("2627", "2026-08-22", "Arsenal", "Hull", 3, 1),
        ("2627", "2026-08-15", "Leeds", "Fulham", 0, 2),
    ])
    rows = to_team_rows(matches)

    assert list(rows.columns) == TEAM_ROW_COLUMNS
    assert len(rows) == 4
    # Date order, home row first within each match.
    assert rows[["team", "opponent", "is_home", "goals"]].values.tolist() == [
        ["Leeds", "Fulham", 1, 0],
        ["Fulham", "Leeds", 0, 2],
        ["Arsenal", "Hull", 1, 3],
        ["Hull", "Arsenal", 0, 1],
    ]
    assert (rows["season"] == "2627").all()
    assert rows["match_date"].tolist() == [pd.Timestamp("2026-08-15")] * 2 + [
        pd.Timestamp("2026-08-22")
    ] * 2


def test_to_team_rows_keeps_same_day_matches_paired():
    matches = make_matches([
        ("2627", "2026-08-15", "Arsenal", "Hull", 1, 0),
        ("2627", "2026-08-15", "Leeds", "Fulham", 2, 2),
    ])
    rows = to_team_rows(matches)
    assert rows["team"].tolist() == ["Arsenal", "Hull", "Leeds", "Fulham"]


# --- select_training_window -------------------------------------------------

WINDOW_MATCHES = make_matches([
    ("2223", "2023-05-28", "A", "B", 1, 0),  # 4 seasons back: excluded
    ("2324", "2023-08-12", "A", "B", 1, 0),  # 3 seasons back: included
    ("2425", "2025-01-01", "A", "B", 1, 0),
    ("2526", "2026-05-24", "A", "B", 1, 0),
    ("2627", "2026-12-20", "A", "B", 1, 0),  # current season, before cutoff
    ("2627", "2026-12-26", "A", "B", 1, 0),  # on cutoff day: excluded
    ("2627", "2026-12-26", "C", "D", 1, 0),  # on cutoff day: excluded
    ("2627", "2027-01-01", "A", "B", 1, 0),  # after cutoff: excluded
])
CUTOFF = date(2026, 12, 26)


def test_window_never_returns_a_match_on_or_after_the_cutoff():
    window = select_training_window(WINDOW_MATCHES, CUTOFF)
    assert (window["match_date"] < pd.Timestamp(CUTOFF)).all()
    assert pd.Timestamp("2026-12-20") in set(window["match_date"])


def test_window_has_current_season_so_far_and_exactly_n_completed_seasons():
    window = select_training_window(WINDOW_MATCHES, CUTOFF, n_seasons=3)
    assert window["season"].tolist() == ["2324", "2425", "2526", "2627"]


def test_window_with_zero_seasons_is_current_season_only():
    window = select_training_window(WINDOW_MATCHES, CUTOFF, n_seasons=0)
    assert window["season"].tolist() == ["2627"]


def test_window_cutoff_before_august_belongs_to_previous_season():
    window = select_training_window(WINDOW_MATCHES, date(2026, 7, 1), n_seasons=1)
    assert window["season"].tolist() == ["2425", "2526"]


def test_window_rejects_negative_n_seasons():
    with pytest.raises(ValueError):
        select_training_window(WINDOW_MATCHES, CUTOFF, n_seasons=-1)


# --- time_decay_weights -----------------------------------------------------


def test_weights_are_1_at_cutoff_half_at_one_half_life_quarter_at_two():
    dates = pd.Series(pd.to_datetime(["2026-12-26", "2026-06-29", "2025-12-31"]))
    # 2026-12-26 minus 180 days = 2026-06-29; minus 360 days = 2025-12-31.
    weights = time_decay_weights(dates, CUTOFF, half_life_days=180)
    assert weights == pytest.approx([1.0, 0.5, 0.25])


def test_weights_reject_dates_after_cutoff():
    dates = pd.Series(pd.to_datetime(["2026-12-27"]))
    with pytest.raises(ValueError, match="after cutoff"):
        time_decay_weights(dates, CUTOFF, half_life_days=180)


@pytest.mark.parametrize("half_life", [0, -10])
def test_weights_reject_non_positive_half_life(half_life):
    dates = pd.Series(pd.to_datetime(["2026-12-01"]))
    with pytest.raises(ValueError, match="half_life_days"):
        time_decay_weights(dates, CUTOFF, half_life_days=half_life)
