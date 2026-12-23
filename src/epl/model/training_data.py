"""Turn cleaned matches into model training data.

Works on the table written by epl.data.football_data
(data/processed/matches.parquet).
"""

from datetime import date

import numpy as np
import pandas as pd

from epl.data.download import current_season_start, season_code

TEAM_ROW_COLUMNS = ["match_date", "season", "team", "opponent", "is_home", "goals"]


def to_team_rows(matches: pd.DataFrame) -> pd.DataFrame:
    """Split each match into two rows, one per attacking team.

    Row 1: home team attacking the away team (is_home = 1, goals = home goals).
    Row 2: away team attacking the home team (is_home = 0, goals = away goals).
    Rows are in date order, with each match's home row first.
    """
    home = pd.DataFrame({
        "match_date": matches["match_date"],
        "season": matches["season"],
        "team": matches["home_team"],
        "opponent": matches["away_team"],
        "is_home": 1,
        "goals": matches["home_goals"],
    })
    away = pd.DataFrame({
        "match_date": matches["match_date"],
        "season": matches["season"],
        "team": matches["away_team"],
        "opponent": matches["home_team"],
        "is_home": 0,
        "goals": matches["away_goals"],
    })
    # Stack home rows then away rows, then a stable sort on (date, original
    # match position) puts each match's two rows together, home first.
    rows = pd.concat([home, away], keys=[0, 1], names=["side", "match"])
    rows = rows.reset_index()
    rows = rows.sort_values(["match_date", "match", "side"], kind="stable")
    rows = rows[TEAM_ROW_COLUMNS].reset_index(drop=True)
    rows["is_home"] = rows["is_home"].astype("int64")
    rows["goals"] = rows["goals"].astype("int64")
    return rows


def select_training_window(
    matches: pd.DataFrame, cutoff_date: date, n_seasons: int = 3
) -> pd.DataFrame:
    """Return the matches a model fitted on `cutoff_date` may train on.

    Keeps matches strictly before `cutoff_date` from the cutoff's own season
    plus the `n_seasons` seasons before it. Example: cutoff 2026-12-26 with
    n_seasons=3 -> 2023-24, 2024-25, 2025-26, and 2026-27 before 26 December.

    If the data doesn't go back far enough, returns the seasons that exist.
    """
    if n_seasons < 0:
        raise ValueError(f"n_seasons must be 0 or more, got {n_seasons}")
    current = current_season_start(cutoff_date)
    seasons = {season_code(current - k) for k in range(n_seasons + 1)}
    before_cutoff = matches["match_date"] < pd.Timestamp(cutoff_date)
    in_seasons = matches["season"].isin(seasons)
    return matches[before_cutoff & in_seasons].reset_index(drop=True)


def time_decay_weights(
    match_dates: pd.Series, cutoff_date: date, half_life_days: float
) -> np.ndarray:
    """Weight each match by how recent it is: 0.5 ** (days before cutoff / half-life).

    A match on the cutoff date gets 1.0, one half-life earlier 0.5, two
    half-lives earlier 0.25. Raises ValueError for a match after the cutoff
    (it would get a weight above 1 and means data has leaked in).
    """
    if not half_life_days > 0:
        raise ValueError(f"half_life_days must be positive, got {half_life_days}")
    dates = pd.to_datetime(pd.Series(match_dates))
    days_before = (pd.Timestamp(cutoff_date) - dates).dt.days.to_numpy(dtype=float)
    if (days_before < 0).any():
        raise ValueError("match_dates contains dates after cutoff_date")
    return 0.5 ** (days_before / half_life_days)
