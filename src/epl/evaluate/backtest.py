"""Walk-forward backtest: refit the model every week and predict the next
week's matches, using only data from before each refit.
"""

from datetime import timedelta

import pandas as pd

from epl.evaluate.metrics import OUTCOME_ORDER, odds_to_probs
from epl.model.poisson import PoissonGoalsModel
from epl.model.probabilities import match_probabilities
from epl.model.training_data import select_training_window

REFIT_DAYS = 7
MATCH_COLUMNS = [
    "season", "match_date", "home_team", "away_team",
    "home_goals", "away_goals", "result",
]  # fmt: skip


def weekly_cutoffs(season_matches: pd.DataFrame) -> list[pd.Timestamp]:
    """Cutoffs every REFIT_DAYS days from the first match date, up to the
    last match date."""
    first = season_matches["match_date"].min()
    last = season_matches["match_date"].max()
    return list(pd.date_range(first, last, freq=f"{REFIT_DAYS}D"))


def base_rates(matches: pd.DataFrame, cutoff) -> dict[str, float]:
    """Naive baseline: share of home wins, draws and away wins in the
    training window for `cutoff` (unweighted)."""
    window = select_training_window(matches, cutoff)
    shares = window["result"].value_counts(normalize=True)
    names = {"H": "base_home", "D": "base_draw", "A": "base_away"}
    return {names[o]: float(shares.get(o, 0.0)) for o in OUTCOME_ORDER}


def walk_forward(
    matches: pd.DataFrame, season: str, half_life_days: float, alpha: float
) -> pd.DataFrame:
    """Predict every match of `season`, refitting weekly.

    For each cutoff (the season's first match date, then every 7 days), fit
    on matches strictly before the cutoff and predict the season's matches in
    [cutoff, cutoff + 7 days). Returns one row per match with the match info,
    cutoff_date, train_last_date (latest match the fit saw), home_xg,
    away_xg, p_home, p_draw, p_away, the naive base rates, and margin-free
    bet365 and average closing probabilities.
    """
    season_matches = matches[matches["season"] == season].sort_values(
        "match_date", kind="stable"
    )
    if season_matches.empty:
        raise ValueError(f"No matches for season {season}")

    rows = []
    for cutoff in weekly_cutoffs(season_matches):
        in_week = (season_matches["match_date"] >= cutoff) & (
            season_matches["match_date"] < cutoff + timedelta(days=REFIT_DAYS)
        )
        week = season_matches[in_week]
        if week.empty:
            continue
        cutoff_date = cutoff.date()
        model = PoissonGoalsModel().fit(matches, cutoff_date, half_life_days, alpha)
        base = base_rates(matches, cutoff_date)
        for match in week.itertuples(index=False):
            home_xg, away_xg = model.expected_goals(match.home_team, match.away_team)
            probs = match_probabilities(home_xg, away_xg)
            rows.append({
                **{c: getattr(match, c) for c in MATCH_COLUMNS},
                "cutoff_date": cutoff,
                "train_last_date": pd.Timestamp(model.settings_.last_match_date),
                "home_xg": home_xg,
                "away_xg": away_xg,
                "p_home": probs["p_home"],
                "p_draw": probs["p_draw"],
                "p_away": probs["p_away"],
                **base,
            })

    result = pd.DataFrame(rows)
    result = add_bookmaker_probs(result, season_matches)
    return result


def add_bookmaker_probs(predictions: pd.DataFrame, season_matches: pd.DataFrame) -> pd.DataFrame:
    """Add margin-free bet365_* and avg_close_* probabilities (home, draw, away)
    for each predicted match, in the same order as `predictions`."""
    keys = ["match_date", "home_team", "away_team"]
    odds = season_matches[keys + [
        "bet365_home", "bet365_draw", "bet365_away",
        "avg_close_home", "avg_close_draw", "avg_close_away",
    ]]  # fmt: skip
    merged = predictions[keys].merge(odds, on=keys, how="left", validate="one_to_one")
    out = predictions.copy()
    for book in ["bet365", "avg_close"]:
        probs = odds_to_probs(
            merged[f"{book}_home"], merged[f"{book}_draw"], merged[f"{book}_away"]
        )
        for i, side in enumerate(["home", "draw", "away"]):
            out[f"{book}_{side}"] = probs[:, i]
    return out
