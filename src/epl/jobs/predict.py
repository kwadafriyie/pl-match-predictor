"""Predict the next gameweek and save the predictions to a timestamped file.

Refreshes the data, fits the model on matches before the gameweek's first
kickoff date, and predicts every fixture. The CSV is saved first, then a
readable Markdown copy and latest.md (see epl.jobs.render). FPL moves "next gameweek" on at its
deadline, before the first kickoff, so run this before the deadline and use
--expect-gameweek to be sure of the gameweek.

Run from the repo root:
    python -m epl.jobs.predict [--expect-gameweek N] [--force]
"""

import argparse
import logging
import sys
import warnings
from collections.abc import Callable
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from epl.config import ALPHA, HALF_LIFE_DAYS
from epl.data.download import (
    RAW_DIR,
    DownloadError,
    current_season_start,
    download_next_fixtures,
    download_seasons,
)
from epl.data.football_data import (
    OUTPUT_PATH,
    DataValidationError,
    clean_seasons,
    write_matches,
)
from epl.data.fpl import load_fixtures
from epl.jobs.render import save_markdown
from epl.model.poisson import PoissonGoalsModel
from epl.model.probabilities import match_probabilities
from epl.storage import default_storage

COMPLETED_SEASONS = 10
MAX_RESULT_AGE_DAYS = 10
PREDICTION_COLUMNS = [
    "season", "gameweek", "kickoff_utc", "home_team", "away_team",
    "home_xg", "away_xg", "p_home", "p_draw", "p_away", "p_over_2_5", "p_btts",
    "most_likely_score", "most_likely_score_prob",
    "created_at_utc", "half_life_days", "alpha", "n_training_matches",
    "last_result_date", "forced",
]  # fmt: skip


class PredictError(Exception):
    """The predictions can't be made. The message is meant to be shown to
    the user as-is."""


def utc_now() -> datetime:
    """Return the current time in UTC, to the second."""
    return datetime.now(timezone.utc).replace(microsecond=0)


def refresh_data(today: date) -> tuple[pd.DataFrame, Path]:
    """Download the raw data and rebuild the matches file.

    Returns (matches, path of the fixtures file just downloaded).
    """
    last = current_season_start(today)
    download_seasons(last - COMPLETED_SEASONS, last, RAW_DIR, today)
    fixtures_path = download_next_fixtures(RAW_DIR)
    matches, _ = clean_seasons(RAW_DIR.glob("E0_*.csv"), today)
    write_matches(matches, OUTPUT_PATH)
    return matches, fixtures_path


def check_gameweek(fixtures: pd.DataFrame, expected: int | None) -> None:
    """Raise PredictError if `expected` is given and isn't the fixtures' gameweek."""
    gameweek = int(fixtures["gameweek"].iloc[0])
    if expected is not None and gameweek != expected:
        raise PredictError(
            f"FPL's next gameweek is {gameweek}, not {expected}; nothing was predicted"
        )


def started_fixtures(fixtures: pd.DataFrame, now: datetime) -> list[str]:
    """Return "Home v Away" for each fixture that kicked off at or before `now`."""
    started = fixtures[fixtures["kickoff_utc"] <= pd.Timestamp(now)]
    return [f"{f.home_team} v {f.away_team}" for f in started.itertuples()]


def gameweek_cutoff(fixtures: pd.DataFrame) -> date:
    """Return the UTC date of the first kickoff. Training uses only matches
    before this date."""
    first = fixtures["kickoff_utc"].min()
    if pd.isna(first):
        raise PredictError("no fixture in the gameweek has a kickoff time yet")
    return first.date()


def fit_model(matches: pd.DataFrame, cutoff: date) -> PoissonGoalsModel:
    """Fit with the settings in epl.config. Raises PredictError if there is
    no training data or the fit doesn't converge."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            return PoissonGoalsModel().fit(matches, cutoff, HALF_LIFE_DAYS, ALPHA)
    except ConvergenceWarning:
        raise PredictError("the model fit did not converge") from None
    except ValueError as exc:
        raise PredictError(f"the model could not be fitted: {exc}") from None


def predict_fixtures(
    model: PoissonGoalsModel, fixtures: pd.DataFrame, created_at: datetime, forced: bool
) -> pd.DataFrame:
    """Return one row per fixture with PREDICTION_COLUMNS."""
    settings = model.settings_
    rows = []
    for fixture in fixtures.itertuples(index=False):
        xg = model.expected_goals(fixture.home_team, fixture.away_team)
        rows.append({
            **fixture._asdict(),
            **match_probabilities(*xg),
            "created_at_utc": created_at,
            "half_life_days": settings.half_life_days,
            "alpha": settings.alpha,
            "n_training_matches": settings.n_training_matches,
            "last_result_date": settings.last_match_date,
            "forced": "true" if forced else "false",
        })
    table = pd.DataFrame(rows)[PREDICTION_COLUMNS]
    for column in ["kickoff_utc", "created_at_utc"]:
        times = pd.to_datetime(table[column], utc=True)
        table[column] = times.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return table


def prediction_path(season: str, gameweek: int, created_at: datetime) -> str:
    """Return the storage path, e.g.
    2627/gw17/predictions_20261224T190000Z.csv."""
    return f"{season}/gw{gameweek:02d}/predictions_{created_at:%Y%m%dT%H%M%SZ}.csv"


def run(expected_gameweek: int | None, force: bool, clock: Callable[[], datetime]) -> None:
    """Do every step, printing one summary line for each."""
    if not RAW_DIR.is_dir():
        raise PredictError(f"{RAW_DIR}/ not found. Run this from the repo root.")

    matches, fixtures_path = refresh_data(date.today())
    print(f"1. Data: {len(matches)} matches, last played {matches['match_date'].max():%Y-%m-%d}")

    # Read once, after the slow downloads, so the kickoff check, the file
    # name and created_at_utc all agree.
    now = clock()
    fixtures = load_fixtures(fixtures_path)
    season, gameweek = fixtures["season"].iloc[0], int(fixtures["gameweek"].iloc[0])
    check_gameweek(fixtures, expected_gameweek)
    cutoff = gameweek_cutoff(fixtures)
    print(
        f"2. Fixtures: {season} gameweek {gameweek}, {len(fixtures)} matches,"
        f" first kickoff {fixtures['kickoff_utc'].min():%Y-%m-%d %H:%M} UTC"
    )
    started = started_fixtures(fixtures, now)
    if started and not force:
        raise PredictError(
            f"already kicked off: {', '.join(started)}. These would not be"
            " pre-match predictions (use --force to override)"
        )

    model = fit_model(matches, cutoff)
    settings = model.settings_
    print(
        f"3. Model: fitted on {settings.n_training_matches} matches before {cutoff}"
        f" (half-life {HALF_LIFE_DAYS} days, alpha {ALPHA})"
    )
    age = (cutoff - settings.last_match_date).days
    if age > MAX_RESULT_AGE_DAYS:
        print(
            f"WARNING: the last result ({settings.last_match_date}) is {age} days before"
            " the cutoff; football-data may be missing results",
            file=sys.stderr,
        )

    predictions = predict_fixtures(model, fixtures, now, force)
    print(f"4. Predictions: {len(predictions)} fixtures")

    storage = default_storage()
    path = prediction_path(season, gameweek, now)
    if storage.exists(path):
        raise PredictError(f"{path} already exists; not overwriting it")
    data = predictions.to_csv(index=False, lineterminator="\n").encode("utf-8")
    print(f"5. Saved {storage.write_bytes(path, data)}")

    markdown, locations = save_markdown(predictions, Path(path).name)
    print(f"6. Rendered {' and '.join(locations)}\n")
    print(markdown, end="")


def main(argv: list[str] | None = None, clock: Callable[[], datetime] = utc_now) -> int:
    """Predict the next gameweek. Returns 0 on success, 1 on any error."""
    parser = argparse.ArgumentParser(
        prog="python -m epl.jobs.predict",
        description="Predict the next gameweek and save the predictions.",
    )
    parser.add_argument(
        "--expect-gameweek",
        type=int,
        metavar="N",
        help="stop with an error if FPL's next gameweek isn't N",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="predict even if a fixture has kicked off; saved as forced=true",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(format="%(levelname)s: %(message)s")
    try:
        run(args.expect_gameweek, args.force, clock)
    except (PredictError, DownloadError, DataValidationError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
