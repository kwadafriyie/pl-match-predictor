"""Clean the raw FPL fixtures files written by epl.data.download."""

import logging
import re
from pathlib import Path

import pandas as pd

from epl.data.download import FIXTURE_COLUMNS
from epl.data.football_data import DataValidationError
from epl.data.teams import UnknownTeamError, canonical_team_name

logger = logging.getLogger(__name__)

OUTPUT_COLUMNS = ["season", "gameweek", "kickoff_utc", "home_team", "away_team"]
# An ISO time that states its offset, e.g. 2026-12-26T12:30:00Z.
KICKOFF_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?(Z|[+-]\d{2}:\d{2})")


def season_and_gameweek(path: Path) -> tuple[str, int]:
    """Read a fixtures file name: fixtures_2627_gw17.csv -> ("2627", 17)."""
    match = re.fullmatch(r"fixtures_(\d{2})(\d{2})_gw(\d+)\.csv", path.name)
    if not match or int(match[2]) != (int(match[1]) + 1) % 100:
        raise DataValidationError(
            [f"{path.name}: expected a name like fixtures_2627_gw17.csv"]
        )
    return match[1] + match[2], int(match[3])


def parse_kickoff(text: str) -> pd.Timestamp:
    """Parse a kickoff time as UTC. Blank (not scheduled yet) becomes NaT.

    Raises ValueError if the text is malformed or states no UTC offset.
    """
    if not text:
        return pd.NaT
    if not KICKOFF_PATTERN.fullmatch(text):
        raise ValueError(f"kickoff time {text!r} is not an ISO time with a UTC offset")
    return pd.Timestamp(text).tz_convert("UTC")


def clean_team_names(names: pd.Series) -> tuple[pd.Series, list[str]]:
    """Return (canonical names, sorted unknown names). Unknown names are
    left as they are."""
    cleaned, unknown = [], set()
    for name in names:
        try:
            cleaned.append(canonical_team_name(name))
        except UnknownTeamError:
            cleaned.append(name)
            unknown.add(name)
    return pd.Series(cleaned, index=names.index, dtype="str"), sorted(unknown)


def find_fixture_problems(fixtures: pd.DataFrame) -> list[str]:
    """Check that no team plays itself and no fixture appears twice."""
    problems = [
        f"{f.home_team} is listed as playing itself"
        for f in fixtures.itertuples()
        if f.home_team == f.away_team
    ]
    counts = fixtures.groupby(["home_team", "away_team"]).size()
    problems += [
        f"{home} v {away} appears {count} times"
        for (home, away), count in counts.items()
        if count > 1
    ]
    return problems


def double_gameweek_teams(fixtures: pd.DataFrame) -> list[str]:
    """Return the teams that play more than once, sorted."""
    counts = pd.concat([fixtures["home_team"], fixtures["away_team"]]).value_counts()
    return sorted(counts[counts > 1].index)


def load_fixtures(path: Path) -> pd.DataFrame:
    """Load one gameweek's fixtures from a raw CSV in data/raw/.

    Returns season, gameweek, kickoff_utc (timezone-aware UTC, NaT if not
    scheduled yet), home_team and away_team, with canonical team names. The
    season comes from the file name. Raises DataValidationError listing every
    problem. A team with two different fixtures is a double gameweek, which
    only logs a warning.

    To match results to fixtures, join on (season, home_team, away_team),
    which is unique because each pair meets once per season at each ground.
    Never join on kickoff time: fixtures get moved, and the time zone of the
    football-data kickoff times is unverified. This join doesn't need it.
    """
    path = Path(path)
    season, gameweek = season_and_gameweek(path)
    try:
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    except ValueError as exc:  # includes pandas parser and decoding errors
        raise DataValidationError(
            [f"{path.name}: not a readable CSV ({type(exc).__name__})"]
        ) from None
    missing = [c for c in FIXTURE_COLUMNS if c not in raw]
    if missing:
        raise DataValidationError(
            [f"{path.name}: missing required column(s) {', '.join(missing)}"]
        )
    if raw.empty:
        raise DataValidationError([f"{path.name}: no fixtures"])
    raw = raw.apply(lambda column: column.str.strip())

    problems = []
    if set(raw["gameweek"]) != {str(gameweek)}:
        problems.append(f"gameweek column doesn't match gameweek {gameweek} in the file name")

    home, unknown_home = clean_team_names(raw["home_team"])
    away, unknown_away = clean_team_names(raw["away_team"])
    unknown = sorted({*unknown_home, *unknown_away})
    if unknown:
        problems.append(
            f"unknown team name(s): {', '.join(map(repr, unknown))}"
            " (add them to epl/data/teams.py if they are correct)"
        )

    kickoffs = []
    for text in raw["kickoff_time"]:
        try:
            kickoffs.append(parse_kickoff(text))
        except ValueError as exc:
            kickoffs.append(pd.NaT)
            problems.append(str(exc))

    fixtures = pd.DataFrame({
        "season": pd.Series(season, index=raw.index, dtype="str"),
        "gameweek": gameweek,
        "kickoff_utc": pd.to_datetime(pd.Series(kickoffs, index=raw.index), utc=True),
        "home_team": home,
        "away_team": away,
    })[OUTPUT_COLUMNS]
    problems += find_fixture_problems(fixtures)
    if problems:
        raise DataValidationError([f"{path.name}: {p}" for p in problems])

    doubles = double_gameweek_teams(fixtures)
    if doubles:
        logger.warning(
            "double gameweek %s: %s play more than once", gameweek, ", ".join(doubles)
        )
    return fixtures
