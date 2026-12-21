"""Clean the football-data.co.uk season CSVs into one table of matches.

Reads data/raw/E0_<season>.csv and writes data/processed/matches.parquet.
Every season gets the same columns; anything a season doesn't have is left
missing, never estimated.

Why Parquet: it keeps dtypes (dates, integers, floats) intact, where CSV
turns them back into text that every reader has to parse again.

Kickoff times are stored exactly as the source gives them. The files don't
state a time zone, so check it before comparing them with FPL's UTC times.

Run from the repo root:
    python -m epl.data.football_data
"""

import argparse
import io
import re
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pyarrow as pa

from epl.data.download import current_season_start, season_code, write_atomic
from epl.data.teams import canonical_team_name

RAW_DIR = Path("data/raw")
OUTPUT_PATH = Path("data/processed/matches.parquet")

TEAMS_PER_SEASON = 20
HOME_GAMES_PER_TEAM = TEAMS_PER_SEASON - 1  # and the same number away
MATCHES_PER_SEASON = TEAMS_PER_SEASON * HOME_GAMES_PER_TEAM
# Once the current season has this many matches, every team should have played.
MATCHES_BEFORE_ALL_TEAMS_REQUIRED = 20

# Output column -> source column.
GOAL_COLUMNS = {
    "home_goals": "FTHG",
    "away_goals": "FTAG",
    "ht_home_goals": "HTHG",
    "ht_away_goals": "HTAG",
}
RESULT_COLUMNS = {"result": "FTR", "ht_result": "HTR"}
REQUIRED_SOURCE_COLUMNS = [
    "Date",
    "HomeTeam",
    "AwayTeam",
    *GOAL_COLUMNS.values(),
    *RESULT_COLUMNS.values(),
]
STAT_COLUMNS = {
    "home_shots": "HS",
    "away_shots": "AS",
    "home_shots_on_target": "HST",
    "away_shots_on_target": "AST",
    "home_xg": "HxG",
    "away_xg": "AxG",
}
ODDS_COLUMNS = {
    "bet365_home": "B365H",
    "bet365_draw": "B365D",
    "bet365_away": "B365A",
    "avg_close_home": "AvgCH",
    "avg_close_draw": "AvgCD",
    "avg_close_away": "AvgCA",
}
OUTPUT_COLUMNS = [
    "season",
    "match_date",
    "kickoff_time",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "result",
    "ht_home_goals",
    "ht_away_goals",
    "ht_result",
    *STAT_COLUMNS,
    *ODDS_COLUMNS,
]


class DataValidationError(Exception):
    """The data is unusable. `problems` lists everything found, and the
    message is meant to be shown to the user as-is."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        if len(problems) == 1:
            message = problems[0]
        else:
            message = f"{len(problems)} problems found:" + "".join(
                f"\n  - {p}" for p in problems
            )
        super().__init__(message)


@dataclass
class ParsedSeason:
    """One season's clean rows, plus what was found while parsing it."""

    matches: pd.DataFrame
    problems: list[str]
    coerced: Counter  # output column -> number of bad values made missing
    absent: list[str]  # optional source columns this file doesn't have


@dataclass
class BuildSummary:
    """What a build produced, for printing."""

    matches_per_season: dict[str, int]
    coerced: Counter
    absent: dict[str, list[str]]
    shots_warnings: int


def season_from_filename(path: Path) -> str:
    """Return the season code in a file name: E0_2425.csv -> "2425"."""
    match = re.fullmatch(r"E0_(\d{2})(\d{2})\.csv", path.name)
    if not match or int(match[2]) != (int(match[1]) + 1) % 100:
        raise DataValidationError([f"{path.name}: expected a name like E0_2425.csv"])
    return match[1] + match[2]


def read_season_csv(path: Path) -> pd.DataFrame:
    """Read a season CSV as stripped text, without its fully empty rows.

    The index is each row's line number in the file, for error messages.
    Blank cells are empty strings.
    """
    try:
        raw = pd.read_csv(
            path,
            encoding="utf-8-sig",
            dtype=str,
            keep_default_na=False,
            skip_blank_lines=False,
            index_col=False,
        )
    except ValueError as exc:  # includes pandas parser and decoding errors
        raise DataValidationError(
            [f"{path.name}: not a readable CSV ({type(exc).__name__})"]
        ) from None
    raw.columns = raw.columns.str.strip()
    raw = raw.fillna("").apply(lambda column: column.str.strip())
    raw.index = raw.index + 2  # line 1 is the header
    return raw[(raw != "").any(axis=1)]


def parse_date(text: str) -> datetime:
    """Parse a day-first DD/MM/YY or DD/MM/YYYY date, or raise ValueError."""
    if re.fullmatch(r"\d{2}/\d{2}/\d{2}", text):
        return datetime.strptime(text, "%d/%m/%y")
    if re.fullmatch(r"\d{2}/\d{2}/\d{4}", text):
        return datetime.strptime(text, "%d/%m/%Y")
    raise ValueError(f"not DD/MM/YY or DD/MM/YYYY: {text!r}")


def parse_goals(text: str) -> int:
    """Parse a whole number of goals, or raise ValueError."""
    if not re.fullmatch(r"-?\d+(\.0+)?", text):
        raise ValueError(f"not a whole number: {text!r}")
    return int(float(text))


def parse_kickoff_times(column: pd.Series) -> tuple[pd.Series, int]:
    """Parse HH:MM times. Blank or malformed ones become None.

    Returns (times, number of non-blank values that were malformed).
    """
    times, bad = [], 0
    for text in column:
        try:
            times.append(datetime.strptime(text, "%H:%M").time() if text else None)
        except ValueError:
            times.append(None)
            bad += 1
    return pd.Series(times, index=column.index, dtype=object), bad


def parse_optional_numbers(column: pd.Series, is_odds: bool) -> tuple[pd.Series, int]:
    """Parse numbers as floats. Blank or bad ones become NaN.

    Bad means non-numeric, infinite, or impossible: odds of 1 or less, or a
    negative shots or xG value.

    Returns (numbers, number of non-blank values that were bad).
    """
    numbers = pd.to_numeric(column, errors="coerce").astype("float64")
    possible = (numbers > 1) if is_odds else (numbers >= 0)
    numbers = numbers.where(possible & (numbers < float("inf")))
    return numbers, int((numbers.isna() & (column != "")).sum())


def parse_season(raw: pd.DataFrame, season: str, file_name: str) -> ParsedSeason:
    """Turn one season's raw text into the output columns.

    A row with a bad date, team name or score is left out of `matches` and
    described in `problems`, so one bad value doesn't hide the others.
    """
    missing = [c for c in REQUIRED_SOURCE_COLUMNS if c not in raw]
    if missing:
        raise DataValidationError(
            [f"{file_name}: missing required column(s) {', '.join(missing)}"]
        )

    required_parsers = {
        "match_date": ("Date", parse_date),
        "home_team": ("HomeTeam", canonical_team_name),
        "away_team": ("AwayTeam", canonical_team_name),
        **{out: (source, parse_goals) for out, source in GOAL_COLUMNS.items()},
    }
    problems, bad_rows = [], set()
    data = {"season": pd.Series(season, index=raw.index, dtype="str")}
    for out, (source, parse) in required_parsers.items():
        values = []
        for line, text in raw[source].items():
            try:
                values.append(parse(text))
            except ValueError as exc:
                values.append(None)
                bad_rows.add(line)
                problems.append(f"{file_name} row {line}: {source}: {exc}")
        data[out] = pd.Series(values, index=raw.index, dtype=object)
    for out, source in RESULT_COLUMNS.items():
        data[out] = raw[source]

    coerced, absent = Counter(), []
    if "Time" in raw:
        data["kickoff_time"], bad = parse_kickoff_times(raw["Time"])
        coerced["kickoff_time"] += bad
    else:
        data["kickoff_time"] = pd.Series([None] * len(raw), raw.index, dtype=object)
        absent.append("Time")
    for out, source in {**STAT_COLUMNS, **ODDS_COLUMNS}.items():
        if source in raw:
            data[out], bad = parse_optional_numbers(raw[source], out in ODDS_COLUMNS)
            coerced[out] += bad
        else:
            data[out] = pd.Series(float("nan"), index=raw.index, dtype="float64")
            absent.append(source)

    matches = pd.DataFrame(data)[OUTPUT_COLUMNS].drop(index=sorted(bad_rows))
    matches = matches.astype(
        {
            "match_date": "datetime64[us]",
            "home_team": "str",
            "away_team": "str",
            **{out: "int64" for out in GOAL_COLUMNS},
            **{out: "str" for out in RESULT_COLUMNS},
        }
    )
    return ParsedSeason(matches, problems, +coerced, absent)  # + drops zero counts


def sort_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """Sort by date, kickoff time (missing last), then home team."""
    return matches.sort_values(
        ["match_date", "kickoff_time", "home_team"], na_position="last"
    ).reset_index(drop=True)


def expected_result(home_goals: int, away_goals: int) -> str:
    """Return H, D or A for a score."""
    if home_goals > away_goals:
        return "H"
    return "A" if home_goals < away_goals else "D"


def find_match_problems(matches: pd.DataFrame) -> list[str]:
    """Check each match: no duplicates, no negative goals, and results that
    agree with the score at full time and half time."""
    problems = []
    keys = ["season", "home_team", "away_team"]
    for (season, home, away), count in matches.groupby(keys).size().items():
        if count > 1:
            problems.append(f"{season}: {home} v {away} appears {count} times")
    for m in matches.itertuples():
        label = f"{m.season}: {m.home_team} v {m.away_team} on {m.match_date:%Y-%m-%d}"
        for name, home, away, result in (
            ("full-time", m.home_goals, m.away_goals, m.result),
            ("half-time", m.ht_home_goals, m.ht_away_goals, m.ht_result),
        ):
            if home < 0 or away < 0:
                problems.append(f"{label}: negative {name} goals ({home}, {away})")
            expected = expected_result(home, away)
            if result != expected:
                problems.append(
                    f"{label}: {name} result is {result!r}"
                    f" but the score {home}-{away} means {expected!r}"
                )
    return problems


def find_season_problems(
    matches: pd.DataFrame, season: str, is_current: bool
) -> list[str]:
    """Check one season's team and match counts.

    A completed season must be complete. The current one may have matches
    still to play, and may be short of teams only in its first few matches.
    """
    problems = []
    home = matches["home_team"].value_counts()
    away = matches["away_team"].value_counts()
    teams = sorted(set(home.index) | set(away.index))

    may_be_short = is_current and len(matches) < MATCHES_BEFORE_ALL_TEAMS_REQUIRED
    if len(teams) > TEAMS_PER_SEASON or (
        len(teams) < TEAMS_PER_SEASON and not may_be_short
    ):
        problems.append(f"{season}: {len(teams)} teams, expected {TEAMS_PER_SEASON}")
    if not is_current and len(matches) != MATCHES_PER_SEASON:
        problem = f"{season}: {len(matches)} matches, expected {MATCHES_PER_SEASON}"
        if len(matches) < MATCHES_PER_SEASON:
            problem += (
                f" (if E0_{season}.csv was downloaded before the season ended,"
                " delete it and run epl.data.download again)"
            )
        problems.append(problem)
    for team in teams:
        for venue, counts in (("home", home), ("away", away)):
            played = int(counts.get(team, 0))
            if played > HOME_GAMES_PER_TEAM or (
                not is_current and played != HOME_GAMES_PER_TEAM
            ):
                problems.append(
                    f"{season}: {team} has {played} {venue} matches,"
                    f" expected {HOME_GAMES_PER_TEAM}"
                )
    return problems


def count_shots_warnings(matches: pd.DataFrame) -> int:
    """Count matches where either team has more shots on target than shots."""
    home = matches["home_shots_on_target"] > matches["home_shots"]
    away = matches["away_shots_on_target"] > matches["away_shots"]
    return int((home | away).sum())


def clean_seasons(
    paths: Iterable[Path], today: date
) -> tuple[pd.DataFrame, BuildSummary]:
    """Clean and validate season CSVs into one sorted table.

    Raises DataValidationError listing every problem found in every file.
    """
    current = season_code(current_season_start(today))
    problems, tables = [], []
    summary = BuildSummary({}, Counter(), {}, 0)
    for path in sorted(paths):
        try:
            season = season_from_filename(path)
            parsed = parse_season(read_season_csv(path), season, path.name)
        except DataValidationError as exc:
            problems += exc.problems
            continue
        problems += parsed.problems
        problems += find_match_problems(parsed.matches)
        # With bad rows left out, the counts would be wrong for that reason
        # alone, so only check them for files that parsed cleanly.
        if not parsed.problems:
            problems += find_season_problems(parsed.matches, season, season == current)
        tables.append(parsed.matches)
        summary.matches_per_season[season] = len(parsed.matches)
        summary.coerced += parsed.coerced
        summary.absent[season] = parsed.absent
    if problems:
        raise DataValidationError(problems)

    matches = sort_matches(pd.concat(tables, ignore_index=True))
    summary.shots_warnings = count_shots_warnings(matches)
    return matches, summary


def write_matches(matches: pd.DataFrame, path: Path) -> None:
    """Write the table to Parquet, replacing any existing file only once the
    new one is complete."""
    schema = pa.Schema.from_pandas(matches, preserve_index=False)
    # Set explicitly because it can't be inferred when every time is missing.
    position = schema.get_field_index("kickoff_time")
    schema = schema.set(position, pa.field("kickoff_time", pa.time64("us")))
    buffer = io.BytesIO()
    matches.to_parquet(buffer, engine="pyarrow", index=False, schema=schema)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, buffer.getvalue())


def format_summary(summary: BuildSummary) -> str:
    """Describe a build in a few lines."""
    counts = summary.matches_per_season
    lines = [f"{len(counts)} seasons, {sum(counts.values())} matches"]
    for season, count in counts.items():
        absent = summary.absent[season]
        note = f"  (not in file: {', '.join(absent)})" if absent else ""
        lines.append(f"  {season}: {count}{note}")
    if summary.coerced:
        lines.append("Bad values made missing:")
        lines += [f"  {column}: {n}" for column, n in summary.coerced.items()]
    else:
        lines.append("Bad values made missing: none")
    if summary.shots_warnings:
        lines.append(
            f"WARNING: {summary.shots_warnings} match(es)"
            " with more shots on target than shots"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None, today: date | None = None) -> int:
    """Build the matches file. Returns 0 on success, 1 on any error."""
    parser = argparse.ArgumentParser(
        prog="python -m epl.data.football_data",
        description="Clean the season CSVs in data/raw/ into data/processed/matches.parquet.",
    )
    parser.parse_args(argv)

    paths = list(RAW_DIR.glob("E0_*.csv"))
    if not paths:
        print(
            f"ERROR: no season CSVs in {RAW_DIR}. Run epl.data.download first,"
            " from the repo root.",
            file=sys.stderr,
        )
        return 1
    try:
        matches, summary = clean_seasons(paths, today or date.today())
        write_matches(matches, OUTPUT_PATH)
    except (DataValidationError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(format_summary(summary))
    print(f"Saved {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
