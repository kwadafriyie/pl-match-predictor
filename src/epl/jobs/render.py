"""Turn a predictions CSV into a readable Markdown page.

The CSV is the official record and is only ever read. Two files are written:
a permanent copy named after the CSV, and latest.md, which is replaced every
time.

Run from the repo root:
    python -m epl.jobs.render <path to predictions CSV>
"""

import argparse
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from epl.storage import default_storage

UK = ZoneInfo("Europe/London")
LATEST_PATH = "latest.md"
REQUIRED_COLUMNS = [
    "season", "gameweek", "kickoff_utc", "home_team", "away_team",
    "home_xg", "away_xg", "p_home", "p_draw", "p_away", "p_over_2_5", "p_btts",
    "most_likely_score", "created_at_utc", "half_life_days", "alpha",
]  # fmt: skip
HEADINGS = [
    "Kickoff (UK)", "Match", "Home", "Draw", "Away",
    "Likeliest", "xG", "Over 2.5", "BTTS",
]  # fmt: skip

FOOTNOTE = (
    "Likeliest score is the single most probable result; win percentages add up"
    " all winning scores, so they can differ."
)


def season_name(code: str) -> str:
    """Return a season code in full: "2627" -> "2026-27"."""
    return f"20{code[:2]}-{code[2:]}"


def format_kickoff(kickoff: pd.Timestamp) -> str:
    """Return a UTC kickoff in UK time, like "Sat 26 Dec 12:30", or "TBC"
    if it is missing."""
    if pd.isna(kickoff):
        return "TBC"
    uk = kickoff.tz_convert(UK)
    return f"{uk:%a} {uk.day} {uk:%b %H:%M}"


def format_outcomes(p_home: float, p_draw: float, p_away: float) -> list[str]:
    """Return the three chances as whole percentages, the highest in bold.

    The highest is chosen before rounding. Each is rounded on its own, so
    they can add up to 99% or 101%.
    """
    probs = [p_home, p_draw, p_away]
    cells = [f"{p:.0%}" for p in probs]
    best = probs.index(max(probs))
    cells[best] = f"**{cells[best]}**"
    return cells


def render_markdown(predictions_df: pd.DataFrame) -> str:
    """Return one gameweek's predictions as Markdown, sorted by kickoff.

    Raises ValueError if columns are missing, or if the table is empty or
    covers more than one gameweek or run.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in predictions_df]
    if missing:
        raise ValueError(f"missing column(s) {', '.join(missing)}")
    run_info = ["season", "gameweek", "created_at_utc", "half_life_days", "alpha"]
    if len(predictions_df[run_info].drop_duplicates()) != 1:
        raise ValueError("expected predictions from exactly one run and gameweek")

    table = predictions_df.assign(
        kickoff_utc=pd.to_datetime(predictions_df["kickoff_utc"], utc=True)
    ).sort_values(["kickoff_utc", "home_team"], na_position="last")
    first = table.iloc[0]
    created = pd.to_datetime(first["created_at_utc"], utc=True)
    lines = [
        f"# Premier League {season_name(first['season'])} · Gameweek {first['gameweek']}",
        "",
        f"Predicted {created.day} {created:%b %Y %H:%M} UTC"
        f" · half-life {first['half_life_days']:g} days, alpha {first['alpha']:g}",
        "",
        f"| {' | '.join(HEADINGS)} |",
        "|---|---|--:|--:|--:|:-:|:-:|--:|--:|",
    ]
    for row in table.itertuples(index=False):
        cells = [
            format_kickoff(row.kickoff_utc),
            f"{row.home_team} v {row.away_team}",
            *format_outcomes(row.p_home, row.p_draw, row.p_away),
            row.most_likely_score,
            f"{row.home_xg:.1f}–{row.away_xg:.1f}",
            f"{row.p_over_2_5:.0%}",
            f"{row.p_btts:.0%}",
        ]
        lines.append(f"| {' | '.join(cells)} |")
    lines += ["", FOOTNOTE]
    return "\n".join(lines) + "\n"


def save_markdown(predictions_df: pd.DataFrame, csv_name: str) -> tuple[str, list[str]]:
    """Render predictions and save the permanent copy and latest.md.

    `csv_name` is the CSV's file name, which the permanent copy shares.
    Returns (markdown, locations written).
    """
    markdown = render_markdown(predictions_df)
    first = predictions_df.iloc[0]
    folder = f"{first['season']}/gw{first['gameweek']:02d}"
    paths = [f"{folder}/{Path(csv_name).stem}.md", LATEST_PATH]
    storage = default_storage()
    return markdown, [storage.write_bytes(p, markdown.encode("utf-8")) for p in paths]


def main(argv: list[str] | None = None) -> int:
    """Render one predictions CSV. Returns 0 on success, 1 on any error."""
    parser = argparse.ArgumentParser(
        prog="python -m epl.jobs.render",
        description="Render a predictions CSV as Markdown.",
    )
    parser.add_argument("csv", type=Path, help="path to a predictions CSV")
    args = parser.parse_args(argv)
    try:
        predictions = pd.read_csv(args.csv, dtype={"season": str})
        _, locations = save_markdown(predictions, args.csv.name)
    except FileNotFoundError:
        print(f"ERROR: {args.csv} not found", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:  # ValueError includes unreadable CSVs
        print(f"ERROR: {args.csv}: {exc}", file=sys.stderr)
        return 1
    for location in locations:
        print(f"Saved {location}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
