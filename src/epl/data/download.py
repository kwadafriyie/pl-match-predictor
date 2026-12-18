"""Download raw data: EPL season results from football-data.co.uk and the
next gameweek's fixtures from the Fantasy Premier League API.

Download only: files are saved as the sources provide them, with no cleaning.

Run from the repo root:
    python -m epl.data.download [--seasons N]
"""

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import requests

SEASON_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
FPL_FIXTURES_URL = "https://fantasy.premierleague.com/api/fixtures/"
RAW_DIR = Path("data/raw")
TIMEOUT_SECONDS = 30
FIXTURE_COLUMNS = ["gameweek", "kickoff_time", "home_team", "away_team"]


class DownloadError(Exception):
    """A download failed or returned something unusable. The message is
    meant to be shown to the user as-is."""


def season_code(start_year: int) -> str:
    """Return football-data.co.uk's code for a season: 2024 -> "2425"."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season_start(today: date) -> int:
    """Return the start year of the season `today` falls in.

    The season is taken to roll over on 1 August.
    """
    return today.year if today.month >= 8 else today.year - 1


def fetch(url: str) -> requests.Response:
    """GET `url`, raising DownloadError on a timeout, connection failure,
    non-200 status or empty body."""
    try:
        response = requests.get(url, timeout=TIMEOUT_SECONDS)
    except requests.Timeout:
        raise DownloadError(f"Timed out after {TIMEOUT_SECONDS}s: {url}") from None
    except requests.RequestException as exc:
        raise DownloadError(
            f"Could not connect to {url} ({type(exc).__name__})"
        ) from None
    if response.status_code != 200:
        raise DownloadError(f"{url} returned HTTP {response.status_code}")
    if not response.content.strip():
        raise DownloadError(f"{url} returned an empty response")
    return response


def fetch_json(url: str):
    """GET `url` and parse it as JSON, raising DownloadError if it isn't."""
    response = fetch(url)
    try:
        return response.json()
    except ValueError:
        raise DownloadError(f"{url} did not return valid JSON") from None


def check_season_csv(content: bytes, url: str) -> None:
    """Raise DownloadError unless `content` starts with a results CSV header.

    Catches HTML error pages that are served with status 200.
    """
    lines = content.decode("utf-8-sig", errors="replace").splitlines()
    first_line = lines[0] if lines else ""
    columns = [c.strip() for c in first_line.split(",")]
    if "HomeTeam" not in columns or "AwayTeam" not in columns:
        raise DownloadError(f"{url} did not return a results CSV")


def write_atomic(path: Path, data: bytes) -> None:
    """Write `data` to `path` via a temp file, so a failed write never
    leaves a half-written file in place of a good one."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def download_seasons(
    first: int, last: int, out_dir: Path, today: date
) -> tuple[list[Path], list[Path]]:
    """Download season CSVs for start years `first` to `last` inclusive.

    Files are saved as out_dir/E0_<code>.csv. Existing files are skipped,
    except the current season's, which is always re-downloaded.
    Stops at the first failure by raising DownloadError; files already
    downloaded are kept.

    Returns (downloaded, skipped) paths.
    """
    current = current_season_start(today)
    downloaded, skipped = [], []
    for year in range(first, last + 1):
        code = season_code(year)
        path = out_dir / f"E0_{code}.csv"
        if path.exists() and year != current:
            skipped.append(path)
            continue
        url = SEASON_URL.format(code=code)
        content = fetch(url).content
        check_season_csv(content, url)
        write_atomic(path, content)
        downloaded.append(path)
    return downloaded, skipped


def parse_next_fixtures(bootstrap: dict, fixtures: list) -> tuple[int, int, pd.DataFrame]:
    """Pick out the next gameweek's fixtures from FPL API responses.

    Returns (gameweek, season start year, fixtures table). The season is
    taken from the gameweek's deadline. Kickoff times stay in UTC as given;
    a fixture with no kickoff time yet gets an empty value.
    """
    try:
        upcoming = [e for e in bootstrap["events"] if e["is_next"]]
        if not upcoming:
            raise DownloadError(
                "FPL lists no upcoming gameweek; the season may be over"
            )
        event = upcoming[0]
        gameweek = event["id"]
        season = current_season_start(date.fromisoformat(event["deadline_time"][:10]))
        team_names = {t["id"]: t["name"] for t in bootstrap["teams"]}
        rows = [
            {
                "gameweek": gameweek,
                "kickoff_time": f["kickoff_time"],
                "home_team": team_names[f["team_h"]],
                "away_team": team_names[f["team_a"]],
            }
            for f in fixtures
            if f["event"] == gameweek
        ]
    except (KeyError, TypeError, ValueError, IndexError):
        raise DownloadError("FPL API response was not in the expected format") from None
    if not rows:
        raise DownloadError(f"FPL lists no fixtures for gameweek {gameweek}")
    table = pd.DataFrame(rows, columns=FIXTURE_COLUMNS)
    table = table.sort_values("kickoff_time", na_position="last", kind="stable")
    return gameweek, season, table.reset_index(drop=True)


def download_next_fixtures(out_dir: Path) -> Path:
    """Fetch the next gameweek's fixtures from FPL and save them as
    out_dir/fixtures_<season code>_gw<N>.csv. Returns the path."""
    bootstrap = fetch_json(FPL_BOOTSTRAP_URL)
    fixtures = fetch_json(FPL_FIXTURES_URL)
    gameweek, season, table = parse_next_fixtures(bootstrap, fixtures)
    path = out_dir / f"fixtures_{season_code(season)}_gw{gameweek}.csv"
    write_atomic(path, table.to_csv(index=False).encode("utf-8"))
    return path


def main(argv: list[str] | None = None, today: date | None = None) -> int:
    """Run both downloads. Returns 0 on success, 1 if anything failed."""
    parser = argparse.ArgumentParser(
        prog="python -m epl.data.download",
        description="Download EPL results and next gameweek's fixtures into data/raw/.",
    )
    parser.add_argument(
        "--seasons",
        type=int,
        default=10,
        help="number of completed seasons to download, plus the current one (default: 10)",
    )
    args = parser.parse_args(argv)
    if args.seasons < 0:
        parser.error("--seasons must be 0 or more")

    if not RAW_DIR.is_dir():
        print(
            f"ERROR: {RAW_DIR}/ not found. Run this from the repo root.",
            file=sys.stderr,
        )
        return 1

    today = today or date.today()
    last = current_season_start(today)
    first = last - args.seasons
    ok = True

    print(f"Seasons {season_code(first)} to {season_code(last)}...")
    try:
        downloaded, skipped = download_seasons(first, last, RAW_DIR, today)
        print(f"  downloaded {len(downloaded)}, skipped {len(skipped)} already present")
    except (DownloadError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        ok = False

    print("Next gameweek fixtures...")
    try:
        path = download_next_fixtures(RAW_DIR)
        print(f"  saved {path}")
    except (DownloadError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
