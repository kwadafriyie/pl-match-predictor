# Progress

## Finished

- **Project skeleton** (commit `4f2b883`): `epl` package in a src layout, `.venv` on Python 3.13, data folders, `.gitignore`, README stub, smoke test.
- **Data download** (commit `e8cc608`): `src/epl/data/download.py`, run with `python -m epl.data.download`.
  - Downloads football-data.co.uk season CSVs into `data/raw/E0_<code>.csv`. Finished seasons are skipped if already present; the current season is always re-downloaded.
  - Saves the next FPL gameweek to `data/raw/fixtures_<code>_gw<N>.csv` (gameweek, kickoff_time, home_team, away_team).
  - Failures give a one-line error and exit code 1, and never overwrite a good file.
  - 39 tests, all passing. HTTP is mocked and the network is blocked in tests.
  - One real run on 2026-12-17: 11 seasons and GW16 (10 fixtures) saved. A second run re-downloaded only 2026-27.
- **Results cleaning**: `src/epl/data/football_data.py`, run with `python -m epl.data.football_data`. Team names are in `src/epl/data/teams.py`.
  - Combines the season CSVs into `data/processed/matches.parquet`, with the same 23 columns for every season. Missing data stays missing.
  - Any validation problem stops the build with exit code 1 and leaves the existing file alone.
  - One real run on 2026-12-21: 3,950 matches from 11 seasons, no bad values, and one match with more shots on target than shots (2021-22).

## Decisions

- **pytest goes in an optional `dev` group**, so the Azure deployment doesn't install a test tool. Install with `pip install -e ".[dev]"`.
- **Default branch is `main`.**
- **Data covers 10 completed seasons plus the current one** (2016-17 to 2026-27). `--seasons N` changes the number of completed seasons.
- **Raw files are saved exactly as the sources give them.** Kickoff times stay in UTC and team names are not mapped. All cleaning happens in a later step.
- **The season rolls over on 1 August.**
- **The next gameweek is the one FPL flags `is_next`.**

## Unfinished or unverified

- **Real failures have only been tested with mocks.** Timeouts, non-200 responses and bad responses have never happened against the live sites.
- **Season rollover hasn't been seen live.** In early August the new season's CSV probably returns a 404 until its first match. This is expected but untested.
- **FPL's `is_next` moves at the deadline, not when matches finish.** The weekly job must run before each deadline. It isn't built yet.
- **Team names differ between sources.** All 20 current FPL names are checked, and the five that differ are in `TEAM_NAME_MAP`. A club new to the data raises an error until it is added to `teams.py`.
- **The CSV format varies by season.** 2016-17 has two-digit years and no `Time` column, 2021-22 and 2024-25 onwards start with a byte-order mark (BOM), and 2026-27 adds `HxG`/`AxG` (out of scope for v1).
- **`CLAUDE.md` is listed in `.gitignore`,** so it isn't in the repo.
- **`download.py` skips a past season even if its file is incomplete.** Fix later by re-downloading any season with fewer than 380 matches.
- **The football-data kickoff time zone is unverified.** Check it against FPL's UTC times before joining the two sources.

## Next step

Clean the FPL fixtures file: use `canonical_team_name` for team names, and settle the kickoff time zone question above before joining it to the results.
