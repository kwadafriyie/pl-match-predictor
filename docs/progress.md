# Progress

Last updated 2026-12-21.

## Finished

- **Project skeleton** (commit `4f2b883`): `epl` package in a src layout, `.venv` on Python 3.13, smoke test.
- **Data download** (commit `e8cc608`): `python -m epl.data.download` saves the season CSVs and the next FPL gameweek to `data/raw/`. Last real run 2026-12-17: 11 seasons and GW16.
- **Results cleaning** (commit `dcd2618`): `python -m epl.data.football_data` combines the season CSVs into `data/processed/matches.parquet`, using the team names in `src/epl/data/teams.py`.
  - Real run on 2026-12-21: 3,950 matches from 11 seasons, no bad values. All values matched the raw CSVs in a one-off check.
- 119 tests, all passing. They use no network and no real data files.

## Decisions

Setup and download:

- **pytest is in an optional `dev` group**, so the Azure deployment doesn't install it. Install with `pip install -e ".[dev]"`.
- **Data covers 10 completed seasons plus the current one** (2016-17 to 2026-27). The season rolls over on 1 August.
- **Raw files are saved exactly as the sources give them.** All cleaning happens in a later step.
- **The next gameweek is the one FPL flags `is_next`.**

Cleaning:

- **football-data spellings are the canonical team names.** Unknown names raise an error, so a misspelling can't become a new club.
- **Odds kept: Bet365 and average closing.** Bet365 covers every match; average closing starts in 2019-20. Pinnacle is dropped because it is blank from 17 January 2026 and gone in 2026-27.
- **xG is stored but not used by the v1 model.** Only 2026-27 has it.
- **Missing data stays missing, never estimated.** Bad dates, teams, goals or results stop the build; bad shots, xG, odds or kickoff times become missing and are counted.
- **More shots on target than shots is a warning, not an error.** One 2021-22 match has this.
- **Completed seasons need exactly 20 teams and 380 matches.** The current season may have fewer than 20 teams only before its 20th match, because not every team has played by then.
- **Output is Parquet**, because it keeps dtypes that CSV would lose.

## Unfinished or unverified

- **The football-data kickoff time zone is unverified.** Check it against FPL's UTC times before joining the two sources.
- **`download.py` skips a past season even if its file is incomplete.** Fix later by re-downloading any season with fewer than 380 matches. Until then, the cleaning step stops with an error.
- **A club new to the data must be added to `teams.py` by hand**, which may be needed each August.
- **Bad-value handling has only been tested with made-up data**, because the real files have no bad values.
- **Download failures have only been tested with mocks**, and the August season rollover hasn't been seen live.
- **The weekly job isn't built.** It must run before each FPL deadline, because `is_next` moves at the deadline.
- **Bet365's margin rises from about 3% to 5.5% in 2019-20.** Normalise the implied probabilities before using them as a benchmark.
- **`CLAUDE.md` is in `.gitignore`,** so it isn't in the repo.

## Next step

Clean the FPL fixtures file: use `canonical_team_name` for team names, and settle the kickoff time zone before joining it to the results.
