# Progress

Last updated 2026-12-22.

## Finished

- **Project skeleton** (commit `4f2b883`): `epl` package in a src layout, `.venv` on Python 3.13, smoke test.
- **Data download** (commit `e8cc608`): `python -m epl.data.download` saves the season CSVs and the next FPL gameweek to `data/raw/`. Last real run 2026-12-17: 11 seasons and GW16.
- **Results cleaning** (commit `dcd2618`): `python -m epl.data.football_data` combines the season CSVs into `data/processed/matches.parquet`, using the team names in `src/epl/data/teams.py`.
  - Real run on 2026-12-21: 3,950 matches from 11 seasons, no bad values. All values matched the raw CSVs in a one-off check.
- **Poisson goals model** (commit `4e53b29`): `epl.model` builds two rows per match, picks the training window, weights by time decay, fits attack/defense/home ratings, and turns expected goals into match probabilities.
  - Data refreshed 2026-12-22: 3,960 matches, last match 2026-12-21, GW17 fixtures saved.
- **Model fixes and tuning backtest** (not yet committed):
  - Home advantage is no longer shrunk by the L2 penalty; `ratings()` reports defense so higher = better.
  - `epl.evaluate.metrics` (RPS, log loss, Brier, odds to probabilities), `epl.evaluate.backtest` (weekly walk-forward), `epl.evaluate.tune` (grid search).
  - `PoissonRegressor` now runs up to `MAX_ITER = 1000` iterations; tuning stops with an error if any fit fails to converge.
  - `python -m epl.evaluate.tune` (run 2026-12-22, 48 combinations, all converged) wrote `reports/tuning_2425.csv`. Top by RPS on 2024-25: half-life 180 with alpha 0.00003 (0.200569), 0.0001 (+0.000010) and 0 (+0.000019). Earlier comparison at half-life 120 / alpha 0.0003: bet365 0.1972, average closing 0.1961, naive base rates 0.2356.
  - **Final settings not chosen yet.**
- 198 tests, all passing. They use no network and no real data files.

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

Model and evaluation:

- **Poisson regression on goals, two rows per match.** Inputs are one-hot attacking team, one-hot defending team and is_home; no dummy is dropped, and the L2 penalty makes 0 mean about league average.
- **Training window: the 3 completed seasons before the cutoff's season plus the current season before the cutoff.** Matches on the cutoff date are excluded.
- **A team with no training data is treated as league average,** with a logged warning.
- **Home advantage is effectively unpenalised.** The is_home column is multiplied by `HOME_SCALE = 10`, which makes its penalty 100 times weaker; outputs undo the scale.
- **`ratings()` reports multipliers: attack = exp(coef), defense = exp(-coef),** so higher is better for both.
- **Metrics are means over matches, lower is better.** RPS divides by 2 (outcomes - 1); log loss uses the natural log with no clipping; Brier sums over home, draw and away (range 0 to 2).
- **Bookmaker odds become probabilities by proportional normalisation** (1/odds divided by their sum).
- **Backtest refits weekly** from the season's first match date and predicts the matches in [cutoff, cutoff + 7 days).
- **Naive baseline: unweighted home/draw/away shares of the same training window.**
- **2025-26 and 2026-27 are test seasons.** `tune()` refuses them. Tuning uses 2024-25 only.
- **`reports/tuning_2425.csv` is committed** as evidence of the tuning.
- **Grid: half-life {60, 90, 120, 180, 240, 365} days x alpha {0, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03}.**
- **`max_iter` is 1000, not sklearn's 100.** The scaled home column slows lbfgs at small alpha. A test on a made-up league of real size (1,300 matches, with promotion and relegation) fails at 100 iterations and passes at 1000.

## Unfinished or unverified

- **The football-data kickoff time zone is unverified.** Check it against FPL's UTC times before joining the two sources.
- **`download.py` skips a past season even if its file is incomplete.** Fix later by re-downloading any season with fewer than 380 matches. Until then, the cleaning step stops with an error.
- **A club new to the data must be added to `teams.py` by hand**, which may be needed each August.
- **Bad-value handling has only been tested with made-up data**, because the real files have no bad values.
- **Download failures have only been tested with mocks**, and the August season rollover hasn't been seen live.
- **The weekly job isn't built.** It must run before each FPL deadline, because `is_next` moves at the deadline.
- **Bet365's margin rises from about 3% to 5.5% in 2019-20.** Normalise the implied probabilities before using them as a benchmark.
- **`CLAUDE.md` is in `.gitignore`,** so it isn't in the repo.
- **The top alphas (0 to 0.0003 at half-life 180) are within 0.00003 RPS of each other,** which is too small to separate on one season.
- **At alpha 0 the ratings' overall level is not pinned down** (no dropped dummy, no penalty), so "league average" for an unknown team is arbitrary. Predictions for known teams are unaffected.
- **At small alpha, a team with few matches gets an extreme rating.** At cutoff 2026-12-26, Hull (16 matches, all 2026-27) rank 2nd for defense.
- **Ratings are centred over every team in the window, including relegated ones,** so the current 20 average about 1.12 for defense, not 1.
- **The model under-predicts draws:** mean p_draw 0.218 vs an actual 0.245 in 2024-25 (bookmakers about 0.23).
- **Ipswich (2024-25) and any club with no data in the window are treated as average** until they've played; a promoted team is probably weaker than average.
- **Leakage is tested on synthetic data only** (train_last_date < match_date, and changing later results leaves earlier predictions unchanged).

## Next step

Choose the final half-life and alpha from `reports/tuning_2425.csv`. Then clean the FPL fixtures file: use `canonical_team_name` for team names, and settle the kickoff time zone before joining it to the results.
