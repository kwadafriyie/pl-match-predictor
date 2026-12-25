# Progress

Dates are UTC.

Last updated 2026-12-25.

## Finished

- **Project skeleton** (commit `4f2b883`): `epl` package in a src layout, `.venv` on Python 3.13, smoke test.
- **Data download** (commit `e8cc608`): `python -m epl.data.download` saves the season CSVs and the next FPL gameweek to `data/raw/`. Last real run 2026-12-24 (as part of `epl.jobs.predict`): 11 seasons and GW17.
- **Results cleaning** (commit `dcd2618`): `python -m epl.data.football_data` combines the season CSVs into `data/processed/matches.parquet`, using the team names in `src/epl/data/teams.py`.
  - Real run on 2026-12-21: 3,950 matches from 11 seasons, no bad values. All values matched the raw CSVs in a one-off check.
- **Poisson goals model** (commit `4e53b29`): `epl.model` builds two rows per match, picks the training window, weights by time decay, fits attack/defense/home ratings, and turns expected goals into match probabilities.
  - Data refreshed 2026-12-22: 3,960 matches, last match 2026-12-21, GW17 fixtures saved.
- **Model fixes and tuning backtest** (commit `7b9a39b`):
  - Home advantage is no longer shrunk by the L2 penalty; `ratings()` reports defense so higher = better.
  - `epl.evaluate.metrics` (RPS, log loss, Brier, odds to probabilities), `epl.evaluate.backtest` (weekly walk-forward), `epl.evaluate.tune` (grid search).
  - `PoissonRegressor` now runs up to `MAX_ITER = 1000` iterations; tuning stops with an error if any fit fails to converge.
  - `python -m epl.evaluate.tune` (run 2026-12-22, 48 combinations, all converged) wrote `reports/tuning_2425.csv`. Top by RPS on 2024-25: half-life 180 with alpha 0.00003 (0.200569), 0.0001 (+0.000010) and 0 (+0.000019). Earlier comparison at half-life 120 / alpha 0.0003: bet365 0.1972, average closing 0.1961, naive base rates 0.2356.
- **Weekly predict command** (commit `31264ab`): `python -m epl.jobs.predict --expect-gameweek N` refreshes the data, fits the model, predicts the next gameweek and saves a timestamped CSV.
  - `epl.config` holds the final settings, `epl.data.fpl` cleans the FPL fixtures, `epl.storage` decides where files go.
  - Real run 2026-12-24 20:03 UTC: 10 GW17 fixtures, saved to `predictions/2627/gw17/predictions_20261224T200323Z.csv`. Trained on 1,300 matches, last result 2026-12-21.
  - 2024-25 with the final settings, RPS / log loss over all 380 matches: model 0.2006 / 0.9775, naive 0.2356 / 1.0822, bet365 0.1972 / 0.9708, average closing 0.1961 / 0.9667. From week 5 (350 matches): 0.2039 / 0.9873, 0.2349 / 1.0812, 0.2006 / 0.9814, 0.1991 / 0.9767.
- **Final test evaluation** (commit `14d8d71`): `python -m epl.evaluate.final_test`, run once on 2026-12-25 with the locked settings. Wrote `reports/test_predictions.csv` and `reports/test_results.csv`. No matches skipped; every fit converged.

  | RPS / log loss  | 2025-26 (380)   | 2026-27 to 21 Dec (160) | Combined (540)  |
  | --------------- | --------------- | ----------------------- | --------------- |
  | Model           | 0.2102 / 1.0379 | 0.2053 / 1.0332         | 0.2087 / 1.0365 |
  | Naive           | 0.2278 / 1.0841 | 0.2235 / 1.0857         | 0.2266 / 1.0846 |
  | Bet365          | 0.2057 / 1.0185 | 0.2067 / 1.0297         | 0.2060 / 1.0219 |
  | Average closing | 0.2045 / 1.0118 | 0.2060 / 1.0306         | 0.2049 / 1.0174 |
  - The model clearly beats naive (combined RPS gap 0.0178, standard error 0.0053). It trails the bookmakers by 0.003 to 0.004 combined, about one standard error, so these matches can't separate them. Its slightly lower RPS than the bookmakers in 2026-27 is well within noise.
  - Mean p_draw vs actual draw rate: 0.237 vs 0.274 (2025-26), 0.239 vs 0.294 (2026-27).

- **Readable predictions** (commit `fe0b9a4`): `python -m epl.jobs.render <predictions CSV>` writes a Markdown copy next to the CSV and replaces `predictions/latest.md`. `epl.jobs.predict` now does this after saving the CSV and prints the page.
  - Rendered the GW17 CSV on 2026-12-25; the CSV itself is unchanged.
  - A footnote under the table explains why the likeliest score and the bolded outcome can differ.
- **README** (commit `1f7b494`): results, how it works, quick start, commands, configuration, troubleshooting and roadmap.
  - Checked on 2026-12-25: the result tables match `reports/test_results.csv`, the flags match `--help`, and the Windows quick start works in a fresh copy (install, predict, tests). The macOS/Linux steps haven't been tried.
- 274 tests, all passing. They use no network and no real data files.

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
- **The test seasons have been used.** No setting or code may be changed because of the final test results; a later model needs new, unseen matches for its own test.
- **The final test ignores matches after 2026-12-21** (`TEST_THROUGH`), so rerunning it later gives the same results.
- **The final test refuses settings other than `config.py`'s** unless `--allow-other-settings` is given, and then saves under different file names.
- **Every forecast is scored on the same matches:** one missing either bookmaker's odds is skipped for all of them.

Predictions:

- **Final settings: half-life 180 days, alpha 0.0003** (`src/epl/config.py`). The top settings tie within noise; a nonzero alpha gives unique ratings and a little shrinkage.
- **Results join to fixtures on (season, home_team, away_team), never on kickoff time.** The football-data time zone isn't needed for this.
- **Cutoff is the UTC date of the gameweek's first kickoff.** Matches on that date are not trained on.
- **The command refuses to run once a fixture has kicked off.** `--force` overrides this and is recorded as `forced=true`; the column is always present.
- **`--expect-gameweek N` stops the run if FPL's next gameweek isn't N**, so a run after the deadline can't silently predict the following gameweek.
- **A failed download, failed cleaning or a fit that doesn't converge stops the run.** Results more than 10 days older than the cutoff only cause a warning.
- **`predictions/` is tracked in git**, and existing files are never overwritten. Push before kickoff: local commit dates can be edited, so the push is the stronger evidence.
- **The CSV is the official record; the Markdown is only a view of it.** `predict` saves the CSV first, so a rendering failure can't lose it.
- **`latest.md` shows the last file rendered,** so rendering an old CSV by hand puts that gameweek there.
- **Kickoffs are shown in UK time; percentages are rounded separately,** so a row can add up to 99% or 101%. The bold outcome is chosen before rounding.
- **`tzdata` is a direct dependency**, because Windows has no time zone data of its own.
- **`EPL_STORAGE_ROOT` sets where predictions are saved** (default `predictions/`).

## Unfinished or unverified

- **The football-data kickoff time zone is unverified.** Not needed for the join, but check it before using those times for anything else.
- **`download.py` skips a past season even if its file is incomplete.** Fix later by re-downloading any season with fewer than 380 matches. Until then, the cleaning step stops with an error.
- **A club new to the data must be added to `teams.py` by hand**, which may be needed each August.
- **Bad-value handling has only been tested with made-up data**, because the real files have no bad values.
- **Download failures have only been tested with mocks**, and the August season rollover hasn't been seen live.
- **The predict command isn't scheduled yet.** It must run before each FPL deadline, because `is_next` moves at the deadline.
- **Bet365's margin rises from about 3% to 5.5% in 2019-20.** Normalise the implied probabilities before using them as a benchmark.
- **`CLAUDE.md` is in `.gitignore`,** so it isn't in the repo.
- **The top alphas (0 to 0.0003 at half-life 180) are within 0.00003 RPS of each other,** which is too small to separate on one season.
- **At alpha 0 the ratings' overall level is not pinned down** (no dropped dummy, no penalty), so "league average" for an unknown team is arbitrary. Predictions for known teams are unaffected.
- **At small alpha, a team with few matches gets an extreme rating.** At cutoff 2026-12-26, Hull (16 matches, all 2026-27) rank 2nd for defense.
- **Hull v Liverpool in GW17 shows this:** at the final settings Hull still rank 2nd of the current 20 for defense (1.54), and the model makes them favourites (43% / 28% / 29%).
- **Ratings are centred over every team in the window, including relegated ones,** so the current 20 average about 1.12 for defense, not 1.
- **The model under-predicts draws:** mean p_draw 0.218 vs an actual 0.245 in 2024-25 (bookmakers about 0.23). The test seasons show the same (0.238 vs 0.280 combined; bookmakers about 0.245).
- **Ipswich (2024-25) and any club with no data in the window are treated as average** until they've played; a promoted team is probably weaker than average.
- **Leakage is tested on synthetic data only** (train_last_date < match_date, and changing later results leaves earlier predictions unchanged).

- **The README's GW17 table and result tables are typed in,** so they don't update by themselves; `predictions/latest.md` does.

## Next step

1. After GW17 finishes (27 Dec), score the saved predictions against
   the results (join on season, home_team, away_team) and add an
   Actual column to the GW17 view.
2. Azure: Student Pack benefits expected around 27 Dec. Deploy the
   predict job and a simple page on Azure Container Apps. If it isn't
   working by end of 28 Dec, fall back to GitHub Actions (schedule) +
   GitHub Pages (page).
3. Schedule the predict command to run before each FPL deadline.
