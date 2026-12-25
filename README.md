# PL Match Predictor

An end-to-end pipeline that predicts Premier League matches for the next gameweek. It downloads the latest results and fixtures, retrains a model on that fresh data, and saves the chance of a home win, draw or away win for every match, along with the likeliest score, expected goals, and the chances of over 2.5 goals and of both teams scoring.

## Results

These are scores on two seasons that were held out while the model was being tuned: 2025-26, and 2026-27 up to 21 December 2026. That is 540 matches in total. **Lower is better** for both scores.

**Ranked Probability Score (RPS)**

| | 2025-26 (380 matches) | 2026-27 so far (160) | Combined (540) |
|---|--:|--:|--:|
| **Model** | 0.2102 | 0.2053 | **0.2087** |
| Naive baseline | 0.2278 | 0.2235 | 0.2266 |
| Bet365 | 0.2057 | 0.2067 | 0.2060 |
| Average closing odds | 0.2045 | 0.2060 | 0.2049 |

**Log loss**

| | 2025-26 (380 matches) | 2026-27 so far (160) | Combined (540) |
|---|--:|--:|--:|
| **Model** | 1.0379 | 1.0332 | **1.0365** |
| Naive baseline | 1.0841 | 1.0857 | 1.0846 |
| Bet365 | 1.0185 | 1.0297 | 1.0219 |
| Average closing odds | 1.0118 | 1.0306 | 1.0174 |

Both scores compare the predicted chances with what happened. RPS also takes into account how far off a prediction was: if the away team wins, predicting a draw costs less than predicting a home win. The naive baseline gives every match the same chances, based on how often home wins, draws and away wins happened in past matches. The bookmakers' odds are turned into chances with their profit margin removed.

- **The model clearly beats the naive baseline.**
- **It trails the bookmakers by about 0.003 to 0.004 RPS** overall. That is too close to call on 540 matches.
- **2024-25 was used for tuning only.** The model's validation RPS there was 0.2006.
- **Known limitation: it under-predicts draws.** It gives them about 24% on average, but 27% (2025-26) and 29% (2026-27) of matches were draws. A Dixon-Coles adjustment is the planned fix.

The full numbers are in [`reports/test_results.csv`](reports/test_results.csv).

### Latest predictions

**Latest predictions: [predictions/latest.md](predictions/latest.md)**

The first live example is Gameweek 17 of 2026-27, predicted on 24 December 2026, before any of the matches kicked off:

| Kickoff (UK) | Match | Home | Draw | Away | Likeliest | xG | Over 2.5 | BTTS |
|---|---|--:|--:|--:|:-:|:-:|--:|--:|
| Sat 26 Dec 12:30 | Aston Villa v Leeds | **41%** | 27% | 33% | 1-1 | 1.4–1.2 | 46% | 51% |
| Sat 26 Dec 15:00 | Everton v Sunderland | **46%** | 29% | 26% | 1-0 | 1.3–0.9 | 37% | 43% |
| Sat 26 Dec 15:00 | Fulham v Brighton | 21% | 27% | **52%** | 0-1 | 0.8–1.4 | 39% | 43% |
| Sat 26 Dec 15:00 | Ipswich v Brentford | 14% | 18% | **68%** | 1-2 | 1.0–2.4 | 67% | 58% |
| Sat 26 Dec 15:00 | Tottenham v Bournemouth | 36% | 27% | **37%** | 1-1 | 1.2–1.2 | 44% | 50% |
| Sat 26 Dec 17:30 | Hull v Liverpool | **43%** | 28% | 29% | 1-1 | 1.3–1.0 | 40% | 46% |
| Sat 26 Dec 20:00 | Newcastle v Man City | 31% | 23% | **46%** | 1-1 | 1.4–1.7 | 60% | 62% |
| Sun 27 Dec 14:00 | Coventry v Chelsea | 21% | 19% | **60%** | 1-2 | 1.4–2.4 | 73% | 68% |
| Sun 27 Dec 16:30 | Man United v Nott'm Forest | **40%** | 25% | 35% | 1-1 | 1.5–1.4 | 56% | 59% |
| Sun 27 Dec 19:00 | Crystal Palace v Arsenal | 13% | 19% | **68%** | 0-2 | 0.9–2.2 | 59% | 51% |

Likeliest score is the single most probable result; win percentages add up all winning scores, so they can differ.

*xG* is the number of goals the model expects each team to score. *BTTS* means both teams to score.

## How it works

```
download -> clean -> fit -> predict -> save
```

- **Download:** gets match results and betting odds from [football-data.co.uk](https://www.football-data.co.uk/), and the next gameweek's fixtures from the [Fantasy Premier League](https://fantasy.premierleague.com/) (FPL) API.
- **Clean and validate:** combines every season into one table with one spelling per club. Unknown teams, duplicate matches, or scores that don't match the result stop the run.
- **Fit:** a scikit-learn Poisson regression gives each team an attack and a defense rating, plus a home advantage. It trains on the last three completed seasons and the current one.
- **Time decay and regularization:** a match's weight halves every 180 days, so recent form counts more. A small penalty pulls ratings slightly toward the average.
- **Walk-forward evaluation:** the model is refitted for each week of a past season using only earlier matches, then scored on that week. It never sees the future.
- **Predict and save:** expected goals become a probability for every score, and those add up to the win, draw and goals chances. Each run saves a new timestamped file.

## Quick start

You need [Git](https://git-scm.com/) and [Python](https://www.python.org/downloads/) 3.13 or newer. The project is developed and tested on Windows 11.

**1. Get the code**

```
git clone https://github.com/kwadafriyie/pl-match-predictor.git
cd pl-match-predictor
```

**2. Create and activate a virtual environment**

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS/Linux (bash):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

If PowerShell says that running scripts is disabled, run this and then activate again. It only affects the current window:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
```

**3. Install**

```
python -m pip install -e ".[dev]"
```

**4. Predict the next gameweek**

```
python -m epl.jobs.predict
```

This downloads the data, fits the model, prints the predictions and saves them in `predictions/`.

## Commands

Run every command from the repo root with the virtual environment active. Add `--help` to any `python -m epl...` command to see its options. `epl.jobs.predict` downloads and cleans the data itself, so you don't need to run the first two commands before it.

### Download the data

```
python -m epl.data.download
```

Downloads season results and the next gameweek's fixtures. Past seasons that are already on disk are skipped; the current season is always downloaded again.

| Flag | What it does |
|---|---|
| `--seasons SEASONS` | Number of completed seasons to download, plus the current one (default: 10) |

**Writes:** `data/raw/E0_<season>.csv` and `data/raw/fixtures_<season>_gw<N>.csv`. Seasons are written as four digits, so `2627` means 2026-27.

### Clean the results

```
python -m epl.data.football_data
```

Combines the season files into one checked table. It has no flags.

**Writes:** `data/processed/matches.parquet`

### Predict the next gameweek

```
python -m epl.jobs.predict --expect-gameweek 18
```

Downloads and cleans the data, fits the model on matches played before the gameweek's first match day, and predicts every fixture.

| Flag | What it does |
|---|---|
| `--expect-gameweek N` | Stops with an error if FPL's next gameweek isn't `N` |
| `--force` | Predicts even if a match has already kicked off, and records `forced=true` in the file |

**Run it before the FPL deadline**, which is normally 90 minutes before the gameweek's first kickoff. At the deadline, FPL moves its "next gameweek" on by one, so a late run would predict the following gameweek instead. `--expect-gameweek` protects you from that.

Without `--force`, the command refuses to run once any match in the gameweek has kicked off, because those would no longer be real predictions.

**Writes:**

- `predictions/<season>/gw<NN>/predictions_<UTC time>.csv`: the official record, never overwritten
- the same file name ending in `.md`: a readable copy
- `predictions/latest.md`: replaced on every run

### Tune the model

```
python -m epl.evaluate.tune
```

Tries 48 combinations of the two model settings on 2024-25 and ranks them by RPS. It needs the cleaned matches file, so run the download and clean commands first. It doesn't change the settings the model uses.

| Flag | What it does |
|---|---|
| `--matches MATCHES` | Matches file to read (default: `data/processed/matches.parquet`) |
| `--output OUTPUT` | Where to save the results (default: `reports/tuning_2425.csv`, which is replaced) |

**Writes:** `reports/tuning_2425.csv`

### Run the tests

```
python -m pytest
```

Runs the test suite. The tests use made-up data and no internet connection, and leave nothing in the project's data folders.

## Configuration and outputs

**Model settings** are in [`src/epl/config.py`](src/epl/config.py): a half-life of 180 days (`HALF_LIFE_DAYS`) and a regularization strength of 0.0003 (`ALPHA`).

**`EPL_STORAGE_ROOT`** is an optional environment variable that sets the folder predictions are saved in. The default is `predictions/`.

```powershell
$env:EPL_STORAGE_ROOT = "C:\my-predictions"   # PowerShell
```

```bash
export EPL_STORAGE_ROOT="$HOME/my-predictions"  # bash
```

| Folder | What's in it | Tracked in git? |
|---|---|---|
| `data/raw/` | Downloaded files, exactly as the sources provide them | No |
| `data/processed/` | The cleaned table of matches | No |
| `predictions/` | Predictions for each gameweek, plus `latest.md` | Yes |
| `reports/` | Tuning and test results | Yes |

Predictions are tracked so that pushing them before kickoff shows they were made in advance.

## Troubleshooting

| Problem | Fix |
|---|---|
| `data/raw/ not found` or `Run this from the repo root` | Go to the `pl-match-predictor` folder and run the command again. |
| `FPL's next gameweek is 18, not 17` | The FPL deadline has passed, so gameweek 17 can no longer be predicted. Use the new number for the next gameweek. |
| `2526: 370 matches, expected 380` (or similar, for a past season) | The file was downloaded before that season ended. Delete `data/raw/E0_<season>.csv` and run the download command again. |
| `unknown team name` | Usually a newly promoted club or a new spelling. Add it to [`src/epl/data/teams.py`](src/epl/data/teams.py): new clubs go in `CANONICAL_TEAM_NAMES`, other spellings in `TEAM_NAME_MAP`. |

## Roadmap

- **Azure deployment**, with a job that runs the predictions on a schedule
- **Website** to show the predictions
- **Dixon-Coles adjustment** to fix the under-predicted draws
- **Expected goals (xG) data** as a model input
- **Player availability**, such as injuries and suspensions

## Built with AI tools

I built this project with help from Claude. [`docs/ai_tools_log.md`](docs/ai_tools_log.md) records how I used it, where it helped, and where I had to check or correct it.
