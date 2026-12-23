"""Grid search over half-life and alpha, scored by a walk-forward backtest
on a tuning season.

2025-26 and 2026-27 are held out as test seasons and cannot be tuned on.

Run from the repo root:
    python -m epl.evaluate.tune
"""

import argparse
import itertools
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from epl.evaluate.backtest import walk_forward
from epl.evaluate.metrics import brier, log_loss, rps

MATCHES_PATH = Path("data/processed/matches.parquet")
TUNING_SEASON = "2425"
OUTPUT_PATH = Path(f"reports/tuning_{TUNING_SEASON}.csv")

TEST_SEASONS = {"2526", "2627"}
HALF_LIVES = [60, 90, 120, 180, 240, 365]
ALPHAS = [0, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]
PROB_COLUMNS = ["p_home", "p_draw", "p_away"]


def score(predictions: pd.DataFrame, prob_columns=PROB_COLUMNS) -> dict:
    """RPS, log loss and Brier of `prob_columns` against the actual results."""
    probs = predictions[prob_columns].to_numpy()
    outcomes = predictions["result"].to_numpy()
    return {
        "rps": rps(probs, outcomes),
        "log_loss": log_loss(probs, outcomes),
        "brier": brier(probs, outcomes),
        "n_matches": len(predictions),
    }


def tune(
    matches: pd.DataFrame, season: str, half_lives=HALF_LIVES, alphas=ALPHAS
) -> pd.DataFrame:
    """Backtest every (half_life, alpha) pair on `season` and score it.

    Raises ValueError for a test season, and ConvergenceWarning (as an
    error) if any weekly fit fails to converge, so every score comes from
    converged fits. Returns one row per pair:
    half_life, alpha, rps, log_loss, brier, n_matches, sorted by RPS.
    """
    if season in TEST_SEASONS:
        raise ValueError(
            f"{season} is a test season ({sorted(TEST_SEASONS)}); tune on an earlier one"
        )
    rows = []
    for half_life, alpha in itertools.product(half_lives, alphas):
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            predictions = walk_forward(matches, season, half_life, alpha)
        rows.append({"half_life": half_life, "alpha": alpha, **score(predictions)})
    return pd.DataFrame(rows).sort_values("rps", kind="stable", ignore_index=True)


def main(argv: list[str] | None = None) -> int:
    """Tune on 2024-25 and save the results table as CSV."""
    parser = argparse.ArgumentParser(
        prog="python -m epl.evaluate.tune",
        description=f"Grid search half-life and alpha on {TUNING_SEASON}.",
    )
    parser.add_argument("--matches", type=Path, default=MATCHES_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)

    if not args.matches.is_file():
        print(f"ERROR: {args.matches} not found. Run this from the repo root.", file=sys.stderr)
        return 1
    matches = pd.read_parquet(args.matches)
    n_runs = len(HALF_LIVES) * len(ALPHAS)
    print(f"Tuning on {TUNING_SEASON}: {n_runs} combinations...")
    results = tune(matches, TUNING_SEASON, HALF_LIVES, ALPHAS)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results.to_string(index=False))
    print(f"Saved {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
