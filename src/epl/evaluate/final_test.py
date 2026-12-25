"""Final evaluation on the held-out test seasons, 2025-26 and 2026-27.

Uses the locked settings in epl.config. Nothing may be tuned or changed
because of these results. 2026-27 is still being played, so matches after
TEST_THROUGH are ignored; that way the command gives the same results later.

Run from the repo root:
    python -m epl.evaluate.final_test

Other settings are refused unless --allow-other-settings is given, and then
the files get different names, so the official results can't be replaced.
"""

import argparse
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from epl.config import ALPHA, HALF_LIFE_DAYS
from epl.evaluate.backtest import walk_forward
from epl.evaluate.tune import MATCHES_PATH, TEST_SEASONS, score

TEST_THROUGH = pd.Timestamp("2026-12-21")
REPORTS_DIR = Path("reports")
# Forecast name -> prefix of its _home, _draw and _away columns.
FORECASTS = {"model": "p", "naive": "base", "bet365": "bet365", "avg_close": "avg_close"}
ODDS_COLUMNS = [f"{b}_{s}" for b in ("bet365", "avg_close") for s in ("home", "draw", "away")]


def check_settings(half_life: float, alpha: float, allow_other: bool) -> bool:
    """Return whether the settings are the locked ones in epl.config.

    Raises ValueError if they aren't and `allow_other` is False.
    """
    locked = half_life == HALF_LIFE_DAYS and alpha == ALPHA
    if not locked and not allow_other:
        raise ValueError(
            f"half-life {half_life} and alpha {alpha} are not the locked settings"
            f" ({HALF_LIFE_DAYS}, {ALPHA}); use --allow-other-settings to run anyway"
        )
    return locked


def predict_test_seasons(
    matches: pd.DataFrame, half_life: float, alpha: float
) -> pd.DataFrame:
    """Walk forward through each test season up to TEST_THROUGH.

    Returns walk_forward's rows for every match, plus `scored`: False if any
    bookmaker odds are missing. Raises ValueError if the data stops before
    TEST_THROUGH, and ConvergenceWarning if any fit doesn't converge.
    """
    if matches["match_date"].max() < TEST_THROUGH:
        raise ValueError(f"the matches file stops before {TEST_THROUGH.date()}")
    matches = matches[matches["match_date"] <= TEST_THROUGH]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        tables = [walk_forward(matches, s, half_life, alpha) for s in sorted(TEST_SEASONS)]
    predictions = pd.concat(tables, ignore_index=True)
    predictions["scored"] = predictions[ODDS_COLUMNS].notna().all(axis=1)
    return predictions


def summarise(predictions: pd.DataFrame, half_life: float, alpha: float) -> pd.DataFrame:
    """Score every forecast for each season and for all seasons combined.

    Every forecast is scored on the same matches (`scored` is True), so the
    rows of one season can be compared directly.
    """
    groups = list(predictions.groupby("season")) + [("combined", predictions)]
    rows = []
    for season, group in groups:
        used = group[group["scored"]]
        if used.empty:
            raise ValueError(f"{season}: no matches with complete odds")
        for forecast, prefix in FORECASTS.items():
            columns = [f"{prefix}_{side}" for side in ("home", "draw", "away")]
            scores = score(used, columns)
            rows.append({
                "season": season,
                "forecast": forecast,
                "rps": scores["rps"],
                "log_loss": scores["log_loss"],
                "mean_p_draw": used[columns[1]].mean(),
                "actual_draw_rate": (used["result"] == "D").mean(),
                "n_matches": len(used),
                "n_skipped": len(group) - len(used),
                "half_life_days": half_life,
                "alpha": alpha,
            })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation and save both reports. Returns 0, or 1 on error."""
    parser = argparse.ArgumentParser(
        prog="python -m epl.evaluate.final_test",
        description="Evaluate the locked settings on the 2025-26 and 2026-27 test seasons.",
    )
    parser.add_argument("--half-life", type=float, default=HALF_LIFE_DAYS)
    parser.add_argument("--alpha", type=float, default=ALPHA)
    parser.add_argument(
        "--allow-other-settings",
        action="store_true",
        help="allow settings that differ from epl/config.py (saved under other names)",
    )
    args = parser.parse_args(argv)
    try:
        locked = check_settings(args.half_life, args.alpha, args.allow_other_settings)
        if not MATCHES_PATH.is_file():
            raise ValueError(f"{MATCHES_PATH} not found. Run this from the repo root.")
        matches = pd.read_parquet(MATCHES_PATH)
        predictions = predict_test_seasons(matches, args.half_life, args.alpha)
        summary = summarise(predictions, args.half_life, args.alpha)
    except (ValueError, ConvergenceWarning) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    suffix = "" if locked else f"_hl{args.half_life:g}_alpha{args.alpha:g}"
    REPORTS_DIR.mkdir(exist_ok=True)
    print(summary.to_string(index=False))
    for name, table in (("predictions", predictions), ("results", summary)):
        path = REPORTS_DIR / f"test_{name}{suffix}.csv"
        table.to_csv(path, index=False, lineterminator="\n")
        print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
