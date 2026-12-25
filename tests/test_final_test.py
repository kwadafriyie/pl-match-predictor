import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from test_backtest import league

import epl.model.poisson as poisson_module
from epl.config import ALPHA, HALF_LIFE_DAYS
from epl.evaluate import final_test
from epl.evaluate.final_test import check_settings, predict_test_seasons, summarise


def test_league():
    """The made-up league, moved so its seasons are 2025-26 and 2026-27."""
    matches = league()
    matches["season"] = matches["season"].map({"2324": "2526", "2425": "2627"})
    matches["match_date"] += pd.DateOffset(years=2)
    later = matches.iloc[[-1]].assign(
        match_date=pd.Timestamp("2026-12-26"), home_team="Alpha", away_team="Bravo"
    )
    earlier = matches.iloc[:12].assign(season="2425")
    earlier["match_date"] -= pd.DateOffset(years=1)
    return pd.concat([earlier, matches, later], ignore_index=True)


test_league.__test__ = False  # a helper, not a test


def test_locked_settings_are_accepted():
    assert check_settings(HALF_LIFE_DAYS, ALPHA, allow_other=False) is True


@pytest.mark.parametrize("half_life, alpha", [(120, ALPHA), (HALF_LIFE_DAYS, 0.001)])
def test_other_settings_need_the_flag(half_life, alpha):
    with pytest.raises(ValueError, match="not the locked settings"):
        check_settings(half_life, alpha, allow_other=False)
    assert check_settings(half_life, alpha, allow_other=True) is False


def test_predicts_test_seasons_up_to_the_end_date():
    out = predict_test_seasons(test_league(), 180, 0.01)
    assert out["season"].value_counts().to_dict() == {"2526": 12, "2627": 12}
    assert out["match_date"].max() <= final_test.TEST_THROUGH
    assert (out["train_last_date"] < out["match_date"]).all()
    assert out["scored"].all()


def test_data_that_stops_too_early_is_an_error():
    matches = test_league()
    with pytest.raises(ValueError, match="stops before"):
        predict_test_seasons(matches[matches["match_date"] < "2026-12-01"], 180, 0.01)


def test_fit_that_does_not_converge_is_an_error(monkeypatch):
    monkeypatch.setattr(poisson_module, "MAX_ITER", 1)
    with pytest.raises(ConvergenceWarning):
        predict_test_seasons(test_league(), 180, 0.01)


def test_match_missing_any_odds_is_skipped_for_every_forecast():
    matches = test_league()
    first = matches.index[matches["season"] == "2526"][0]
    matches.loc[first, "avg_close_draw"] = np.nan
    summary = summarise(predict_test_seasons(matches, 180, 0.01), 180, 0.01)
    counts = summary.groupby("season")[["n_matches", "n_skipped"]].agg(["min", "max"])
    assert counts.loc["2526"].tolist() == [11, 11, 1, 1]
    assert counts.loc["2627"].tolist() == [12, 12, 0, 0]
    assert counts.loc["combined"].tolist() == [23, 23, 1, 1]
    assert summary[["rps", "log_loss"]].notna().all().all()


def test_summary_values():
    """Two matches: the model is certain and right, the rest say 1/3 each."""
    table = pd.DataFrame({
        "season": ["2526", "2627"], "result": ["H", "D"], "scored": [True, True],
        "p_home": [1.0, 0.0], "p_draw": [0.0, 1.0], "p_away": [0.0, 0.0],
    })  # fmt: skip
    for prefix in ["base", "bet365", "avg_close"]:
        for side in ["home", "draw", "away"]:
            table[f"{prefix}_{side}"] = 1 / 3
    summary = summarise(table, 180, 0.0003).set_index(["season", "forecast"])
    assert len(summary) == 12
    model = summary.loc[("combined", "model")]
    assert model["rps"] == 0
    assert model["mean_p_draw"] == 0.5
    assert model["actual_draw_rate"] == 0.5
    assert model["n_matches"] == 2
    # RPS of 1/3 each: (4/9 + 1/9) / 2 for a home win, (1/9 + 1/9) / 2 for a draw.
    assert summary.loc[("2526", "naive"), "rps"] == pytest.approx(5 / 18)
    assert summary.loc[("2627", "naive"), "rps"] == pytest.approx(1 / 9)
    assert summary.loc[("combined", "bet365"), "log_loss"] == pytest.approx(np.log(3))


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A temp working folder holding a made-up matches file."""
    monkeypatch.chdir(tmp_path)
    path = tmp_path / final_test.MATCHES_PATH
    path.parent.mkdir(parents=True)
    test_league().to_parquet(path)
    return tmp_path


def report_names(repo):
    return sorted(p.name for p in (repo / "reports").glob("*"))


def test_main_writes_both_reports(repo):
    assert final_test.main([]) == 0
    assert report_names(repo) == ["test_predictions.csv", "test_results.csv"]
    assert len(pd.read_csv(repo / "reports/test_predictions.csv")) == 24
    assert len(pd.read_csv(repo / "reports/test_results.csv")) == 12


def test_main_refuses_other_settings(repo, capsys):
    assert final_test.main(["--alpha", "0.01"]) == 1
    assert capsys.readouterr().err.startswith("ERROR: half-life 180 and alpha 0.01")
    assert report_names(repo) == []


def test_main_keeps_other_settings_out_of_the_official_files(repo):
    assert final_test.main(["--alpha", "0.01", "--allow-other-settings"]) == 0
    assert report_names(repo) == [
        "test_predictions_hl180_alpha0.01.csv", "test_results_hl180_alpha0.01.csv",
    ]  # fmt: skip


def test_main_without_matches_file_is_an_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert final_test.main([]) == 1
    assert "Run this from the repo root" in capsys.readouterr().err
