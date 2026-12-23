import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning
from test_backtest import league

import epl.model.poisson as poisson_module
from epl.evaluate import tune as tune_module
from epl.evaluate.tune import ALPHAS, HALF_LIVES, TEST_SEASONS, score, tune

RESULT_COLUMNS = ["half_life", "alpha", "rps", "log_loss", "brier", "n_matches"]


@pytest.mark.parametrize("season", sorted(TEST_SEASONS))
def test_tune_refuses_test_seasons(season):
    with pytest.raises(ValueError, match="test season"):
        tune(league(), season, [120], [0.01])


def test_test_seasons_are_2025_26_and_2026_27():
    assert TEST_SEASONS == {"2526", "2627"}


def test_grid_values():
    assert HALF_LIVES == [60, 90, 120, 180, 240, 365]
    assert ALPHAS == [0, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03]


def test_tune_fails_if_any_fit_does_not_converge(monkeypatch):
    monkeypatch.setattr(poisson_module, "MAX_ITER", 1)
    with pytest.raises(ConvergenceWarning):
        tune(league(), "2425", [120], [0.01])


def test_tune_gives_one_row_per_combination_sorted_by_rps():
    results = tune(league(), "2425", half_lives=[60, 240], alphas=[0.001, 0.03])
    assert list(results.columns) == RESULT_COLUMNS
    assert len(results) == 4
    assert set(zip(results["half_life"], results["alpha"])) == {
        (60, 0.001), (60, 0.03), (240, 0.001), (240, 0.03),
    }  # fmt: skip
    assert results["rps"].is_monotonic_increasing
    assert (results["n_matches"] == 12).all()


def test_score_uses_the_named_columns():
    predictions = pd.DataFrame({
        "p_home": [1.0], "p_draw": [0.0], "p_away": [0.0],
        "q_home": [0.0], "q_draw": [0.0], "q_away": [1.0],
        "result": ["H"],
    })  # fmt: skip
    assert score(predictions)["rps"] == 0
    assert score(predictions, ["q_home", "q_draw", "q_away"])["rps"] == 1
    assert score(predictions)["n_matches"] == 1


def test_main_writes_csv(tmp_path, monkeypatch):
    matches_path = tmp_path / "matches.parquet"
    league().to_parquet(matches_path)
    output = tmp_path / "reports" / "tuning.csv"
    monkeypatch.setattr(tune_module, "HALF_LIVES", [120])
    monkeypatch.setattr(tune_module, "ALPHAS", [0.01, 0.03])

    assert tune_module.main(["--matches", str(matches_path), "--output", str(output)]) == 0
    saved = pd.read_csv(output)
    assert list(saved.columns) == RESULT_COLUMNS
    assert len(saved) == 2


def test_main_fails_cleanly_without_matches_file(tmp_path):
    assert tune_module.main(["--matches", str(tmp_path / "missing.parquet")]) == 1
