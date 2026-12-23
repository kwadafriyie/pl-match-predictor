import math

import numpy as np
import pytest

from epl.evaluate.metrics import brier, log_loss, odds_to_probs, rps

UNIFORM = [1 / 3, 1 / 3, 1 / 3]


# --- rps --------------------------------------------------------------------


def test_rps_is_0_for_a_certain_correct_forecast():
    assert rps([[1, 0, 0], [0, 1, 0], [0, 0, 1]], ["H", "D", "A"]) == 0


def test_rps_is_1_for_certain_home_when_away_won():
    # Cumulative forecast (1, 1) vs outcome (0, 0): (1 + 1) / 2 = 1.
    assert rps([[1, 0, 0]], ["A"]) == pytest.approx(1.0)


def test_rps_uniform_forecast_by_hand():
    # Cumulative forecast (1/3, 2/3).
    # Home: outcome (1, 1) -> ((2/3)^2 + (1/3)^2) / 2 = 5/18
    # Draw: outcome (0, 1) -> ((1/3)^2 + (1/3)^2) / 2 = 1/9
    assert rps([UNIFORM], ["H"]) == pytest.approx(5 / 18)
    assert rps([UNIFORM], ["D"]) == pytest.approx(1 / 9)
    assert rps([UNIFORM, UNIFORM], ["H", "D"]) == pytest.approx((5 / 18 + 1 / 9) / 2)


def test_rps_punishes_a_far_miss_more_than_a_near_miss():
    # Away won. Predicting a draw is closer than predicting a home win.
    assert rps([[0, 1, 0]], ["A"]) < rps([[1, 0, 0]], ["A"])


def test_rps_worked_example():
    # Forecast (0.5, 0.3, 0.2), draw happened.
    # Cumulative forecast (0.5, 0.8), outcome (0, 1) -> (0.25 + 0.04) / 2 = 0.145
    assert rps([[0.5, 0.3, 0.2]], ["D"]) == pytest.approx(0.145)


# --- log_loss ---------------------------------------------------------------


def test_log_loss_by_hand():
    # -ln(0.5) and -ln(0.25), averaged.
    probs = [[0.5, 0.3, 0.2], [0.25, 0.25, 0.5]]
    assert log_loss(probs, ["H", "D"]) == pytest.approx((math.log(2) + math.log(4)) / 2)


def test_log_loss_is_infinite_when_the_result_had_probability_0():
    assert log_loss([[1, 0, 0]], ["A"]) == math.inf


# --- brier ------------------------------------------------------------------


def test_brier_by_hand():
    # Forecast (0.5, 0.3, 0.2), home won: 0.25 + 0.09 + 0.04 = 0.38
    assert brier([[0.5, 0.3, 0.2]], ["H"]) == pytest.approx(0.38)


def test_brier_ranges_from_0_to_2():
    assert brier([[0, 0, 1]], ["A"]) == 0
    assert brier([[1, 0, 0]], ["A"]) == pytest.approx(2.0)


def test_brier_uniform_is_two_thirds():
    # (2/3)^2 + (1/3)^2 + (1/3)^2 = 6/9
    assert brier([UNIFORM], ["D"]) == pytest.approx(2 / 3)


# --- input checks -----------------------------------------------------------


@pytest.mark.parametrize("metric", [rps, log_loss, brier])
def test_metrics_reject_bad_input(metric):
    with pytest.raises(ValueError):
        metric([[0.5, 0.5]], ["H"])  # wrong shape
    with pytest.raises(ValueError):
        metric([UNIFORM], ["H", "A"])  # length mismatch
    with pytest.raises(ValueError):
        metric([UNIFORM], ["X"])  # unknown outcome


# --- odds_to_probs ----------------------------------------------------------


def test_odds_without_margin_are_just_inverted():
    assert odds_to_probs(2.0, 4.0, 4.0).tolist() == [[0.5, 0.25, 0.25]]


def test_odds_margin_is_removed_proportionally():
    # 1/1.9 + 1/3.6 + 1/4.2 = 0.5263 + 0.2778 + 0.2381 = 1.0422 (4.2% margin)
    probs = odds_to_probs(1.9, 3.6, 4.2)[0]
    total = 1 / 1.9 + 1 / 3.6 + 1 / 4.2
    assert probs == pytest.approx([1 / 1.9 / total, 1 / 3.6 / total, 1 / 4.2 / total])
    assert probs.sum() == pytest.approx(1.0)


def test_odds_to_probs_on_arrays_with_a_missing_value():
    probs = odds_to_probs(np.array([2.0, np.nan]), np.array([4.0, 3.0]), np.array([4.0, 3.0]))
    assert probs.shape == (2, 3)
    assert probs[0].tolist() == [0.5, 0.25, 0.25]
    assert np.isnan(probs[1]).all()
