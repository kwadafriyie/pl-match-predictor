import numpy as np
import pytest

from epl.model.probabilities import match_probabilities, scoreline_matrix

XG_PAIRS = [(1.5, 1.1), (0.3, 2.8), (1.2, 1.2), (4.0, 0.2)]


@pytest.mark.parametrize("home_xg, away_xg", XG_PAIRS)
def test_scoreline_matrix_is_11_by_11_and_sums_to_1(home_xg, away_xg):
    matrix = scoreline_matrix(home_xg, away_xg)
    assert matrix.shape == (11, 11)
    assert matrix.sum() == pytest.approx(1.0)
    assert (matrix >= 0).all()


def test_scoreline_matrix_cell_is_product_of_poisson_probabilities():
    # Low xg, so almost no probability is lost above 10 goals.
    matrix = scoreline_matrix(1.0, 0.5)
    p_home_1 = np.exp(-1.0) * 1.0
    p_away_0 = np.exp(-0.5)
    assert matrix[1, 0] == pytest.approx(p_home_1 * p_away_0, rel=1e-6)


def test_scoreline_matrix_respects_max_goals():
    assert scoreline_matrix(1.0, 1.0, max_goals=5).shape == (6, 6)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_scoreline_matrix_rejects_bad_xg(bad):
    with pytest.raises(ValueError):
        scoreline_matrix(bad, 1.0)
    with pytest.raises(ValueError):
        scoreline_matrix(1.0, bad)


@pytest.mark.parametrize("home_xg, away_xg", XG_PAIRS)
def test_outcome_probabilities_sum_to_1_and_all_lie_in_0_1(home_xg, away_xg):
    probs = match_probabilities(home_xg, away_xg)
    assert probs["p_home"] + probs["p_draw"] + probs["p_away"] == pytest.approx(1.0)
    for key in ["p_home", "p_draw", "p_away", "p_over_2_5", "p_btts", "most_likely_score_prob"]:
        assert 0.0 <= probs[key] <= 1.0


def test_equal_xg_gives_equal_home_and_away_win_probability():
    probs = match_probabilities(1.4, 1.4)
    assert probs["p_home"] == pytest.approx(probs["p_away"])


def test_stronger_home_xg_makes_home_win_more_likely():
    probs = match_probabilities(2.5, 0.8)
    assert probs["p_home"] > probs["p_away"]


def test_over_2_5_and_btts_match_hand_calculation():
    home_xg, away_xg = 1.3, 0.9
    probs = match_probabilities(home_xg, away_xg)
    # Without truncation: P(total <= 2) with total ~ Poisson(2.2),
    # and P(both score) = (1 - e^-1.3)(1 - e^-0.9).
    total = home_xg + away_xg
    p_under = np.exp(-total) * (1 + total + total**2 / 2)
    assert probs["p_over_2_5"] == pytest.approx(1 - p_under, abs=1e-6)
    assert probs["p_btts"] == pytest.approx(
        (1 - np.exp(-home_xg)) * (1 - np.exp(-away_xg)), abs=1e-6
    )


def test_most_likely_score_and_passthrough_fields():
    probs = match_probabilities(1.3, 0.9)
    matrix = scoreline_matrix(1.3, 0.9)
    assert probs["most_likely_score"] == "1-0"
    assert probs["most_likely_score_prob"] == pytest.approx(matrix[1, 0])
    assert probs["most_likely_score_prob"] == pytest.approx(matrix.max())
    assert probs["home_xg"] == 1.3
    assert probs["away_xg"] == 0.9
