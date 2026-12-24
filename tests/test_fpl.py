import logging

import pandas as pd
import pytest

from epl.data import fpl
from epl.data.football_data import DataValidationError

HEADER = "gameweek,kickoff_time,home_team,away_team\n"
SAT = "2026-12-26T12:30:00Z"


@pytest.fixture
def load(tmp_path):
    """Write rows of (kickoff, home, away) to a fixtures file and load it."""

    def _load(*rows, name="fixtures_2627_gw17.csv", gameweek=17):
        path = tmp_path / name
        lines = [f"{gameweek},{k},{h},{a}\n" for k, h, a in rows]
        path.write_text(HEADER + "".join(lines), encoding="utf-8")
        return fpl.load_fixtures(path)

    return _load


def test_load_maps_names_and_adds_season(load):
    fixtures = load((SAT, "Spurs", "Hull City"), (SAT, " Man Utd ", "Arsenal"))
    assert list(fixtures.columns) == fpl.OUTPUT_COLUMNS
    assert fixtures["home_team"].tolist() == ["Tottenham", "Man United"]
    assert fixtures["away_team"].tolist() == ["Hull", "Arsenal"]
    assert set(fixtures["season"]) == {"2627"}
    assert set(fixtures["gameweek"]) == {17}


def test_unknown_names_are_all_listed(load):
    with pytest.raises(DataValidationError) as exc:
        load((SAT, "Atlantis", "Arsenal"), (SAT, "Chelsea", "Narnia"))
    assert "'Atlantis', 'Narnia'" in str(exc.value)


def test_kickoffs_are_utc(load):
    fixtures = load((SAT, "Arsenal", "Chelsea"), ("2026-08-22T15:00:00+01:00", "Leeds", "Fulham"))
    assert str(fixtures["kickoff_utc"].dt.tz) == "UTC"
    assert fixtures["kickoff_utc"].tolist() == [
        pd.Timestamp("2026-12-26 12:30", tz="UTC"),
        pd.Timestamp("2026-08-22 14:00", tz="UTC"),
    ]


def test_blank_kickoffs_are_missing_but_still_utc(load):
    fixtures = load(("", "Arsenal", "Chelsea"))
    assert fixtures["kickoff_utc"].isna().all()
    assert str(fixtures["kickoff_utc"].dt.tz) == "UTC"


@pytest.mark.parametrize("bad", ["2026-12-26T12:30:00", "soon", "2026-13-26T12:30:00Z"])
def test_bad_kickoff_is_an_error(load, bad):
    with pytest.raises(DataValidationError):
        load((bad, "Arsenal", "Chelsea"))


def test_parse_kickoff():
    assert fpl.parse_kickoff("") is pd.NaT
    assert fpl.parse_kickoff(SAT) == pd.Timestamp("2026-12-26 12:30", tz="UTC")


def test_duplicate_fixture_is_an_error_even_with_different_spellings(load):
    with pytest.raises(DataValidationError, match="Tottenham v Arsenal appears 2 times"):
        load((SAT, "Spurs", "Arsenal"), (SAT, "Tottenham", "Arsenal"))


def test_team_playing_itself_is_an_error(load):
    with pytest.raises(DataValidationError, match="playing itself"):
        load((SAT, "Spurs", "Tottenham"))


def test_double_gameweek_warns(load, caplog):
    with caplog.at_level(logging.WARNING):
        fixtures = load((SAT, "Arsenal", "Chelsea"), (SAT, "Leeds", "Arsenal"))
    assert len(fixtures) == 2
    assert "double gameweek 17: Arsenal play" in caplog.text


def test_single_gameweek_does_not_warn(load, caplog):
    load((SAT, "Arsenal", "Chelsea"))
    assert caplog.text == ""


def test_double_gameweek_teams():
    table = pd.DataFrame({"home_team": ["A", "B", "C"], "away_team": ["B", "C", "D"]})
    assert fpl.double_gameweek_teams(table) == ["B", "C"]


def test_find_fixture_problems_accepts_reverse_fixture():
    table = pd.DataFrame({"home_team": ["A", "B"], "away_team": ["B", "A"]})
    assert fpl.find_fixture_problems(table) == []


def test_clean_team_names():
    names, unknown = fpl.clean_team_names(pd.Series(["Spurs", "Oz", "Oz"]))
    assert names.tolist() == ["Tottenham", "Oz", "Oz"]
    assert unknown == ["Oz"]


def test_season_and_gameweek(tmp_path):
    assert fpl.season_and_gameweek(tmp_path / "fixtures_2627_gw7.csv") == ("2627", 7)
    for name in ["fixtures.csv", "fixtures_2628_gw7.csv"]:
        with pytest.raises(DataValidationError):
            fpl.season_and_gameweek(tmp_path / name)


def test_gameweek_must_match_file_name(load):
    with pytest.raises(DataValidationError, match="gameweek 17 in the file name"):
        load((SAT, "Arsenal", "Chelsea"), gameweek=16)


def test_empty_file_and_missing_column_are_errors(load, tmp_path):
    with pytest.raises(DataValidationError, match="no fixtures"):
        load()
    path = tmp_path / "fixtures_2627_gw18.csv"
    path.write_text("gameweek,home_team\n18,Arsenal\n")
    with pytest.raises(DataValidationError, match="kickoff_time, away_team"):
        fpl.load_fixtures(path)
