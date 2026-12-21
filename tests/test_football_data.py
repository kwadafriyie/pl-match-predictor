from collections import Counter
from datetime import date, datetime, time, timedelta

import pandas as pd
import pytest

from epl.data import football_data as fd
from epl.data.football_data import DataValidationError
from epl.data.teams import CANONICAL_TEAM_NAMES

TODAY = date(2026, 12, 17)  # in the 2026-27 season
TEAMS = sorted(CANONICAL_TEAM_NAMES)[:20]

OLD_ROW = {  # like 2016-17: two-digit year, no Time or xG, older odds columns
    "Div": "E0", "Date": "13/08/16", "HomeTeam": "Burnley", "AwayTeam": "Swansea",
    "FTHG": "0", "FTAG": "1", "FTR": "A", "HTHG": "0", "HTAG": "0", "HTR": "D",
    "HS": "10", "AS": "17", "HST": "3", "AST": "9",
    "B365H": "2.4", "B365D": "3.3", "B365A": "3.25", "BbAvH": "2.42",
}  # fmt: skip
NEW_ROW = {  # like 2026-27: four-digit year, Time, xG, closing odds
    "Div": "E0", "Date": "21/08/2026", "Time": "20:00",
    "HomeTeam": "Arsenal", "AwayTeam": "Hull",
    "FTHG": "2", "FTAG": "1", "FTR": "H", "HTHG": "1", "HTAG": "1", "HTR": "D",
    "HS": "15", "AS": "6", "HST": "5", "AST": "2", "HxG": "1.9", "AxG": "0.7",
    "B365H": "1.2", "B365D": "7", "B365A": "13",
    "AvgCH": "1.21", "AvgCD": "6.8", "AvgCA": "12.5",
}  # fmt: skip


def write_csv(path, rows, bom=False):
    text = pd.DataFrame(rows).to_csv(index=False)
    path.write_bytes(text.encode("utf-8-sig" if bom else "utf-8"))
    return path


def parse(rows, season="2627"):
    raw = pd.DataFrame(rows)
    raw.index = raw.index + 2
    return fd.parse_season(raw, season, f"E0_{season}.csv")


def full_season():
    """A valid completed 2025-26: every team hosts every other team once."""
    pairs = [(h, a) for h in TEAMS for a in TEAMS if h != a]
    return [
        {
            **NEW_ROW,
            "HomeTeam": home,
            "AwayTeam": away,
            "Date": f"{date(2025, 8, 15) + timedelta(days=i // 2):%d/%m/%Y}",
        }
        for i, (home, away) in enumerate(pairs)
    ]


def problems_from(paths):
    with pytest.raises(DataValidationError) as info:
        fd.clean_seasons(paths, TODAY)
    return info.value.problems


# --- Loading ---


def test_season_from_filename(tmp_path):
    assert fd.season_from_filename(tmp_path / "E0_2425.csv") == "2425"
    assert fd.season_from_filename(tmp_path / "E0_9900.csv") == "9900"


@pytest.mark.parametrize("name", ["E0_2024.csv", "E0_24.csv", "E0_2425_old.csv"])
def test_season_from_bad_filename(tmp_path, name):
    with pytest.raises(DataValidationError, match=name):
        fd.season_from_filename(tmp_path / name)


@pytest.mark.parametrize("bom", [True, False])
def test_bom_does_not_affect_first_column(tmp_path, bom):
    path = write_csv(tmp_path / "E0_2627.csv", [NEW_ROW], bom=bom)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf") == bom
    assert fd.read_season_csv(path).columns[0] == "Div"


def test_empty_rows_dropped_text_stripped_and_line_numbers_kept(tmp_path):
    path = tmp_path / "E0_2627.csv"
    path.write_text("HomeTeam , AwayTeam\n Arsenal ,Hull\n,\n\n  , \nLeeds,NA\n")
    raw = fd.read_season_csv(path)
    assert list(raw.columns) == ["HomeTeam", "AwayTeam"]
    assert raw.values.tolist() == [["Arsenal", "Hull"], ["Leeds", "NA"]]
    assert list(raw.index) == [2, 6]


def test_empty_file_is_a_readable_error(tmp_path):
    path = tmp_path / "E0_2627.csv"
    path.write_text("")
    with pytest.raises(DataValidationError, match="E0_2627.csv: not a readable CSV"):
        fd.read_season_csv(path)


# --- Parsing ---


@pytest.mark.parametrize("text", ["05/08/16", "05/08/2016"])
def test_dates_are_day_first(text):
    assert fd.parse_date(text) == datetime(2016, 8, 5)


@pytest.mark.parametrize(
    "text", ["", "2016-08-05", "08/25/2016", "31/02/2017", "5/8/16"]
)
def test_bad_date_raises(text):
    with pytest.raises(ValueError):
        fd.parse_date(text)


def test_bad_date_names_file_and_row():
    parsed = parse([NEW_ROW, {**NEW_ROW, "Date": "soon"}])
    assert len(parsed.matches) == 1
    assert len(parsed.problems) == 1
    assert parsed.problems[0].startswith("E0_2627.csv row 3: Date:")


def test_parse_goals():
    assert fd.parse_goals("3") == 3
    assert fd.parse_goals("3.0") == 3
    assert fd.parse_goals("-1") == -1  # rejected later, by validation


@pytest.mark.parametrize("text", ["", "x", "1.5", "nan"])
def test_parse_goals_rejects_anything_but_whole_numbers(text):
    with pytest.raises(ValueError):
        fd.parse_goals(text)


@pytest.mark.parametrize("column", ["FTHG", "FTAG", "HTHG", "HTAG"])
@pytest.mark.parametrize("value", ["", "x"])
def test_bad_goals_name_file_and_row(column, value):
    problems = parse([{**NEW_ROW, column: value}]).problems
    assert len(problems) == 1
    assert problems[0].startswith(f"E0_2627.csv row 2: {column}:")


def test_unknown_team_names_file_and_row():
    problems = parse([{**NEW_ROW, "AwayTeam": "Real Madrid"}]).problems
    assert len(problems) == 1
    assert "E0_2627.csv row 2: AwayTeam: unknown team name 'Real Madrid'" in problems[0]


def test_team_names_are_made_canonical():
    match = parse([{**NEW_ROW, "HomeTeam": "Spurs", "AwayTeam": "Man Utd"}]).matches
    assert match["home_team"].tolist() == ["Tottenham"]
    assert match["away_team"].tolist() == ["Man United"]


def test_missing_required_column_raises():
    row = {k: v for k, v in NEW_ROW.items() if k not in ("FTR", "HTHG")}
    with pytest.raises(DataValidationError, match="HTHG, FTR"):
        parse([row])


def test_missing_time_column_gives_none():
    parsed = parse([OLD_ROW], "1617")
    assert parsed.matches["kickoff_time"].iloc[0] is None
    assert "Time" in parsed.absent


def test_parse_kickoff_times():
    times, bad = fd.parse_kickoff_times(pd.Series(["17:30", "", "25:99"]))
    assert times.tolist() == [time(17, 30), None, None]
    assert bad == 1


@pytest.mark.parametrize(
    ("is_odds", "values", "expected"),
    [
        (True, ["2.5", "", "x", "1", "0", "inf"], [2.5]),
        (False, ["0", "", "x", "-1", "NA", "inf"], [0.0]),
    ],
)
def test_parse_optional_numbers(is_odds, values, expected):
    numbers, bad = fd.parse_optional_numbers(pd.Series(values), is_odds)
    assert numbers.dtype == "float64"
    assert numbers.dropna().tolist() == expected
    assert bad == 4  # everything but the good value and the blank


def test_coerced_values_are_counted_per_column():
    rows = [{**NEW_ROW, "HS": "x", "B365H": "0"}, {**NEW_ROW, "HS": "?", "AxG": ""}]
    parsed = parse(rows)
    assert parsed.coerced == {"home_shots": 2, "bet365_home": 1}
    assert parsed.matches["home_shots"].isna().all()
    assert parsed.problems == []


def test_old_and_new_formats_give_identical_columns():
    old, new = parse([OLD_ROW], "1617").matches, parse([NEW_ROW]).matches
    assert list(old.columns) == list(new.columns) == fd.OUTPUT_COLUMNS
    assert old.dtypes.to_dict() == new.dtypes.to_dict()

    only_new = ["home_xg", "away_xg", "avg_close_home", "avg_close_draw", "avg_close_away"]
    assert old[only_new].isna().all(axis=None)
    assert new[only_new].iloc[0].tolist() == [1.9, 0.7, 1.21, 6.8, 12.5]
    assert old["bet365_home"].iloc[0] == 2.4
    assert old["match_date"].iloc[0] == pd.Timestamp(2016, 8, 13)
    assert new["kickoff_time"].iloc[0] == time(20, 0)


# --- Ordering ---


def test_sort_order_is_deterministic():
    keys = [  # already in the expected order
        ("20/08/2026", "20:00", "Leeds"),
        ("21/08/2026", "12:30", "Wolves"),
        ("21/08/2026", "15:00", "Arsenal"),
        ("21/08/2026", "15:00", "Chelsea"),
        ("21/08/2026", "", "Brighton"),
    ]
    rows = [{**NEW_ROW, "Date": d, "Time": t, "HomeTeam": h} for d, t, h in keys]
    expected = [h for _, _, h in keys]
    for shuffled in (rows, rows[::-1], rows[2:] + rows[:2]):
        result = fd.sort_matches(parse(shuffled).matches)
        assert result["home_team"].tolist() == expected


def test_sort_works_when_all_times_are_missing():
    rows = [{**OLD_ROW, "HomeTeam": h} for h in ("Watford", "Burnley")]
    result = fd.sort_matches(parse(rows, "1617").matches)
    assert result["home_team"].tolist() == ["Burnley", "Watford"]


# --- Validation ---


@pytest.mark.parametrize(
    ("home", "away", "result"), [(2, 1, "H"), (0, 0, "D"), (0, 3, "A")]
)
def test_expected_result(home, away, result):
    assert fd.expected_result(home, away) == result


def test_valid_match_has_no_problems():
    assert fd.find_match_problems(parse([NEW_ROW]).matches) == []


def test_duplicate_match():
    rows = [NEW_ROW, {**NEW_ROW, "Date": "22/08/2026"}]
    assert fd.find_match_problems(parse(rows).matches) == [
        "2627: Arsenal v Hull appears 2 times"
    ]


@pytest.mark.parametrize(
    ("column", "value", "words"),
    [
        ("FTR", "A", "full-time result is 'A'"),
        ("FTR", "", "full-time result is ''"),
        ("HTR", "H", "half-time result is 'H'"),
    ],
)
def test_result_must_agree_with_score(column, value, words):
    problems = fd.find_match_problems(parse([{**NEW_ROW, column: value}]).matches)
    assert len(problems) == 1
    assert words in problems[0]


def test_negative_goals():
    problems = fd.find_match_problems(parse([{**NEW_ROW, "FTAG": "-1"}]).matches)
    assert len(problems) == 1
    assert "negative full-time goals (2, -1)" in problems[0]


def test_complete_season_is_valid():
    matches = parse(full_season(), "2526").matches
    assert fd.find_season_problems(matches, "2526", is_current=False) == []


def test_completed_season_with_a_match_missing():
    matches = parse(full_season()[1:], "2526").matches
    problems = fd.find_season_problems(matches, "2526", is_current=False)
    assert "379 matches, expected 380" in problems[0]
    assert "delete it" in problems[0]
    assert problems[1:] == [
        f"2526: {TEAMS[0]} has 18 home matches, expected 19",
        f"2526: {TEAMS[1]} has 18 away matches, expected 19",
    ]


def test_incomplete_current_season_is_valid():
    matches = parse([NEW_ROW]).matches
    assert fd.find_season_problems(matches, "2627", is_current=True) == []


@pytest.mark.parametrize("is_current", [True, False])
def test_too_many_teams(is_current):
    rows = full_season()
    rows[0] = {**rows[0], "AwayTeam": sorted(CANONICAL_TEAM_NAMES)[20]}
    problems = fd.find_season_problems(parse(rows).matches, "2627", is_current)
    assert "2627: 21 teams, expected 20" in problems


def test_too_few_teams_in_completed_season():
    rows = [r for r in full_season() if TEAMS[0] not in (r["HomeTeam"], r["AwayTeam"])]
    problems = fd.find_season_problems(parse(rows).matches, "2526", is_current=False)
    assert "2526: 19 teams, expected 20" in problems


def nineteen_team_matches(count):
    """The first `count` matches of a season that one team never appears in."""
    rows = [r for r in full_season() if TEAMS[0] not in (r["HomeTeam"], r["AwayTeam"])]
    return parse(rows[:count]).matches


def test_current_season_may_be_short_of_teams_before_20_matches():
    matches = nineteen_team_matches(19)
    assert fd.find_season_problems(matches, "2627", is_current=True) == []


def test_current_season_needs_all_teams_from_20_matches():
    matches = nineteen_team_matches(20)
    assert fd.find_season_problems(matches, "2627", is_current=True) == [
        "2627: 19 teams, expected 20"
    ]


def test_current_season_team_over_the_limit():
    rows = full_season()
    matches = parse(rows + [rows[0]]).matches
    assert fd.find_season_problems(matches, "2627", is_current=True) == [
        f"2627: {TEAMS[0]} has 20 home matches, expected 19",
        f"2627: {TEAMS[1]} has 20 away matches, expected 19",
    ]


def test_shots_warning_counts_matches_not_teams():
    rows = [NEW_ROW, {**NEW_ROW, "HST": "16", "AST": "7"}, {**NEW_ROW, "HS": ""}]
    assert fd.count_shots_warnings(parse(rows).matches) == 1


def test_error_message_for_one_and_many_problems():
    assert str(DataValidationError(["a"])) == "a"
    assert str(DataValidationError(["a", "b"])) == "2 problems found:\n  - a\n  - b"


# --- Whole build ---


def test_clean_seasons_combines_files(tmp_path):
    paths = [
        write_csv(tmp_path / "E0_2627.csv", [{**NEW_ROW, "HST": "99"}], bom=True),
        write_csv(tmp_path / "E0_2526.csv", full_season()),
    ]
    matches, summary = fd.clean_seasons(paths, TODAY)
    assert len(matches) == 381
    assert matches["match_date"].is_monotonic_increasing
    assert summary.matches_per_season == {"2526": 380, "2627": 1}
    assert summary.shots_warnings == 1


def test_problems_are_collected_across_files_and_rules(tmp_path):
    rows = full_season()
    rows[0] = {**rows[0], "Date": "bad"}
    rows[1] = {**rows[1], "FTR": "D"}
    problems = problems_from(
        [
            write_csv(tmp_path / "E0_1617.csv", [{"HomeTeam": "Hull"}]),
            write_csv(tmp_path / "E0_2526.csv", rows),
            write_csv(tmp_path / "E0_2627.csv", [{**NEW_ROW, "HomeTeam": "Nobody"}]),
        ]
    )
    assert len(problems) == 4  # and no misleading "379 matches"
    for words in ("missing required", "Date:", "full-time result", "Nobody"):
        assert any(words in p for p in problems)


def test_completed_season_with_no_matches_is_an_error(tmp_path):
    path = tmp_path / "E0_2526.csv"
    path.write_text(",".join(NEW_ROW) + "\n")
    assert any("0 matches, expected 380" in p for p in problems_from([path]))


def test_parquet_round_trip(tmp_path):
    old = parse([OLD_ROW], "1617").matches.reset_index(drop=True)
    new = parse([NEW_ROW]).matches
    path = tmp_path / "processed" / "matches.parquet"
    for matches in (pd.concat([old, new], ignore_index=True), old):
        fd.write_matches(matches, path)
        result = pd.read_parquet(path)
        pd.testing.assert_frame_equal(result, matches)
        assert result["kickoff_time"].iloc[0] is None
    assert [p.name for p in path.parent.iterdir()] == ["matches.parquet"]


def test_format_summary():
    text = fd.format_summary(
        fd.BuildSummary(
            matches_per_season={"1617": 380, "2627": 150},
            coerced=Counter(home_shots=2),
            absent={"1617": ["Time"], "2627": []},
            shots_warnings=1,
        )
    )
    assert "2 seasons, 530 matches" in text
    assert "1617: 380  (not in file: Time)" in text
    assert "home_shots: 2" in text
    assert "WARNING: 1 match(es)" in text


def test_format_summary_with_nothing_to_report():
    text = fd.format_summary(fd.BuildSummary({"2627": 1}, Counter(), {"2627": []}, 0))
    assert "Bad values made missing: none" in text
    assert "WARNING" not in text


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A temporary working directory with an empty data/raw/."""
    monkeypatch.chdir(tmp_path)
    fd.RAW_DIR.mkdir(parents=True)


def test_main_builds_the_file(repo, capsys):
    write_csv(fd.RAW_DIR / "E0_2627.csv", [NEW_ROW])
    assert fd.main([], today=TODAY) == 0
    assert len(pd.read_parquet(fd.OUTPUT_PATH)) == 1
    assert "2627: 1" in capsys.readouterr().out


def test_main_error_keeps_the_existing_file(repo, capsys):
    write_csv(fd.RAW_DIR / "E0_2627.csv", [{**NEW_ROW, "Date": "bad"}])
    fd.OUTPUT_PATH.parent.mkdir()
    fd.OUTPUT_PATH.write_bytes(b"old")
    assert fd.main([], today=TODAY) == 1
    err = capsys.readouterr().err
    assert err.startswith("ERROR: E0_2627.csv row 2: Date:")
    assert err.count("\n") == 1
    assert fd.OUTPUT_PATH.read_bytes() == b"old"


def test_main_without_csvs(repo, capsys):
    assert fd.main([], today=TODAY) == 1
    assert capsys.readouterr().err.startswith("ERROR: no season CSVs")
