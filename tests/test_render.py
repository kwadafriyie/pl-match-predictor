import pandas as pd
import pytest

from epl.jobs import render

ROW = {
    "season": "2627", "gameweek": 7, "kickoff_utc": "2026-12-26T15:00:00Z",
    "home_team": "Arsenal", "away_team": "Chelsea", "home_xg": 1.352, "away_xg": 1.18,
    "p_home": 0.406, "p_draw": 0.267, "p_away": 0.327, "p_over_2_5": 0.465, "p_btts": 0.514,
    "most_likely_score": "1-1", "most_likely_score_prob": 0.13,
    "created_at_utc": "2026-12-24T20:03:23Z", "half_life_days": 180, "alpha": 0.0003,
}  # fmt: skip


def table(*changes):
    """One row per dict of changes to ROW."""
    return pd.DataFrame([{**ROW, **c} for c in changes])


def body(markdown):
    """The table rows, without the headings above or the footnote below."""
    return markdown.splitlines()[6:-2]


def test_full_page():
    assert render.render_markdown(table({})) == (
        "# Premier League 2026-27 · Gameweek 7\n"
        "\n"
        "Predicted 24 Dec 2026 20:03 UTC · half-life 180 days, alpha 0.0003\n"
        "\n"
        "| Kickoff (UK) | Match | Home | Draw | Away | Likeliest | xG | Over 2.5 | BTTS |\n"
        "|---|---|--:|--:|--:|:-:|:-:|--:|--:|\n"
        "| Sat 26 Dec 15:00 | Arsenal v Chelsea | **41%** | 27% | 33% | 1-1 | 1.4–1.2 | 46% | 51% |\n"
        "\n"
        "Likeliest score is the single most probable result; win percentages add up"
        " all winning scores, so they can differ.\n"
    )


@pytest.mark.parametrize("probs, cells", [
    ((0.406, 0.267, 0.327), ["**41%**", "27%", "33%"]),
    ((0.2, 0.5, 0.3), ["20%", "**50%**", "30%"]),
    ((0.05, 0.1, 0.85), ["5%", "10%", "**85%**"]),
    ((0.366, 0.264, 0.370), ["37%", "26%", "**37%**"]),  # equal once rounded
])  # fmt: skip
def test_format_outcomes_rounds_and_bolds_the_most_likely(probs, cells):
    assert render.format_outcomes(*probs) == cells


@pytest.mark.parametrize("utc, uk", [
    ("2026-12-26T12:30:00Z", "Sat 26 Dec 12:30"),  # GMT
    ("2026-08-22T14:00:00Z", "Sat 22 Aug 15:00"),  # BST, one hour ahead
    ("2027-01-02T15:00:00Z", "Sat 2 Jan 15:00"),
])  # fmt: skip
def test_kickoffs_are_shown_in_uk_time(utc, uk):
    assert render.format_kickoff(pd.Timestamp(utc)) == uk


def test_missing_kickoff_is_tbc():
    assert render.format_kickoff(pd.NaT) == "TBC"


def test_rows_are_sorted_by_kickoff_then_home_team_with_tbc_last():
    rows = body(render.render_markdown(table(
        {"home_team": "Leeds", "kickoff_utc": None},
        {"home_team": "Fulham", "kickoff_utc": "2026-12-27T14:00:00Z"},
        {"home_team": "Everton"},
        {"home_team": "Brighton"},
        {"home_team": "Wolves", "kickoff_utc": "2026-12-26T12:30:00Z"},
    )))  # fmt: skip
    assert [r.split(" | ")[1].split(" v ")[0] for r in rows] == [
        "Wolves", "Brighton", "Everton", "Fulham", "Leeds",
    ]  # fmt: skip


def test_render_does_not_change_the_table():
    predictions = table({"kickoff_utc": "2026-12-27T14:00:00Z"}, {})
    before = predictions.copy(deep=True)
    render.render_markdown(predictions)
    pd.testing.assert_frame_equal(predictions, before)


def test_season_name():
    assert render.season_name("2627") == "2026-27"


@pytest.mark.parametrize("bad, message", [
    (table({}).drop(columns="p_draw"), "missing column.*p_draw"),
    (table({}).iloc[:0], "exactly one run"),
    (table({}, {"gameweek": 8}), "exactly one run"),
])  # fmt: skip
def test_unusable_tables_are_rejected(bad, message):
    with pytest.raises(ValueError, match=message):
        render.render_markdown(bad)


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setenv("EPL_STORAGE_ROOT", str(tmp_path / "out"))
    return tmp_path / "out"


def test_save_markdown_writes_a_permanent_copy_and_replaces_latest(out):
    first, _ = render.save_markdown(table({}), "predictions_A.csv")
    second, locations = render.save_markdown(table({"home_team": "Leeds"}), "predictions_B.csv")
    assert first != second
    assert (out / "2627/gw07/predictions_A.md").read_text(encoding="utf-8") == first
    assert (out / "2627/gw07/predictions_B.md").read_text(encoding="utf-8") == second
    assert (out / "latest.md").read_text(encoding="utf-8") == second
    assert locations == [
        str(out / "2627" / "gw07" / "predictions_B.md"), str(out / "latest.md"),
    ]  # fmt: skip


def test_command_writes_both_files_and_leaves_the_csv_unchanged(out):
    csv = out / "2627" / "gw07" / "predictions_A.csv"
    csv.parent.mkdir(parents=True)
    table({}).to_csv(csv, index=False)
    before = csv.read_bytes()
    assert render.main([str(csv)]) == 0
    assert csv.read_bytes() == before
    assert sorted(p.name for p in out.rglob("*") if p.is_file()) == [
        "latest.md", "predictions_A.csv", "predictions_A.md",
    ]  # fmt: skip
    assert (out / "latest.md").read_text(encoding="utf-8") == render.render_markdown(table({}))


def test_command_errors_are_one_line(out, tmp_path, capsys):
    assert render.main([str(tmp_path / "none.csv")]) == 1
    assert "not found" in capsys.readouterr().err
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    assert render.main([str(empty)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("ERROR: ") and err.count("\n") == 1
    assert not out.exists()
