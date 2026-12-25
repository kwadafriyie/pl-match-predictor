import io
import warnings
from datetime import date, datetime, timedelta, timezone
from itertools import permutations

import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from epl.config import ALPHA, HALF_LIFE_DAYS
from epl.data.download import DownloadError
from epl.jobs import predict
from epl.jobs.predict import PredictError
from epl.jobs.render import render_markdown
from epl.storage import LocalStorage

BEFORE = datetime(2026, 12, 24, 19, 0, tzinfo=timezone.utc)
KICKOFF = datetime(2026, 12, 26, 12, 30, tzinfo=timezone.utc)
FIXTURES = (
    "gameweek,kickoff_time,home_team,away_team\n"
    "17,2026-12-26T12:30:00Z,Spurs,Arsenal\n"
    "17,2026-12-27T14:00:00Z,Chelsea,Man Utd\n"
)


def make_matches(last=date(2026, 12, 21)):
    """Every pairing of four teams once at each ground, one match a day,
    ending on `last`."""
    pairs = list(permutations(["Arsenal", "Chelsea", "Man United", "Tottenham"], 2))
    rows = []
    for i, (home, away) in enumerate(pairs):
        rows.append({
            "season": "2627",
            "match_date": pd.Timestamp(last) - timedelta(days=len(pairs) - 1 - i),
            "home_team": home,
            "away_team": away,
            "home_goals": 1 + i % 3,
            "away_goals": i % 2,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def job(monkeypatch, tmp_path):
    """Run the command in a temp folder with fake download and clean steps.
    Change job.matches or job.fixtures to change what they return."""

    class Job:
        matches = make_matches()
        fixtures = FIXTURES
        storage = LocalStorage(tmp_path / "out")

        def run(self, *argv, now=BEFORE):
            return predict.main(list(argv), clock=lambda: now)

        def files(self):
            """The prediction CSVs written."""
            return [p for p in self.storage.list() if p.endswith(".csv")]

        def saved(self):
            (path,) = self.files()
            return pd.read_csv(io.BytesIO(self.storage.read_bytes(path)), dtype={"season": str})

    state = Job()

    def fake_fixtures(out_dir):
        path = out_dir / "fixtures_2627_gw17.csv"
        path.write_text(state.fixtures)
        return path

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    monkeypatch.setenv("EPL_STORAGE_ROOT", str(tmp_path / "out"))
    monkeypatch.setattr(predict, "download_seasons", lambda *a: ([], []))
    monkeypatch.setattr(predict, "download_next_fixtures", fake_fixtures)
    monkeypatch.setattr(predict, "clean_seasons", lambda *a: (state.matches, None))
    monkeypatch.setattr(predict, "write_matches", lambda *a: None)
    return state


def test_writes_one_file_with_a_row_per_fixture(job, capsys):
    assert job.run() == 0
    assert job.files() == ["2627/gw17/predictions_20261224T190000Z.csv"]
    saved = job.saved()
    assert list(saved.columns) == predict.PREDICTION_COLUMNS
    assert saved["home_team"].tolist() == ["Tottenham", "Chelsea"]
    assert saved["away_team"].tolist() == ["Arsenal", "Man United"]
    assert (saved[["p_home", "p_draw", "p_away"]].sum(axis=1) - 1).abs().max() < 1e-9
    first = saved.iloc[0]
    assert first["kickoff_utc"] == "2026-12-26T12:30:00Z"
    assert first["created_at_utc"] == "2026-12-24T19:00:00Z"
    assert first["half_life_days"] == HALF_LIFE_DAYS
    assert first["alpha"] == ALPHA
    assert first["n_training_matches"] == 12
    assert first["last_result_date"] == "2026-12-21"
    captured = capsys.readouterr()
    steps = captured.out.split("\n\n")[0].splitlines()
    assert [line[:2] for line in steps] == ["1.", "2.", "3.", "4.", "5.", "6."]
    assert captured.err == ""


def test_writes_and_prints_the_markdown(job, capsys):
    assert job.run() == 0
    copy = job.storage.read_bytes("2627/gw17/predictions_20261224T190000Z.md")
    assert job.storage.read_bytes("latest.md") == copy
    assert len(job.storage.list()) == 3
    assert "| Sat 26 Dec 12:30 | Tottenham v Arsenal |" in copy.decode("utf-8")
    assert capsys.readouterr().out.endswith("\n\n" + copy.decode("utf-8"))
    # Rendering the saved CSV later gives the same page.
    assert render_markdown(job.saved()).encode("utf-8") == copy


def test_csv_is_kept_if_rendering_fails(job, capsys, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(predict, "save_markdown", fail)
    assert job.run() == 1
    assert capsys.readouterr().err == "ERROR: disk full\n"
    assert len(job.files()) == 1


def test_file_has_unix_newlines_and_lowercase_forced(job):
    job.run()
    data = job.storage.read_bytes(job.files()[0])
    assert b"\r" not in data
    assert data.endswith(b",false\n")


@pytest.mark.parametrize("now", [KICKOFF, KICKOFF + timedelta(hours=1)])
def test_refuses_once_a_fixture_has_kicked_off(job, capsys, now):
    assert job.run(now=now) == 1
    err = capsys.readouterr().err
    assert err.startswith("ERROR: already kicked off: Tottenham v Arsenal.")
    assert "Chelsea" not in err
    assert job.files() == []


def test_force_overrides_and_is_recorded(job):
    assert job.run("--force", now=KICKOFF + timedelta(hours=1)) == 0
    assert job.storage.read_bytes(job.files()[0]).count(b",true\n") == 2


def test_expected_gameweek(job, capsys):
    assert job.run("--expect-gameweek", "17") == 0
    assert len(job.files()) == 1


def test_wrong_gameweek_stops_before_predicting(job, capsys, monkeypatch):
    monkeypatch.setattr(predict, "fit_model", lambda *a: pytest.fail("fitted a model"))
    assert job.run("--expect-gameweek", "16", "--force") == 1
    assert capsys.readouterr().err.startswith("ERROR: FPL's next gameweek is 17, not 16")
    assert job.files() == []


def test_cutoff_excludes_matches_on_the_first_kickoff_date(job):
    job.matches = make_matches(last=date(2026, 12, 26))
    assert job.run() == 0
    saved = job.saved()
    assert set(saved["n_training_matches"]) == {11}
    assert set(saved["last_result_date"]) == {"2026-12-25"}


@pytest.mark.parametrize("last, warns", [(date(2026, 12, 16), False), (date(2026, 12, 15), True)])
def test_warns_when_results_are_over_10_days_old(job, capsys, last, warns):
    job.matches = make_matches(last=last)
    assert job.run() == 0
    assert ("WARNING: the last result" in capsys.readouterr().err) is warns


def test_does_not_overwrite(job, capsys):
    assert job.run() == 0
    before = job.storage.read_bytes(job.files()[0])
    assert job.run("--force") == 1
    assert "already exists" in capsys.readouterr().err
    assert job.storage.read_bytes(job.files()[0]) == before


def test_download_failure_is_one_error_line(job, capsys, monkeypatch):
    def fail(*args):
        raise DownloadError("no connection")

    monkeypatch.setattr(predict, "download_next_fixtures", fail)
    assert job.run() == 1
    assert capsys.readouterr().err == "ERROR: no connection\n"
    assert job.files() == []


def test_missing_raw_dir_is_an_error(job, capsys, monkeypatch, tmp_path):
    empty = tmp_path / "elsewhere"
    empty.mkdir()
    monkeypatch.chdir(empty)
    assert job.run() == 1
    assert "Run this from the repo root" in capsys.readouterr().err


def test_no_kickoff_times_is_an_error(job, capsys):
    job.fixtures = "gameweek,kickoff_time,home_team,away_team\n17,,Spurs,Arsenal\n"
    assert job.run() == 1
    assert "kickoff time" in capsys.readouterr().err


def test_fit_model_errors():
    with pytest.raises(PredictError, match="No training matches"):
        predict.fit_model(make_matches(), date(2026, 8, 1))


def test_fit_model_stops_if_not_converged(monkeypatch):
    def fit(self, *args):
        warnings.warn("stopped early", ConvergenceWarning)
        return self

    monkeypatch.setattr(predict.PoissonGoalsModel, "fit", fit)
    with pytest.raises(PredictError, match="did not converge"):
        predict.fit_model(make_matches(), date(2026, 12, 26))


def test_prediction_path_pads_gameweek():
    assert predict.prediction_path("2627", 5, BEFORE) == (
        "2627/gw05/predictions_20261224T190000Z.csv"
    )


def test_utc_now_is_utc():
    now = predict.utc_now()
    assert now.utcoffset() == timedelta(0)
    assert now.microsecond == 0
