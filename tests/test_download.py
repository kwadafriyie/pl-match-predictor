import json
from datetime import date

import pandas as pd
import pytest
import requests

from epl.data import download as dl
from epl.data.download import DownloadError

CSV = b"Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\nE0,16/08/24,Man United,Fulham,1,0,H\n"
TODAY = date(2026, 12, 17)  # in the 2026-27 season


class FakeResponse:
    def __init__(self, content=b"", status_code=200):
        self.content = content
        self.status_code = status_code

    def json(self):
        return json.loads(self.content)


@pytest.fixture
def fake_get(monkeypatch):
    """Replace requests.get. Set responses[url] to a FakeResponse or an
    exception; calls records each URL requested."""
    responses, calls = {}, []

    def get(url, timeout):
        calls.append(url)
        result = responses.get(url, FakeResponse(status_code=404))
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(dl.requests, "get", get)
    return responses, calls


def season_url(code):
    return dl.SEASON_URL.format(code=code)


def bootstrap(next_gw=16):
    return {
        "events": [
            {"id": 15, "is_next": False, "deadline_time": "2026-12-12T13:30:00Z"},
            {"id": 16, "is_next": next_gw == 16, "deadline_time": "2026-12-19T11:00:00Z"},
        ],
        "teams": [
            {"id": 1, "name": "Arsenal"},
            {"id": 2, "name": "Man Utd"},
            {"id": 3, "name": "Spurs"},
            {"id": 4, "name": "Hull City"},
        ],
    }


def fixture(event, home, away, kickoff):
    return {"event": event, "team_h": home, "team_a": away, "kickoff_time": kickoff}


FIXTURES = [
    fixture(15, 1, 2, "2026-12-13T15:00:00Z"),
    fixture(16, 3, 4, "2026-12-20T14:00:00Z"),
    fixture(16, 2, 1, None),
    fixture(16, 4, 3, "2026-12-19T12:30:00Z"),
]


# --- season_code / current_season_start ---------------------------------


def test_season_code():
    assert dl.season_code(2024) == "2425"
    assert dl.season_code(2009) == "0910"
    assert dl.season_code(2099) == "9900"


@pytest.mark.parametrize(
    "today, expected",
    [
        (date(2026, 12, 17), 2026),
        (date(2027, 5, 24), 2026),
        (date(2027, 7, 31), 2026),
        (date(2027, 8, 1), 2027),
    ],
)
def test_current_season_start(today, expected):
    assert dl.current_season_start(today) == expected


# --- fetch / fetch_json --------------------------------------------------


def test_fetch_returns_response(fake_get):
    responses, _ = fake_get
    responses["http://x"] = FakeResponse(b"ok")
    assert dl.fetch("http://x").content == b"ok"


@pytest.mark.parametrize(
    "result, message",
    [
        (requests.Timeout(), "Timed out after 30s: http://x"),
        (requests.ConnectionError(), "Could not connect to http://x (ConnectionError)"),
        (FakeResponse(b"nope", status_code=500), "http://x returned HTTP 500"),
        (FakeResponse(b""), "http://x returned an empty response"),
        (FakeResponse(b"  \n"), "http://x returned an empty response"),
    ],
)
def test_fetch_failures_give_readable_errors(fake_get, result, message):
    responses, _ = fake_get
    responses["http://x"] = result
    with pytest.raises(DownloadError) as exc_info:
        dl.fetch("http://x")
    assert str(exc_info.value) == message


def test_fetch_json_parses(fake_get):
    responses, _ = fake_get
    responses["http://x"] = FakeResponse(b'{"a": 1}')
    assert dl.fetch_json("http://x") == {"a": 1}


def test_fetch_json_rejects_malformed(fake_get):
    responses, _ = fake_get
    responses["http://x"] = FakeResponse(b"<html>maintenance</html>")
    with pytest.raises(DownloadError, match="did not return valid JSON"):
        dl.fetch_json("http://x")


# --- check_season_csv / write_atomic --------------------------------------


def test_check_season_csv_accepts_csv_with_bom():
    dl.check_season_csv(b"\xef\xbb\xbf" + CSV, "u")


@pytest.mark.parametrize(
    "content", [b"<!DOCTYPE html><html></html>", b"\xef\xbb\xbf", b"a,b,c\n1,2,3\n"]
)
def test_check_season_csv_rejects_other_content(content):
    with pytest.raises(DownloadError, match="did not return a results CSV"):
        dl.check_season_csv(content, "u")


def test_write_atomic_replaces_file_and_leaves_no_temp(tmp_path):
    path = tmp_path / "f.csv"
    path.write_bytes(b"old")
    dl.write_atomic(path, b"new")
    assert path.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [path]


# --- download_seasons ----------------------------------------------------


def test_download_seasons_downloads_all(tmp_path, fake_get):
    responses, _ = fake_get
    for code in ("2425", "2526", "2627"):
        responses[season_url(code)] = FakeResponse(CSV)
    downloaded, skipped = dl.download_seasons(2024, 2026, tmp_path, TODAY)
    assert [p.name for p in downloaded] == ["E0_2425.csv", "E0_2526.csv", "E0_2627.csv"]
    assert skipped == []
    assert (tmp_path / "E0_2425.csv").read_bytes() == CSV


def test_download_seasons_skips_existing_past_but_refreshes_current(tmp_path, fake_get):
    responses, calls = fake_get
    (tmp_path / "E0_2526.csv").write_bytes(b"old past")
    (tmp_path / "E0_2627.csv").write_bytes(b"old current")
    responses[season_url("2627")] = FakeResponse(CSV)

    downloaded, skipped = dl.download_seasons(2025, 2026, tmp_path, TODAY)

    assert calls == [season_url("2627")]
    assert [p.name for p in skipped] == ["E0_2526.csv"]
    assert [p.name for p in downloaded] == ["E0_2627.csv"]
    assert (tmp_path / "E0_2526.csv").read_bytes() == b"old past"
    assert (tmp_path / "E0_2627.csv").read_bytes() == CSV


def test_download_seasons_failure_keeps_existing_file(tmp_path, fake_get):
    responses, _ = fake_get
    (tmp_path / "E0_2627.csv").write_bytes(b"good")
    responses[season_url("2627")] = FakeResponse(b"<html>error</html>")
    with pytest.raises(DownloadError, match="did not return a results CSV"):
        dl.download_seasons(2026, 2026, tmp_path, TODAY)
    assert (tmp_path / "E0_2627.csv").read_bytes() == b"good"


def test_download_seasons_stops_at_first_failure(tmp_path, fake_get):
    responses, calls = fake_get
    responses[season_url("2425")] = FakeResponse(CSV)
    # 2526 is not set, so it gets a 404
    with pytest.raises(DownloadError, match="returned HTTP 404"):
        dl.download_seasons(2024, 2026, tmp_path, TODAY)
    assert (tmp_path / "E0_2425.csv").exists()
    assert season_url("2627") not in calls


# --- parse_next_fixtures -------------------------------------------------


def test_parse_next_fixtures():
    gameweek, season, table = dl.parse_next_fixtures(bootstrap(), FIXTURES)
    assert gameweek == 16
    assert season == 2026
    assert list(table.columns) == dl.FIXTURE_COLUMNS
    assert table["gameweek"].tolist() == [16, 16, 16]
    assert table["home_team"].tolist() == ["Hull City", "Spurs", "Man Utd"]
    assert table["away_team"].tolist() == ["Spurs", "Hull City", "Arsenal"]
    # Sorted by kickoff; the fixture with no kickoff time yet goes last.
    assert table["kickoff_time"][:2].tolist() == [
        "2026-12-19T12:30:00Z",
        "2026-12-20T14:00:00Z",
    ]
    assert pd.isna(table["kickoff_time"][2])


def test_parse_next_fixtures_season_comes_from_deadline():
    data = bootstrap()
    data["events"][1]["deadline_time"] = "2027-08-14T10:00:00Z"
    _, season, _ = dl.parse_next_fixtures(data, FIXTURES)
    assert season == 2027


def test_parse_next_fixtures_no_next_gameweek():
    with pytest.raises(DownloadError, match="no upcoming gameweek"):
        dl.parse_next_fixtures(bootstrap(next_gw=None), FIXTURES)


def test_parse_next_fixtures_no_fixtures_for_gameweek():
    with pytest.raises(DownloadError, match="no fixtures for gameweek 16"):
        dl.parse_next_fixtures(bootstrap(), [fixture(15, 1, 2, None)])


@pytest.mark.parametrize(
    "boot, fixtures",
    [
        ({}, FIXTURES),                               # missing keys
        ([], FIXTURES),                               # wrong type
        (bootstrap(), [fixture(16, 1, 99, None)]),    # unknown team id
        (bootstrap(), {"detail": "error"}),           # fixtures not a list
    ],
)
def test_parse_next_fixtures_malformed(boot, fixtures):
    with pytest.raises(DownloadError, match="not in the expected format"):
        dl.parse_next_fixtures(boot, fixtures)


# --- download_next_fixtures ----------------------------------------------


def test_download_next_fixtures_saves_csv(tmp_path, fake_get):
    responses, _ = fake_get
    responses[dl.FPL_BOOTSTRAP_URL] = FakeResponse(json.dumps(bootstrap()).encode())
    responses[dl.FPL_FIXTURES_URL] = FakeResponse(json.dumps(FIXTURES).encode())

    path = dl.download_next_fixtures(tmp_path)

    assert path == tmp_path / "fixtures_2627_gw16.csv"
    saved = pd.read_csv(path)
    assert list(saved.columns) == dl.FIXTURE_COLUMNS
    assert len(saved) == 3


def test_download_next_fixtures_api_down(tmp_path, fake_get):
    responses, _ = fake_get
    responses[dl.FPL_BOOTSTRAP_URL] = FakeResponse(b"busy", status_code=503)
    with pytest.raises(DownloadError, match="returned HTTP 503"):
        dl.download_next_fixtures(tmp_path)
    assert list(tmp_path.iterdir()) == []


# --- main ----------------------------------------------------------------


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Run main() in a temp folder laid out like the repo root."""
    (tmp_path / "data" / "raw").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path / "data" / "raw"


def serve_everything(responses):
    for year in range(2016, 2027):
        responses[season_url(dl.season_code(year))] = FakeResponse(CSV)
    responses[dl.FPL_BOOTSTRAP_URL] = FakeResponse(json.dumps(bootstrap()).encode())
    responses[dl.FPL_FIXTURES_URL] = FakeResponse(json.dumps(FIXTURES).encode())


def test_main_downloads_ten_completed_seasons_plus_current(repo, fake_get, capsys):
    responses, _ = fake_get
    serve_everything(responses)
    assert dl.main([], today=TODAY) == 0
    names = sorted(p.name for p in repo.iterdir())
    assert names == sorted(
        [f"E0_{dl.season_code(y)}.csv" for y in range(2016, 2027)]
        + ["fixtures_2627_gw16.csv"]
    )
    assert "Seasons 1617 to 2627" in capsys.readouterr().out


def test_main_seasons_option(repo, fake_get):
    responses, calls = fake_get
    serve_everything(responses)
    assert dl.main(["--seasons", "1"], today=TODAY) == 0
    assert [u for u in calls if "football-data" in u] == [season_url("2526"), season_url("2627")]


def test_main_rejects_negative_seasons(repo):
    with pytest.raises(SystemExit):
        dl.main(["--seasons", "-1"], today=TODAY)


def test_main_reports_errors_and_still_fetches_fixtures(repo, fake_get, capsys):
    responses, _ = fake_get
    serve_everything(responses)
    responses[season_url("2627")] = requests.Timeout()

    assert dl.main([], today=TODAY) == 1

    err = capsys.readouterr().err
    assert "ERROR: Timed out after 30s" in err
    assert "Traceback" not in err
    assert (repo / "fixtures_2627_gw16.csv").exists()


def test_main_needs_repo_root(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert dl.main([], today=TODAY) == 1
    assert "Run this from the repo root" in capsys.readouterr().err


def test_network_is_blocked():
    with pytest.raises(RuntimeError, match="must not use the network"):
        requests.get("https://example.com", timeout=1)
