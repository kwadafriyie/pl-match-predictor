from pathlib import Path

import pytest

from epl.storage import LocalStorage, default_storage


def test_round_trip(tmp_path):
    storage = LocalStorage(tmp_path / "root")
    path = "2627/gw17/a.csv"
    assert not storage.exists(path)
    location = storage.write_bytes(path, b"one\n")
    assert Path(location) == tmp_path / "root" / "2627" / "gw17" / "a.csv"
    assert storage.exists(path)
    assert storage.read_bytes(path) == b"one\n"
    storage.write_bytes(path, b"two\n")
    assert storage.read_bytes(path) == b"two\n"


def test_list_filters_by_prefix(tmp_path):
    storage = LocalStorage(tmp_path / "root")
    assert storage.list() == []
    for path in ["2627/gw18/b.csv", "2627/gw17/a.csv", "2526/gw01/c.csv"]:
        storage.write_bytes(path, b"x")
    assert storage.list("2627/") == ["2627/gw17/a.csv", "2627/gw18/b.csv"]
    assert storage.list("2627/gw18") == ["2627/gw18/b.csv"]
    assert len(storage.list()) == 3


def test_exists_is_false_for_a_folder(tmp_path):
    storage = LocalStorage(tmp_path)
    storage.write_bytes("2627/a.csv", b"x")
    assert not storage.exists("2627")


def test_reading_a_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalStorage(tmp_path).read_bytes("nope.csv")


@pytest.mark.parametrize("path", ["../outside.csv", "a/../../outside.csv", ""])
def test_paths_outside_the_root_are_rejected(tmp_path, path):
    with pytest.raises(ValueError):
        LocalStorage(tmp_path / "root").write_bytes(path, b"x")


def test_default_storage_root(monkeypatch, tmp_path):
    monkeypatch.delenv("EPL_STORAGE_ROOT", raising=False)
    assert default_storage().root == Path("predictions")
    monkeypatch.setenv("EPL_STORAGE_ROOT", str(tmp_path))
    assert default_storage().root == tmp_path
