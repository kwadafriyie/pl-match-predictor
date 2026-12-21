import pytest

from epl.data.teams import (
    CANONICAL_TEAM_NAMES,
    TEAM_NAME_MAP,
    UnknownTeamError,
    canonical_team_name,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Coventry City", "Coventry"),
        ("Hull City", "Hull"),
        ("Ipswich Town", "Ipswich"),
        ("Man Utd", "Man United"),
        ("Spurs", "Tottenham"),
    ],
)
def test_other_spellings_are_mapped(name, expected):
    assert canonical_team_name(name) == expected


def test_canonical_names_are_unchanged():
    for name in CANONICAL_TEAM_NAMES:
        assert canonical_team_name(name) == name


def test_whitespace_is_stripped():
    assert canonical_team_name("  Spurs ") == "Tottenham"
    assert canonical_team_name(" Arsenal\t") == "Arsenal"


@pytest.mark.parametrize("name", ["Real Madrid", "arsenal", ""])
def test_unknown_name_raises_and_is_listed(name):
    with pytest.raises(UnknownTeamError, match=repr(name)):
        canonical_team_name(name)


def test_map_only_leads_to_canonical_names():
    assert set(TEAM_NAME_MAP.values()) <= CANONICAL_TEAM_NAMES
    assert not set(TEAM_NAME_MAP) & CANONICAL_TEAM_NAMES
