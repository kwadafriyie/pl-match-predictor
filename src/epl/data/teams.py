"""One spelling per club, shared by every data source.

The canonical name is the football-data.co.uk spelling. TEAM_NAME_MAP turns
any other spelling into it.

A club that is new to the data (for example, one promoted for the first time
since 2016-17) must be added to CANONICAL_TEAM_NAMES by hand. Until then it
raises UnknownTeamError, so a misspelling can't slip through as a new club.
"""

# Other spelling -> canonical spelling. All seen in the FPL fixtures file.
TEAM_NAME_MAP = {
    "Coventry City": "Coventry",
    "Hull City": "Hull",
    "Ipswich Town": "Ipswich",
    "Man Utd": "Man United",
    "Spurs": "Tottenham",
}

# Every club in the football-data.co.uk files from 2016-17 to 2026-27.
CANONICAL_TEAM_NAMES = frozenset(
    {
        "Arsenal",
        "Aston Villa",
        "Bournemouth",
        "Brentford",
        "Brighton",
        "Burnley",
        "Cardiff",
        "Chelsea",
        "Coventry",
        "Crystal Palace",
        "Everton",
        "Fulham",
        "Huddersfield",
        "Hull",
        "Ipswich",
        "Leeds",
        "Leicester",
        "Liverpool",
        "Luton",
        "Man City",
        "Man United",
        "Middlesbrough",
        "Newcastle",
        "Norwich",
        "Nott'm Forest",
        "Sheffield United",
        "Southampton",
        "Stoke",
        "Sunderland",
        "Swansea",
        "Tottenham",
        "Watford",
        "West Brom",
        "West Ham",
        "Wolves",
    }
)


class UnknownTeamError(ValueError):
    """A team name is neither canonical nor in TEAM_NAME_MAP."""


def canonical_team_name(name: str) -> str:
    """Return the canonical spelling of `name`, ignoring outer whitespace.

    Raises UnknownTeamError if the name isn't recognised.
    """
    stripped = name.strip()
    canonical = TEAM_NAME_MAP.get(stripped, stripped)
    if canonical not in CANONICAL_TEAM_NAMES:
        raise UnknownTeamError(
            f"unknown team name {stripped!r}"
            " (add it to epl/data/teams.py if it is correct)"
        )
    return canonical
