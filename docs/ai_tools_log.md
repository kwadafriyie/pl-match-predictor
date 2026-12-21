# AI Tools Log

How I used AI tools on this project, where they helped, and where I had
to check or correct them.

**Setup:** Claude (chat) for planning and scoping; Claude Code (terminal)
for implementation. Project context and rules live in CLAUDE.md.

---

### 2026-12-15 · Environment setup

- **Issue:** Claude Code wouldn't launch (`'claude' is not recognized`).
  Cause: install folder not on PATH. Fixed by adding it to my user PATH.
- **Also:** Project was inside OneDrive via Desktop backup; moved to
  C:\Developer to avoid sync and path-with-spaces problems.
- **Lesson:** Most setup friction was the environment, not the AI.

### 2026-12-15 · Project skeleton

- **Asked for:** venv, pyproject, folder structure, smoke test.
- **Helped:** Before writing anything, Claude flagged two things I hadn't
  specified: pytest would get installed in production (→ moved to a dev
  dependency group), and the branch was `master` vs. `main` (→ renamed
  myself). It asked instead of deciding.
- **My call:** Required a plan before any changes, and I make commits myself.

### 2026-12-17 · Data download

- **Asked for:** Download 10 seasons of results + next gameweek fixtures,
  mocked tests, readable errors.
- **Helped:** Checked both live sources before planning instead of
  guessing. Asked whether "10 seasons" included the current one. 39 tests,
  and tests are blocked from reaching the internet.
- **Found:** FPL quirks: "next gameweek" flips at the deadline, not after
  matches; team IDs change each season; postponed fixtures have no
  gameweek. These affect when the weekly job should run.
- **Needs verifying:** Claude said "Man Utd vs Man United probably
  differs" from memory, not from the data. I'll confirm during cleaning.
- **My call:** Chose 10 completed seasons + current. Test plan: 2025-26
  backtest + 2026-27 live.

### 2026-12-20 · Data cleaning

- **Approach:** Two-phase prompt: read-only scan of the real data
  first, then build. The team-name map and odds benchmark came from
  the scan, not from guesses.
- **Helped:** Scan corrected an earlier claim (not all recent files
  have a BOM). Found Pinnacle odds missing from Jan 2026 onward,
  which changed my benchmark choice. Flagged two issues outside the
  task scope (stale season file, unverified kickoff time zone)
  without editing those files.
- **Resolved:** "Man Utd vs Man United" (flagged 12-17 as unverified)
  confirmed from the data.
- **My calls:** Football-data spellings as canonical names. Parquet
  over CSV (keeps types). Benchmark: Bet365 (all seasons) + average
  closing odds (tougher, for test seasons). xG stored, not used in v1.
- **Pushed back:** Questioned the "fewer than 20 teams" rule for the
  current season. The AI's first explanation was weak; the real
  reason is edge cases (mid-gameweek runs, postponements). Chose the
  relaxed rule: it only matters before gameweek 1 is complete; after
  that all 20 teams have played.
