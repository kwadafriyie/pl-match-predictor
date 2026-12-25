# AI Tools Log

How I used AI tools on this project, where they helped, and where I had
to check or correct them.

**Setup:** Claude (chat) for planning and scoping; Claude Code (terminal)
for implementation. Project context and rules live in CLAUDE.md.

## Lessons so far

- Make the AI inspect real data before deciding anything; its
  guesses about data formats were plausible but sometimes wrong.
- Plan-then-approve prompts catch mistakes before any code exists.
- Keep judgment calls (names, benchmarks, validation rules) with me,
  and let the AI handle the plumbing.
- A test only counts if it can fail. Ask for proof that it fails
  without the fix (the convergence test).
- Don't chase tiny metric differences. One season of 380 matches
  can't separate settings that differ by 0.00003 RPS.
- Lock settings before looking at results. Changing the model after
  seeing its predictions turns the test into a guess-check.
- The AI can be wrong about workflow, not just code. Claude Code
  corrected the chat session's advice twice (deadline timing, push
  vs. local commit).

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

### 2026-12-22 · Model, probabilities, training window

- **Plan change (deliberate):** Because of the Boxing Day deadline,
  Claude Code drafted the model code and I reviewed it line by line
  using its plain-language explanation of each function, instead of
  writing it myself. Updated CLAUDE.md to match.
- **My call:** Training window = 3 completed seasons + the current
  season so far. I first wanted to exclude 2026-27 since it's
  ongoing, but the promoted teams (Coventry, Hull, Ipswich) only
  exist in this season's data, and it best reflects current squads.
- **Helped:** Flagged before running that sklearn's alpha scaling
  would make alpha=1.0 flatten the ratings, and it did (±3%).
  Checked its hand-written formula against sklearn's predict in a test.
- **Caught in review:** Reviewing the output in a separate Claude
  chat session caught that the L2 penalty was also shrinking home
  advantage (×1.056, likely understated). Claude Code hadn't flagged
  it. Fix: scale the is_home column so the penalty barely touches it.
- **Verified:** Claude changed a test it had written. I checked the
  reason: its made-up data was additive but the model is
  multiplicative, so the test was wrong, not the model. Accepted.
- **Decisions:** Unknown or promoted teams default to league average
  for now (only matters in August); v2 idea: use the average rating
  of past promoted teams instead. Kept the name "defense" but flipped
  it so higher = better, for readability.

### 2026-12-22 · Metrics, backtest, tuning

- **Asked for:** RPS / log loss / Brier, weekly walk-forward backtest,
  grid search on 2024-25 with a guard that refuses the test seasons.
- **Helped:** Caught its own wrong RPS examples before writing tests.
  Added a "tampering" leakage test: changing future results must not
  change past predictions. Noticed fits weren't converging and left
  the model change for me to approve instead of making it.
- **Test quality:** Its first convergence test would have passed even
  with the bug (the fake data was too easy). It redesigned the data to
  include relegation, like the real league, and added a test proving
  the old setting fails, so the test can actually catch a regression.
- **Verified:** The home-advantage fix worked: ×1.056 → ×1.212.
- **Caught in review:** Best alpha was on the edge of the grid, so I
  extended it. Top settings then differed by only 0.00003 RPS, which
  is noise, not a real difference.
- **Results (validation, 2024-25):** Model RPS 0.201 vs. naive 0.236,
  Bet365 0.197, closing odds 0.196. Clearly learns real signal; about
  0.004 behind the bookmakers. Underpredicts draws (21.8% vs. 24.5%
  actual), as expected from the independence assumption → Dixon-Coles
  in v2.
- **Open:** Hull rate 2nd-best defense from only 16 matches, a
  small-sample effect at low alpha. Factor into the final settings.

### 2026-12-24 · Settings, predict command, final test, readable view

- **My call (settings):** Half-life 180, alpha 0.0003. Top alphas were
  tied within noise, so I picked a small nonzero alpha: it gives unique
  ratings and some skepticism for teams with few matches (Hull's 16).
  Resolves the "Open" item from 12-22.
- **Caught by Claude Code:** Two corrections to advice from the chat
  session: (1) the real deadline is FPL's 11:00 UTC flip, not first
  kickoff, or the command would silently predict GW18; (2) a local
  commit can be backdated, so push to GitHub as proof. Added an
  --expect-gameweek flag so a wrong gameweek stops the run.
- **Live:** GW17 (Boxing Day) predictions committed and pushed on
  12-24, before the deadline.
- **Kept honest:** Hull were favourites over Liverpool, driven by a
  small-sample defense rating. I didn't change the settings after
  seeing it; changing them would have biased the test.
- **Final test (run once, settings locked):** 540 held-out matches
  (2025-26 + 2026-27 so far). Model RPS 0.2087 vs. naive 0.2266,
  Bet365 0.2060, closing odds 0.2049. Clearly beats naive (more than 3
  standard errors); within about 0.004 of the bookmakers, too close to
  call. Draws still under-predicted (about 24% vs. 27-29% actual).
- **Helped:** Claude added a fixed end date so reruns give the same
  numbers, and a guard so other settings can't overwrite the official
  results. It also told me which claims the numbers do and don't
  support (don't claim beating the bookmakers in 2026-27).
- **Readable view:** Markdown page per run plus predictions/latest.md;
  the official CSV stays unchanged.
- **Limitation:** Claude treated a partial reply ("item 2") as approval
  for the whole plan and built it without an explicit OK. The output was
  fine this time. From now on I reply with a clear "OK, go ahead" or
  "change X, then go ahead".
