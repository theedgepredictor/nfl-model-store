# Football metrics: what exists and what to test first

A catalog of 720 metrics from [nflverse](https://github.com/nflverse), public models and published studies, checked in December 2026.

```
nflverse data sets ─┐
public models ──────┼─> catalog.csv ─> ranked tests (below) ─> held-out check ─> keep, or log as tried
published studies ──┘        │
                             └─ source_ids ─> sources.csv (credit, licence, link)
```

| File | What it holds |
| --- | --- |
| [catalog.csv](catalog.csv) | One row per metric: meaning, source, how it is worked out, first season, whether it is known before kickoff, what it helps, whether we use it, evidence, test idea |
| [sources.csv](sources.csv) | One row per source: who made it, where it was collected from, licence or terms, credit line, links, what we use it for |
| [summary.md](summary.md) | Counts by family, evidence and priority |

## What to test first

"Evidence" says how good the reason is. **Guess** means nobody we read has shown it works. Nothing here has been shown to improve our projections yet.

| # | Test | Helps | Evidence | Data |
| --- | --- | --- | --- | --- |
| 1 | Expected instead of actual interceptions | Passer and defense interceptions | Published. Expected rate explains 30% of next season's rate, the actual rate 21% | nflverse expected-opportunity tables, 2006 on |
| 2 | Ranges fixed for small counts, players hurt mid-game, and past coverage | Low and high estimates | Methods published, effect here a guess. Small-count ranges are too wide now | Our own past projections |
| 3 | Fewer snaps in a player's first three games back | Playing time, and every stat after it | Published for hamstrings: 89%, 93%, 96% of normal snaps, against 97% usually. Not rechecked | Injury reports, snap counts, 2013 on |
| 4 | Drives per game × points per drive, with today's kickoff rules | Team points, totals | Guess. The rule change is solid: 33% of kickoffs returned in 2024, 74% in 2025 | Play by play, 1999 on |
| 5 | Each pass rusher's pressure rate, added up for who is playing | Sacks, passing | Practitioner. Rushers' pressure rate repeats better than sacks (r 0.71 against 0.49) | Pro Football Reference weekly, 2018 on |
| 6 | Share of the quarterback's first looks | Targets, receiving | Guess | FTN charting, 2022 on |
| 7 | Tackles per chance to make one | Tackles | Practitioner, no accuracy number | Snap counts and play by play; who was on the field comes only after the season |
| 8 | Margin rating with a prior and its own uncertainty | Winner, early weeks | Practitioner. After four games it explains 31% of later margin, a simple rating 27%. Possibly scored on seasons it was tuned on | Schedules, 1999 on |
| 9 | Tie habits to the play-caller, not the head coach | Pass or run lean, blitzes | Published for blitzes (r 0.83 same caller, 0.44 new caller). Guess for offense | Needs our own play-caller table |
| 10 | Quarterback and receivers move together in one simulation | Game simulation, combined ranges | Practitioner. Their misses correlate at +0.32 over 870 games | Our own past projections |
| 11 | Field goal or go for it, by coach and spot | Kicker stats | Published decision data; use for kickers is a guess | Play by play |
| 12 | Interception-worthy throws | Passer interceptions, game reviews | Guess | FTN charting, 2022 on |

Expected yards and touchdowns, end-zone and deep targets, line yards, and team pressure per dropback are already being tested, so they are not ranked.

**Early weeks and betting lines.** Preseason win totals explain 25% of later margin after one game, against 18% for a simple rating (practitioner, same caveat as test 8). Using them would make our number lean on the market, so treat them as a yardstick first. For any claim of an edge, compare against the closing line with the bookmaker's cut removed. Telling a 55% picker from a coin flip takes about 617 games.

## How to test

- Choose settings on 2017-2021 and check once on 2022-2026. FTN charting starts in 2022: choose on 2022-2024, check on 2025-2026. New-rule kickoffs start in 2024: choose on 2024-2025, check on 2026.
- Test one idea at a time. An idea has to help in both periods. With this many ideas, some will look good by luck.
- Use only what was known before kickoff. The `known_before_kickoff` column says so for every metric.
- Both periods have been looked at many times. Projections saved before kickoff are the only clean test.
- The expected-opportunity tables come from a model trained on 2006-2020, so results inside those years are flattering.

## Already tested, no need to repeat

| Idea | Result |
| --- | --- |
| Turnover, interception, fumble and late-down luck taken out of team form | No reliable gain. Still useful to explain a played game |
| Offensive line continuity | No gain, and a [published study](https://www.sportsinfosolutions.com/?p=7037) found no consistent one |
| Opening scripted plays, second-half adjustments, pace with a lead, referee crews | No gain |
| Boom-or-bust history of a player | Adds nothing beyond position and projection size |
| Regulars back from injury, as a team points factor | No gain. Test 3 is about the player's own snaps, which is untested |
| Our own opponent-adjusted success rating | Small gain for passing and total yards in both periods, none for winners |
| Share of last season's players still here | Closest miss. Largest in weeks 1 to 6, so test it live at the start of next season |

Also skip: cornerback against receiver matchups (no free source says who covers whom), revenge games, and anything live that needs routes, personnel or coverage type.

## What nflverse publishes

| Data set | Seasons | Refresh | In our model | Worth taking |
| --- | --- | --- | --- | --- |
| Play by play | 1999 on | Nightly | Yes | Drives, field position, kickoffs |
| Player and team stats | 1999 on | Nightly | Yes | |
| Schedules, lines, venues | 1999 on | Game days | Yes | Past temperature and wind are measured, not forecast |
| Rosters, injuries, depth charts | Weekly 2002, 2009, 2001 on | Daily | Yes | Return from injury |
| Snap counts | 2013 on | Several times a day | Yes | |
| Pro Football Reference advanced | 2018 on, weekly | Several times a day | Defense only | Pressure on the quarterback |
| Next Gen Stats | 2016 on | Nightly | Loaded, not used | Lists only players above a minimum workload, so averages lean toward good games |
| FTN charting | 2022 on | Within 48 hours | No | First looks, interception-worthy throws, play action, blitzers |
| Participation (routes, personnel, coverage) | 2016 on | After the season | No | Preseason starting points only |
| Expected opportunity ([ffopportunity](https://github.com/ffverse/ffopportunity)) | 2006 on | Weekly | No | Expected interceptions, yards, touchdowns |
| ESPN QBR | 2006 on | Weekly | Loadable | Low |
| Combine, draft picks | 2000, 1980 on | Yearly | Partly | Rookies |
| Contracts, trades, officials | Varies | Varies | No | Low |

## Public models worth knowing

| Project | Licence | Use |
| --- | --- | --- |
| [nflfastR](https://github.com/nflverse/nflfastR), [fastrmodels](https://github.com/nflverse/fastrmodels) | MIT | Source of play values; its field goal model is unused here |
| [nfl4th](https://github.com/nflverse/nfl4th) | MIT | Fourth-down choices in game reviews |
| [nflseedR](https://github.com/nflverse/nflseedR) | MIT | Tiebreakers and season simulation |
| [ffopportunity](https://github.com/ffverse/ffopportunity) | GPL-3.0 code, CC BY-SA 4.0 data | Test 1 |
| [nfelo](https://github.com/greerreNFL/nfelo) | Own licence: outputs may be republished, code may not be run or changed | Comparison only |
| [nfelosrs](https://github.com/greerreNFL/nfelosrs) and the author's other projects | None stated | Ideas only (test 8) |
| [NFL_public](https://github.com/samhoppen/NFL_public) | None stated | Has play-callers by game, but we can't reuse the file (test 9) |
| [NFL-Tendencies](https://github.com/zcalvert29/NFL-Tendencies) | MIT app code | Ideas for play-caller habits |

## Licences to settle before publishing

This is a reading of the terms, not legal advice. The exact wording and links are in [sources.csv](sources.csv).

| Source | In use? | Concern |
| --- | --- | --- |
| Madden ratings (EA) | Yes, as a starting rating | Personal, noncommercial use only, no extraction |
| Pro Football Reference | Yes, snaps and defense, through nflverse | Asks people not to build sites from scraped data |
| ESPN | Comparison only | Personal, noncommercial use |
| Next Gen Stats (NFL) | Loaded, not in the model | Personal, noncommercial use |
| FantasyPros ranks | Loadable | One personal copy |
| FTN charting, participation, expected opportunity | No | CC BY-SA 4.0. Numbers we publish from them may have to carry the same licence |
| Open-Meteo | Yes | The free service is noncommercial |

nflverse's CC BY 4.0 covers its own release. It does not settle the rights of the companies the data came from.

## How far to trust this

- 720 rows: 39 tested by us, 189 from published studies, 156 from practitioners, 336 guesses.
- 358 evidence claims were reopened against their pages: 221 held up, 101 were corrected, 14 were unsupported and downgraded, 22 pages could not be opened. Claims marked "Not rechecked" were read once.
- The people and public-model rows were not checked a second time. Academic preprints were checked on their abstracts only.
- Two of the ranked tests rest on figures from paid or private data (PFF), so the free version may be weaker.

## Changing it

Edit `catalog.csv` or `sources.csv`, then run:

```
python research/metrics/build_catalog.py
python -m unittest discover research/metrics
```

When a test finishes, set `use_status`, set `evidence_level` to `tested by us`, and put both periods' numbers in `evidence`.
