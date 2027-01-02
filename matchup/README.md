# Matchup projections

Projects one week of NFL games: a rating and stat line for every expected player, team stats, points and the winner. Prototype.

```
nflverse files ─► context (Elo, travel, weather, coach, importance, news)
              ├► ratings (0-99, updated after every game) ─► expected snaps (injuries, depth chart) ─► unit strength
              └► team form                                                                              │
                              team points, winner and stats  ◄──────────────────────────────────────────┘
                              player stat lines, using the team numbers and the opponent's ratings
```

```
pip install -r matchup/requirements.txt
python -m matchup.project  --season 2026 --week 16 --out week.json --refresh
python -m matchup.backtest --season 2026
python -m matchup.score    data/matchup_projections/*.json   # saved weeks, once played
python -m matchup.importance --season 2026   # which KPIs each model leans on, into docs/
python -m pytest matchup/tests
```

Files are cached in `data/matchup_cache` (about 400 MB, git-ignored); set `MATCHUP_DATA` to move them.

## Shared-input points in shadow

The shadow CLI consumes a dated feature-store matchup snapshot. It uses home-field status, offensive pass and rush EPA, and the opposing defense's pass and rush EPA. Each side gets a points forecast. The points difference feeds the same win probability calculation as the existing matchup model.

Fit offline from a Parquet file of shared team rows from earlier seasons, with one row per `edge_game_id` and `team`. Each row carries its `availability_mode`, `as_of` at or before `kickoff`, final `points`, and offset-bearing `final_available_at` after kickoff. Freeze the fit before scoring the target season. Write both commands' JSON output to a scratch directory.

```sh
python -m matchup.shadow fit --training training.parquet --target-season 2026 --training-cutoff 2026-09-01T00:00:00Z > fit.json
python -m matchup.shadow score --snapshot SNAPSHOT_DIR --fit fit.json --fit-sha256 FIT_DIGEST > shadow.json
```

Use the SHA-256 hex digest of `fit.json` for `FIT_DIGEST`. Score verifies the fitted artifact and the producer's snapshot, then emits one forecast per permanent game ID and team. The output includes the snapshot manifest, fit digest and training availability modes. A replay built with reconstructed availability requires the explicit `--allow-reconstructed` flag. Compare candidate and baseline forecasts at the same cutoff and score only games with eligible final results. The existing weekly projection command is `matchup.project`.

## Results, 2019 to week 15 of 2026

Each season is predicted by models trained only on earlier ones. But some settings and the choice of factors were made while looking at these same seasons, so expect new games to go slightly worse. Choosing the factors again each year from earlier seasons only gives 65.0% and 10.00, which is the fairer number for the winner.

| 2,186 games | Winner right | Margin miss | Points miss |
| --- | --- | --- | --- |
| Betting line | 66.4% | 9.77 | 7.26 |
| Ours, without the line | 65.3% | 9.98 | 7.38 |
| Elo | 63.6% | 10.13 | 7.58 |

Where ours differed from the line by more than 3 points it was on the right side 50.3% of the time (475 games). It is not a betting edge.

The win chances can be taken at face value: games it gave a 70-80% chance (374) were won 75% of the time.

Only this winner and points number is free of betting lines. The player and team stats below use the line of the game being predicted, on purpose, because it makes them a little closer.

**Ratings** predict the next game better than the Madden launch rating or the season average at all 10 positions. The gain is large for running backs and tight ends, and tiny for corners, safeties and linebackers.

**Player stats** beat a recent average on all 29 stats, in 2017-2021 and again in 2022-2026. Typical miss, lower is better:

| | Ours 2017-21 | Average | Ours 2022-26 | Average |
| --- | --- | --- | --- | --- |
| Passing yards | 85.7 | 92.1 | 80.9 | 89.2 |
| Pass attempts | 10.61 | 11.46 | 10.16 | 11.31 |
| Completions | 7.09 | 7.65 | 6.83 | 7.55 |
| Passing touchdowns | 1.14 | 1.21 | 1.08 | 1.16 |
| Interceptions | 0.89 | 0.96 | 0.84 | 0.91 |
| Sacks taken | 1.67 | 1.80 | 1.71 | 1.84 |
| Passing air yards | 107.5 | 114.6 | 102.3 | 111.6 |
| Passing first downs | 4.39 | 4.71 | 4.07 | 4.45 |
| Rushes | 2.75 | 3.11 | 2.61 | 2.97 |
| Share of team rushes | 0.089 | 0.105 | 0.082 | 0.096 |
| Rushing yards | 16.6 | 18.0 | 16.2 | 17.5 |
| Rushing touchdowns | 0.273 | 0.292 | 0.274 | 0.292 |
| Rushing first downs | 0.99 | 1.06 | 1.01 | 1.08 |
| Targets | 2.23 | 2.41 | 2.09 | 2.24 |
| Share of team targets | 0.062 | 0.067 | 0.061 | 0.066 |
| Receptions | 1.71 | 1.82 | 1.62 | 1.72 |
| Receiving yards | 23.4 | 25.0 | 22.0 | 23.5 |
| Receiving air yards | 26.5 | 28.2 | 25.0 | 26.7 |
| Receiving touchdowns | 0.376 | 0.402 | 0.359 | 0.384 |
| Receiving first downs | 1.17 | 1.24 | 1.09 | 1.16 |
| Tackles | 2.13 | 2.32 | 2.13 | 2.35 |
| Sacks | 0.341 | 0.362 | 0.337 | 0.359 |
| Quarterback hits | 0.561 | 0.594 | 0.550 | 0.584 |
| Tackles for loss | 0.461 | 0.492 | 0.474 | 0.504 |
| Passes defended | 0.484 | 0.519 | 0.476 | 0.512 |
| Interceptions made | 0.201 | 0.215 | 0.191 | 0.204 |
| Field goals | 1.20 | 1.27 | 1.22 | 1.32 |
| Field goal tries | 1.28 | 1.37 | 1.29 | 1.39 |
| Extra points | 1.40 | 1.52 | 1.34 | 1.49 |

**Against ESPN's saved projections**, 2019-2025. The gain is the squared error removed, with a 90% range over games. We are clearly ahead on 7 of 12 stats and clearly behind on none:

| | Ours | ESPN | Gain | |
| --- | --- | --- | --- | --- |
| Passing yards | 73.7 | 78.2 | +11.2% (9.2 to 13.3) | Ahead |
| Completions | 6.03 | 6.31 | +8.7% (6.8 to 10.7) | Ahead |
| Pass attempts | 8.62 | 8.93 | +6.8% (4.9 to 8.6) | Ahead |
| Passing touchdowns | 1.104 | 1.125 | +3.7% (2.3 to 5.0) | Ahead |
| Interceptions | 0.863 | 0.872 | +2.0% (0.9 to 3.0) | Ahead |
| Receiving yards | 26.7 | 26.8 | +1.1% (0.4 to 1.8) | Ahead |
| Receiving touchdowns | 0.438 | 0.439 | +0.4% (0.1 to 0.8) | Ahead, barely |
| Receptions | 1.94 | 1.94 | +0.6% (-0.1 to 1.3) | Level |
| Targets | 2.47 | 2.47 | 0.0% (-0.7 to 0.8) | Level |
| Rushing touchdowns | 0.333 | 0.333 | 0.0% (-0.8 to 0.8) | Level |
| Rushes | 2.87 | 2.87 | -0.3% (-1.9 to 1.3) | Level: behind in 2019-2021 (-4.0%), ahead in 2022-2025 (+2.5%) |
| Rushing yards | 18.5 | 18.4 | -0.9% (-2.1 to 0.3) | Level: behind in 2019-2021 (-3.9%), level in 2022-2025 (+1.3%, -0.3 to 2.8) |

- Not a proven fair test. ESPN's files were saved after each season, so they may hold updates made after kickoff. They already leave out players scratched on the day, so this table gives us the inactive lists and the quarterback who actually started (`--inactives`).
- Without that help our lead shrinks. We stay ahead on passing yards (75.8 against 78.5), completions (6.25 against 6.36), passing touchdowns and interceptions, and pass attempts are close (8.94 against 8.97). ESPN is then ahead on rushes (2.87 against 2.92), rushing yards (18.4 against 18.6) and targets (2.48 against 2.49).
- About 2% of ESPN's rows have yards that contradict its own fantasy total (one shows 1,547 receiving yards). They are left out; keeping them would make ours look much better than it is.
- Player and team stats use the closing betting line (`--no-line` leaves it out).

## How sure each number is

Each saved number has a low and a high that should hold 80% of games, or for rare things the chance of at least one. They come from how far past projections of about the same size missed. Each season below was scored with ranges fitted only on earlier ones. The saved table is fitted on 2015-2025, so ranges on a rerun of an earlier season have seen its results.

| Held inside the range | 2017-2021 | 2022-2026 |
| --- | --- | --- |
| Passing yards | 77.5% | 82.2% |
| Rushing yards, where the high is above zero | 79.4% | 80.6% |
| Receiving yards | 80.4% | 81.4% |
| Team points | 82.1% | 83.0% |
| Team passing yards | 78.7% | 81.5% |
| Team rushing yards | 79.2% | 82.5% |
| Pass attempts, completions | 80.0%, 80.9% | 83.7%, 83.2% |
| Passing first downs | 81.2% | 85.9%, too wide |
| Whole-number stats (targets, receptions, rushes, tackles) | 84-88% | 85-89% |

Small whole numbers cannot land on exactly 80%, so theirs run wide. The chance of at least one is off by 0.2 to 1.1 points on average for touchdowns by runners and receivers and for defenders, by 1.3 to 3.4 for passers, and by 0.8 to 3.4 for kickers.

Players also get a label, steady to volatile, with chances to boom (over 1.5 times the projection) or bust (under half). Volatile players busted 58% of the time in 2022-2026 and steady ones 17%, both as projected. The label comes from position and size of projection, so it describes the role, not the player's own character.

## What each factor is worth

Change in the squared error of a team's points when the factor is added to the others, with a 90% range, and the change in the typical miss on team yards. Positive helps.

| Factor | Points | Passing yards | Rushing yards | Verdict |
| --- | --- | --- | --- | --- |
| Weather | +0.95 (0.64 to 1.25) | +1.0% | 0.0% | Used |
| Team form | +0.75 (0.35 to 1.15) | +0.9% | +1.6% | Used |
| Player ratings | +0.42 (0.09 to 0.75) | +0.9% | +0.3% | Used. Includes how far today's quarterback is from the ones who built the team's form, which helps passing yards in both periods but not points in 2022-2026 |
| Injuries | -0.07 (-0.32 to 0.18) | -0.1% | 0.0% | Used, unproven here. Most of their effect is in expected snaps |
| Game importance | +0.03 (-0.07 to 0.13) | 0.0% | 0.0% | Used, unproven |
| Coaching | +0.01 (-0.16 to 0.18) | -0.1% | +0.2% | Used, though it only helps rushing yards: nothing for points, and passing yards get slightly worse |
| Travel and rest | -0.10 (-0.25 to 0.05) | +0.1% | +0.1% | Shown, not used |
| News tone | -0.03 (-0.08 to 0.01) | 0.0% | 0.0% | Shown when downloaded, not used. GDELT, all 32 teams, 2017 on |

## Also tried, not used

30 other versions of these factors were added one at a time and scored on team points, passing yards and rushing yards. An idea had to help on 2017-2021 and again on 2022-2026. None did by an amount that matters.

| Group | Tried |
| --- | --- |
| Travel and rest | Short week or bye, rest edge over the opponent, early body clock, west coast team at night, road trips in a row, miles over three weeks, long trips only |
| Importance | Eliminated, nothing left to play for, late season only, more at stake than the opponent |
| Weather | Strong wind, heat, dome team in the cold, warm-city team in the cold, wind against passing teams, wet with wind |
| Injuries | Starters out by group, two or more out in one group, questionable starters, starters who missed practice, quarterback playing hurt, quarterback change, inexperienced quarterback |
| Coaching | Interim coach, first season, record against the line, against Elo and after a bye, scoring under this coach |
| Play by play | Team strength from play by play is already in team form. Capping freak plays and counting settled games less made rushing yards 0.5% worse and helped nothing |
| Model | Predicting the margin directly instead of each team's points, boosted trees instead of the ridge (0.6 to 1.8% worse on squared error), and the average of both (level) |

The closest were a rest edge, which took about 0.2% off the squared error of rushing yards in both periods, and a quarterback change, about 0.1% and 0.3% on passing yards. With this many tries, gains that small are expected by luck. Both are worth another look after more seasons.

### Player stats

Squared error removed on 2017-2021 and then 2022-2026, by the same rule.

| Tried | Rushes | Targets | Receptions | Verdict |
| --- | --- | --- | --- | --- |
| What the team lately gave its first, second and third man at the position | 0.9%, 0.3% | 0.4%, 0.3% | 0.3%, 0.2% | **Used.** Also helps rushing yards (0.7%, 0.5%) |
| Quarterback runs taken out of team rushes | 0.3%, 0.1% | 0.1%, 0.2% | 0.1%, 0.2% | Adds little on top of the first |
| An absent teammate's work, split within his position | 0.2%, 0.1% | 0.1%, 0.0% | 0.2%, 0.1% | Adds little on top of the first |
| How settled a player's recent share is | 0.2%, 0.1% | 0.1%, 0.2% | 0.2%, 0.0% | Not used |
| Work per snap | 0.5%, 0.0% | 0.1%, 0.1% | 0.1%, 0.1% | Not used |
| Work near the goal line | 0.1%, -0.2% | 0.0%, 0.0% | 0.0%, 0.0% | Not used |
| Work when ahead or behind, against the expected score | 0.2%, -0.1% | 0.2%, 0.0% | 0.2%, 0.0% | Not used |
| More, smaller training steps | 0.1%, 0.2% | 0.0%, 0.1% | 0.1%, 0.1% | Helps a little, takes over twice as long |

| **Moving each player halfway to where his team adds up to its projected total** | 1.1%, 0.7% | 0.2%, 0.1% | 0.1%, 0.1% | **Used.** The biggest gain: also rushing yards (1.5%, 0.9%), receiving yards (0.3%, 0.4%) and touchdowns |
| How two backs or receivers split the work when both play | -0.1%, 0.1% | 0.2%, 0.1% | 0.1%, 0.1% | Not worth its code |
| Places by expected instead of actual work | 0.1%, 0.0% | 0.1%, 0.1% | 0.1%, 0.0% | Not worth its code |
| Averaging in a squared-error model | -0.1%, -0.2% | 0.0%, 0.1% | 0.0%, 0.0% | Not used |

The next round had to pass the same two periods, on top of everything above:

| Used | Squared error removed, 2017-2021 then 2022-2026 |
| --- | --- |
| Passers: half trees, half a straight-line model on finished starts and rates pulled toward average | attempts 2.2%, 1.6%; completions 2.6%, 1.8%; yards 3.0%, 2.0%; touchdowns 0.9%, 1.0%; interceptions 0.9%, 1.2%; sacks 1.2%, 1.3% |
| Runners: who is back or out, the lead role, goal line work, quarterback runs, and a second route through share of team rushes | rushes 1.6%, 2.0%; share 3.0%, 3.2%; yards 2.6%, 1.6% |
| Receivers: targets per snap times expected snaps, draft pick, and learning again during the season | targets 0.7%, 0.7%; receptions 0.5%, 0.5%; yards 1.0%, 0.7% |
| Kickers: a straight line on expected points and weather | field goals 2.5%, 1.8%; tries 3.6%, 1.8%; extra points 3.7%, 2.7% |
| Tackles: halfway to a team total that allows for how freely each stadium's scorer gives assists | 0.6%, 0.5% |
| Teams: the stat's own past for and against, and more pull toward average on turnovers | rushing yards 1.0%, 1.0%; sacks 1.1%, 1.3%; penalty yards 1.1%, 1.3%; completions 0.7%, 1.4%; the others 0.2% to 0.8% |

| Tried in that round, not used | Why |
| --- | --- |
| About 23 more receiver inputs, and all of these for receiving touchdowns | Nothing in both periods |
| The depth chart alone for runners | Nothing once snaps are known |
| Value per play allowing for the opponent, line yards | Nothing for players |
| Quarterback runs by kind, on their own | Nothing |
| Predicting the share first for targets | Worse than targets directly |
| Play Value ratings for team yards | Passing yards 0.6%, 0.3% and total yards 0.4%, 0.3% with the line; the later period could be luck |

Random numbers fed in as an input "gained" up to 0.4% on pass attempts, so passing gains of that size mean nothing. The new inputs leave points and the winner alone.

A game simulation of player stats was not built: it gives ranges, not better averages, and the win chances already match what happened.

The ratings of the opposing position group, such as the corners a receiver faces, do not reliably improve any player stat. Taking them out does not either, so they stay. What a defense has given up to a position does help sacks, tackles for loss and passes defended.

## Limits

- Settings (ridge strength, tree count, ball-share features) were chosen partly on seasons in the results above, so expect slightly worse on new games.
- Past weather is what was measured at kickoff, not a forecast. nflverse also revises old seasons, so a value pulled today may differ from what was known then.
- Projections saved before kickoff are the only clean test. Rerunning `matchup.project` onto a saved file updates games still to come and never one that has kicked off. In week 16 of 2026, Houston at Philadelphia was first saved after kickoff and is not scored.
- Upcoming games use the starting quarterback in the nflverse schedule unless he is on a reserve list, then the likeliest one on the roster.
- Estimated Madden ratings count as missing. The older files hold estimates that used later seasons. The marked estimates in [nfl-madden-data PR 2](https://github.com/theedgepredictor/nfl-madden-data/pull/2) were tested too, and made no real difference (winners 65.5% with them, 65.4% without, on the earlier version).
- Player pairs go by position and playing time. No free source says which corner covers which receiver.
- Playoff odds use a simplified tiebreak.
- Until that pull request is merged there is no Madden 27 file here: 2026 ratings carry on from 2025, and rookies start from their draft slot's average. No code change is needed after it.
- Linemen have no stats of their own; they share their line's result.

Data: [nflverse](https://github.com/nflverse/nflverse-data) (CC BY 4.0), forecasts by [Open-Meteo](https://open-meteo.com), news tone by [GDELT](https://www.gdeltproject.org).
