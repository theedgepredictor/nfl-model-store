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

## Results, 2019 to week 15 of 2026

Each season is predicted by models trained only on earlier ones. But some settings and the choice of factors were made while looking at these same seasons, so expect new games to go slightly worse.

| 2,185 games | Winner right | Margin miss | Points miss |
| --- | --- | --- | --- |
| Betting line | 66.4% | 9.77 | 7.26 |
| Ours, without the line | 65.4% | 9.98 | 7.39 |
| Elo | 63.6% | 10.13 | 7.58 |

Where ours differed from the line by more than 3 points it was on the right side 50.3% of the time (475 games). It is not a betting edge.

The win chances can be taken at face value: games it gave a 70-80% chance (374) were won 75% of the time.

Only this winner and points number is free of betting lines. The player and team stats below use the line of the game being predicted, on purpose, because it makes them a little closer.

**Ratings** predict the next game better than the Madden launch rating or the season average at all 10 positions. The gain is large for running backs and tight ends, and tiny for corners, safeties and linebackers.

**Player stats** beat a recent average on all 20 stats. Against ESPN's saved projections (2019-2025, typical miss, lower is better):

| | Ours | ESPN | Average of both |
| --- | --- | --- | --- |
| Passing yards | 74.6 | 78.2 | 74.8 |
| Pass attempts | 8.68 | 8.93 | 8.66 |
| Rushing yards | 18.6 | 18.4 | 18.3 |
| Rushes | 2.91 | 2.87 | 2.82 |
| Receiving yards | 26.8 | 26.8 | 26.5 |
| Targets | 2.48 | 2.47 | 2.45 |
| Receptions | 1.94 | 1.94 | 1.92 |

- Not a proven fair test. ESPN's files were saved after each season, so they may hold updates made after kickoff. They already leave out players scratched on the day, so this table gives us the inactive lists and the quarterback who actually started (`--inactives`). Without that help our lead on quarterbacks shrinks: passing yards 77.0 against 78.5, completions level (6.34 against 6.35), and ESPN is ahead on pass attempts (8.97 against 9.06) and slightly ahead on receptions. ESPN stays slightly ahead on rushing and targets either way.
- About 2% of ESPN's rows have yards that contradict its own fantasy total (one shows 1,547 receiving yards). They are left out; keeping them would make ours look much better than it is.
- Player and team stats use the closing betting line. Without it (`--no-line`) passing yards get 0.8% worse and nearly everything else less than that.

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

ESPN is still slightly ahead on rushes, rushing yards and targets. A game simulation was not built: it gives ranges, not better averages, and the win chances already match what happened.

The ratings of the opposing position group, such as the corners a receiver faces, do not reliably improve any player stat. Taking them out does not either, so they stay. What a defense has given up to a position does help sacks, tackles for loss and passes defended.

## Limits

- Settings (ridge strength, tree count, ball-share features) were chosen partly on seasons in the results above, so expect slightly worse on new games.
- Past weather is what was measured at kickoff, not a forecast. nflverse also revises old seasons, so a value pulled today may differ from what was known then.
- Projections saved before kickoff are the only clean test. Rerunning `matchup.project` onto a saved file updates games still to come and never one that has kicked off. In week 16 of 2026, Houston at Philadelphia was first saved after kickoff and is not scored.
- Upcoming games use the starting quarterback in the nflverse schedule unless he is on a reserve list, then the likeliest one on the roster.
- Estimated Madden ratings count as missing. The older files hold estimates that used later seasons. The marked estimates in [nfl-madden-data PR 2](https://github.com/theedgepredictor/nfl-madden-data/pull/2) were tested too, and made no real difference (winners 65.5% with them, 65.4% without).
- Player pairs go by position and playing time. No free source says which corner covers which receiver.
- Playoff odds use a simplified tiebreak.
- Until that pull request is merged there is no Madden 27 file here: 2026 ratings carry on from 2025, and rookies start from their draft slot's average. No code change is needed after it.
- Linemen have no stats of their own; they share their line's result.

Data: [nflverse](https://github.com/nflverse/nflverse-data) (CC BY 4.0), forecasts by [Open-Meteo](https://open-meteo.com), news tone by [GDELT](https://www.gdeltproject.org).
