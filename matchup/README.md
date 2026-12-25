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
python -m pytest matchup/tests
```

Files are cached in `data/matchup_cache` (about 400 MB, git-ignored); set `MATCHUP_DATA` to move them.

## Results, 2019 to week 15 of 2026

Each season is predicted by models trained only on earlier ones.

| 2,184 games | Winner right | Margin miss | Points miss |
| --- | --- | --- | --- |
| Betting line | 66.4% | 9.77 | 7.26 |
| Ours, without the line | 65.6% | 10.00 | 7.42 |
| Elo | 63.6% | 10.13 | 7.58 |

Where ours differed from the line by more than 3 points it was on the right side 49.6% of the time (498 games). It is not a betting edge.

- **Ratings** predict the next game better than the Madden launch rating or the season average at all 10 positions. The gain is large for running backs, small for corners, safeties, linebackers and interior linemen.
- **Player stats** beat a recent average on all 20 stats. Against ESPN's saved projections (2019-2025) ours are closer on yards, completions and passing touchdowns, and ESPN is closer on rushes, targets, receptions and pass attempts. The average of the two beats both on all 12 stats.

## What each factor is worth

Change in the squared error of a team's points when the factor is added to the others, with a 90% range. Positive helps.

| Factor | Points | Verdict |
| --- | --- | --- |
| Weather | +0.96 (0.64 to 1.27) | Used |
| Team form | +0.79 (0.38 to 1.22) | Used |
| Player ratings | +0.17 (-0.08 to 0.44) | Used. They overlap with injuries: added to team form alone they clearly cut the margin error, and they help team passing yards by 0.7% |
| Injuries | +0.09 (-0.20 to 0.37) | Used. Most of their effect is in expected snaps |
| Game importance | +0.04 (-0.06 to 0.13) | Used, unproven |
| Coaching | -0.01 (-0.18 to 0.15) | Used for rushing volume (0.2% better), nothing for points |
| Travel and rest | -0.10 (-0.25 to 0.05) | Shown, not used |
| News tone | not measured | Shown when downloaded (GDELT, 2017 on), not used |

## Limits

- Settings (ridge strength, tree count, ball-share features) were chosen partly on seasons in the results above, so expect slightly worse on new games.
- Past weather is what was measured at kickoff, not a forecast. nflverse also revises old seasons, so a value pulled today may differ from what was known then.
- ESPN's files were saved after each season and already leave out late scratches.
- Player pairs go by position and playing time. No free source says which corner covers which receiver.
- Playoff odds use a simplified tiebreak.
- No Madden 27 file yet: 2026 ratings carry on from 2025, and rookies start from their draft slot's average.
- Linemen have no stats of their own; they share their line's result.

Data: [nflverse](https://github.com/nflverse/nflverse-data) (CC BY 4.0), forecasts by [Open-Meteo](https://open-meteo.com), news tone by [GDELT](https://www.gdeltproject.org).
