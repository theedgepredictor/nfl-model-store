# Play Value

Rates each NFL team's offense, defense and special teams from nflverse play by play, in percent against an average team, allowing for the opponent.

```
play by play ─► parts of a play (success, big gain, loss, turnover...) minus the average for that down, distance, spot, clock and score
             ─► weighted into one value ─► split into offense, defense and home field ─► offense - defense + special teams
```

```
python -m playvalue.plays      # score every play since 1999, one small file per season
python -m playvalue.fit        # fit the point values to a yardstick table and score held-out seasons
python -m playvalue.forecast   # ratings going into every game: data/matchup_cache/playvalue/before_game.parquet
python -m playvalue.backtest teams.parquet points total_yards   # teams.parquet: World.teams from matchup.pipeline.build
python -m playvalue.live save --season 2026    # winner picks with and without the ratings, before kickoff
python -m playvalue.live score --season 2026   # both need at least one played week of the season
python -m pytest playvalue/tests
```

It uses the matchup package's download cache and requirements. Play by play is needed from 1999 on; `matchup` downloads it from 2012, so put nflverse's `play_by_play_1999.parquet` to `play_by_play_2011.parquet` in the same cache folder first.

## `before_game.parquet`

One row per `game_id` and `team`, from games of earlier weeks only.

| Column | Meaning |
| --- | --- |
| `pv_off`, `pv_def`, `pv_st`, `pv_total` | Offense, defense (lower is better), special teams, and offense - defense + special teams |
| `pv_off_pass`, `pv_off_run`, `pv_def_pass`, `pv_def_run` | The same per pass and per run |
| `pv_qb_change` | How much better the starter is, per pass, than the passers the team's rating was built on. 0 when nobody is listed. For played games it is the man who started, so compare it only with a model that also knows the starter |

The average play is learned from 1999-2011 and the point values from tables up to 2010, and the settings were chosen on 2004-2016, so test on 2017 and later. One caveat: nflverse's own expected points, used for kicks, come from a model that saw many seasons.

## Agreement with published ratings

Point values were fitted on even seasons, 2000-2022. These are the 13 odd seasons, 1999-2023 (414 team seasons).

| | Correlation | Average miss | Places off |
| --- | --- | --- | --- |
| Total | 0.970 | 4.0 | 1.9 |
| Offense | 0.967 | 3.0 | 2.0 |
| Defense | 0.948 | 2.5 | 2.5 |
| Special teams | 0.858 | 1.4 | 4.1 |
| Total, from plain expected points per play | 0.936 | 5.3 | 2.6 |

The published tables are someone else's product and are not in this repository. `fit` needs them in `data/published_ratings/seasons.csv` (season, team, total, off, deff, st).

The held-out seasons were measured again after scoring bugs were fixed, but no setting was chosen on them. A table of 2026 after five weeks, which was not used in the fit, agrees at 0.93 on the total.

## Does it improve the matchup model?

Percent of squared error removed when added, with a 90% range from redrawing weeks. Both models know the announced starter and the inactive list, as a forecast an hour before kickoff does. The starter is the man who took the first snap, so a change in warmups is known a little early. `python -m playvalue.backtest` prints these.

| Team stat, adding ratings and `pv_qb_change` | 2017-2021 | 2022-2026 |
| --- | --- | --- |
| Passing yards | **+0.71** (+0.46 to +0.97) | **+0.39** (+0.04 to +0.75) |
| Total yards | **+0.55** (+0.29 to +0.80) | **+0.42** (+0.15 to +0.70) |
| Points | +0.25 (-0.00 to +0.50) | +0.02 (-0.18 to +0.23) |

| Winners right | 2017-2021 (1,355 games) | 2022-2026 (1,364) |
| --- | --- | --- |
| Matchup model | 64.5% | 66.2% |
| With ratings and `pv_qb_change` | 65.3% | 66.6% |
| Elo, ratings and `pv_qb_change` only | 65.0% | 66.1% |
| Betting line | 65.7% | 67.5% |

So it helps the yards. For winners the gain is about 10 and 5 games, too few to tell from luck, and the average margin miss does not improve in the second period.

Tried and not kept: ratings without the quarterback change, weights fitted to the next margin instead of the published tables, a blend of two forecasts, offense and defense leaning on past seasons differently, turnover luck removed, first and second down only, and a player version for passing, rushing and receiving yards.
