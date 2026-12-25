# Player ratings

One file a season, `<season>.parquet`, one row for each rated player and week. Every position but kickers, on a 0 to 99 scale. How a rating is worked out: [matchup](../../matchup/README.md).

```
python ratings_runner.py            # current season (every season when there are no files yet)
python ratings_runner.py --rebuild  # every season again, replacing saved rows
```

| Column | Meaning |
| --- | --- |
| `season` | Season, 2013 on |
| `week` | The rating is what was known **before** this week's games. Playoff weeks carry on from the regular season |
| `player_id` | nflverse (GSIS) player id |
| `name` | Player name |
| `team` | Team on that week's roster, or the latest earlier one. Empty before the player's first roster that season |
| `position` | QB, RB, WR, TE, OL, ED (edge), DI (interior line), LB, CB or S |
| `rating` | 0 to 99, against the same position that week |
| `change` | `rating` minus the week before in the same season. Empty in week 1 |
| `madden` | Madden launch rating. Empty when Madden has none, or its file for the season is not published |
| `madden_source` | `real` or `estimated`. Estimates play no part in `rating`, and older ones were made using later seasons |
| `made` | Date the row was made |

## What gets saved

- A week whose games have started keeps its saved rows. A week that has not started is replaced on each run.
- Rows for weeks already played when a file was first made come from today's nflverse data, which revises old seasons. `made` shows it.
- Nothing is saved when a finished game's stats are not out yet, or when a check fails: a repeated player, a rating outside 0 to 99, a missing position or team, under 95% of last week's players, or a newest week behind the schedule.

## Known limits

- A week's rank is against everyone on a roster at any point that season, so a later signing can move an earlier rating a little (up to about 1 point in 2024).
- 2013 and 2018 ratings can shift by several points when later games of the same season are removed (the first season of a data source has nothing earlier to measure against). Other seasons do not change.
- Week 1 of a new season appears once its first game has stats.
