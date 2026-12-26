# Season simulation

Plays the rest of an NFL season many times and counts how often each team makes the playoffs, wins its division, gets the
first seed, wins its conference and wins the Super Bowl.

```
finished games (fixed) ─┐
unplayed games ─ win chance from matchup/ ─► play once ─► seeds by the NFL's rules ─► bracket ─► champion
                                              └── repeat 20,000 times, count ──► data/season_sim/<season>.json
```

```
python -m season.project  --season 2026 --refresh   # the season file
python -m season.backtest --season 2026             # past seasons; its result goes into the next season file
python -m pytest season/tests
```

Run `season.project` before each day's first kickoff: a game under way keeps the chance saved by the last run.

## Season file

| Field | Meaning |
| --- | --- |
| `season`, `week`, `made`, `runs`, `random_seed`, `model` | what was run |
| `champion` | the most likely Super Bowl winner |
| `teams[]` | `code`, `conference`, `division`, `wins`, `losses`, `ties`, `rating` (points better than an average team), `average_wins` (a tie counts half), `seed_chances` |
| `teams[].chances` | `playoffs`, `division`, `first_seed`, `conference`, `super_bowl`, from 0 to 1 |
| `teams[].status` | the same five: `clinched`, `out` or `open` |
| `games[]` | unfinished games: `id`, `week`, `kickoff`, `home`, `away`, `home_win`, `under_way` |
| `backtest` | seasons scored, Brier score for making the playoffs against Elo alone and equal chances, each past champion's chance |

The same seed gives the same file, apart from `made`.

## How it works

- **Games this week** use the win model's own chance. Later games use each team's recent strength (recent games count more),
  because their lineups and injuries are not known yet.
- **Doubt about a team** is drawn once per run, so a team that is better than rated is better all season. The luck of each
  game is narrowed to match, so no single game's chance moves.
- **Another model** drops in by writing another `rate` function (see `strength.py`).
- **Seeding** follows the NFL's tie-breaking procedures and matches the real playoffs for every season from 2002 to 2025.

## Limits

- A simulated game has no score, so ties that survive strength of schedule are drawn at random and counted.
- `clinched` and `out` come from win counts, so a place that is certain only through a tie-breaker shows `open`.
- The doubt setting and the averaging length were picked on the same seasons the backtest scores, and the differences
  between settings are small. The lead over Elo is small too.
- No betting lines are used.
