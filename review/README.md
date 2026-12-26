# Game reviews

What we projected against what happened, for every played game: the score, team stats, player stats, why it missed, and which misses turn into a tested new metric.

```
projection from before kickoff ─┐
final score and stats ──────────┼─> miss ─> outside the 80% range? ─ no ─> ordinary variance
plays, snaps, injuries, weather ┘                              └ yes ─> cause, evidence, how sure
                                                                         │
                      could we have known? ─> idea ─> tested on two held-out periods ─> trial, or logged as failed
```

```
python -m review.tables --season 2026   # heavy: rebuild past projections by walking forward
python -m review.run    --season 2026   # write data/game_reviews/2026_<week>.json and index.json
python -m review.lead                   # a closer look at the best lead so far
python -m review.spike                  # test the candidate metrics, write data/game_reviews/ideas.json
python -m pytest review/tests
```

## Files

`data/game_reviews/index.json`: `{made, seasons: [{season, games, winner_right, margin_miss, line_winner_right, line_margin_miss, in_range, saved_games, causes: {cause: n}, weeks: [..]}], causes: {cause: {label, group, about}}}`

`data/game_reviews/<season>_<week>.json` (week without a leading zero, the same as the projections): `{season, week, made, games: [game]}`

| Field of a game | What it holds |
| --- | --- |
| `id`, `kickoff`, `home`, `away` | nflverse game id and team codes |
| `source` | `saved` (written before kickoff) or `rebuilt` (made afterwards from what was known before; never count it as a live record). `made` is when |
| `projected`, `actual`, `line` | `{home, away, margin, total}` points, home minus away; `projected` adds `home_win` (0 to 1). `line` is null when there was none |
| `miss` | `{margin, total, winner_right, margin_range: [low, high], total_range: [low, high], margin_in_range, total_in_range}`. Actual minus projected. `winner_right` is null for a tie |
| `verdict` | `{cause, label, group, sure, headline}`. `group` is `variance`, `not_ours`, `knowable` or `unexplained`; `sure` is `high`, `medium` or `low` |
| `causes` | Everything that moved the margin, biggest first: `[{cause, label, group, points, helped, sure, evidence}]`. `points` is always positive, `helped` is the team code it helped. They overlap, so don't add them up |
| `points_from` | `[{part, label, points, expected}]`, home minus away. `points` adds up to the real margin and `expected` to the projected one |
| `lineup` | Regulars who left or never played: `[{id, name, team, pos, kind, quarter, snaps_expected, snaps}]`. `kind` is `left`, `left_likely` or `scratch` |
| `team_stats` | `{home: {stat: {p, a}}, away: {...}}`, projected and actual |
| `players` | `[{id, name, team, pos, main, stats: {stat: {p, a, low, high, in_range}}, reason, note}]`. `main` names the stat to lead with. `reason` is null when that stat landed in its range |
| `writeup` | `[paragraph, ...]`, plain text |

`data/game_reviews/ideas.json`: `[{id, name, group, why, status, results: [{target, period, gain_pct, z}], tested_at}]`. `status` is `idea`, `failed`, `trial` (passed the tests, now being checked on games not yet played) or `used`.

Only the 2026 week files are in the repository. `index.json` lists 2019 to 2025 as well; those files are about 9 MB a season, so build them with `review.run`.

## The weekly loop

1. When the week's games are final and snap counts are out, run `review.tables` and `review.run`. A game without snap counts is left out until they are, because nobody can be called absent without them.
2. Read the games marked `unexplained` and the ones where the line was closer. What do they have in common that could have been known before kickoff? Write it down as an idea in `review/ideas.py`, with a reason.
3. Run `review.spike` on it. It has to help clearly on 2019-2021 (2 standard errors) and again on 2022-2026 (1 standard error). One game, or one season's games, is never the reason to add it.
4. A pass becomes a `trial`: projections with and without it are saved before kickoff until there are enough new games to judge. Only then does it go into `matchup/`. A failure stays in `ideas.json` with its numbers, so nobody tries it twice.

Both periods have been looked at many times, so games not yet played are the only clean test.

## How a miss is sorted

- **Range.** 80% of earlier seasons' misses were smaller than the range's reach. A result inside it is ordinary variance, and the writeup says so even when the wrong team won.
- **Points.** Every play's value (nflverse EPA) goes to one part: turnovers, kicks, penalties, late downs, early passing, early running. What we expected from each part comes from our projected margin, fitted on earlier seasons.
- **Injuries.** The play by play names who was hurt on a play. If he then missed a third of the snaps we expected, he counts as hurt during the game. If only his absence soon after says so, he is `left_likely`. The points given to a loss are the average cost in earlier seasons: about 7 for a quarterback's full game, 1 to 3 for other regulars.
- **Causes overlap** and none is proven. An injured quarterback also throws interceptions.
- **Rebuilt projections know two things a real one may not:** the closing betting line for player and team stats, and the weather measured at kickoff. They can also name the wrong quarterback, where a real one reads the listed starter.

## Ideas tested so far

29 ideas and 3 combinations of the best of them, on team points and winning margin. None passed. Full numbers are in `ideas.json`. These came closest or taught something:

| Idea | Margin 2019-2021 | Margin 2022-2026 | Guessing the betting line, both periods | What it says |
| --- | --- | --- | --- | --- |
| Share of last season's players still here | +0.12% (1.9) | +0.06% (0.8) | +0.82% (5.5), +0.81% (4.0) | The best lead. The line uses it and we don't, but it stays just short of the bar on scores |
| Head coach's record against our projections | +0.03% (0.1) | +0.13% (0.9) | +0.86% (1.0), +1.11% (1.5) | Weak. It looked better only while 2018 was included |
| Both together | +0.14% (0.6) | +0.18% (1.1) | +1.59% (1.8), +1.86% (2.4) | Better in 6 of 8 seasons, but not beyond luck |
| Head coach's first season, early weeks | +0.29% (3.0) | -0.05% (-0.3) | +0.17% (2.0), +0.13% (0.7) | Helped once, then stopped |
| Leaving out settled plays | +0.24% (1.9) | -0.07% (-0.7) | +3.95% (5.7), -0.19% (-0.4) | Helped once, then stopped |
| Turnover and interception luck | -0.22%, -0.37% | about 0 | negative | Team form already leaves this out well enough |
| Third and fourth down luck | -0.06% (-0.6) | -0.09% (-1.7) | +1.17% (2.7), -0.48% (-1.4) | No carry-over to use |

Share of squared error removed, with standard errors in brackets. The first period starts in 2019 because some rating settings were learned through 2018.

**Returning players plus the coach, looked at closely** (`review.lead`): the gain is largest in weeks 1 to 6 (+0.25%, 0.9 standard errors), as the reason behind it predicts, and smaller after. Learning the weights from past betting lines did not help (+0.65% in 2020-2021 and +0.12% in 2022-2026, neither beyond luck). It fades to almost nothing by December, so its fair test is the start of next season.

## What others found

- Coaches do matter: [Berry and Fowler](https://knowledge.uchicago.edu/record/10957/files/sciadv.abe3404.pdf) find effects on points allowed, margin, fumbles and penalties in the NFL.
- Turnover value hardly carries from one season to the next ([Sumer Sports](https://sumersports.com/the-zone/luck-penalties-and-turnovers/)).
- The first 15 scripted plays are less stable than the rest ([Sumer Sports](https://sumersports.com/the-zone/whats-on-the-script-looking-at-how-offenses-approach-the-first-15-plays-of-the-game/), [PFF](https://www.pff.com/news/nfl-pff-data-study-can-we-predict-hot-starts)). Our test agrees.
- Line continuity is tangled up with talent and coaching changes ([Sports Info Solutions](https://www.sportsinfosolutions.com/?p=7037), [RotoViz](https://www.rotoviz.com/2020/09/how-offensive-line-continuity-relates-to-production-and-performance-metrics)). Our test found nothing in it.
