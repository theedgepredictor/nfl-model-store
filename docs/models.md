# The models we run

What each model projects, how it works and which KPIs it reads. How much each KPI counts is in
[model_importances.md](model_importances.md) (top KPIs) and [model_importances.csv](model_importances.csv) (all of them).

```
nflverse files ─► 1 player ratings ─► 2 expected snaps ─► unit strength ─┐
              ├─► Elo, team form, weather, coaching ────────────────────┼─► 3 team stats ─► 4 winner ─► 6 season simulation
              │                                                          └─► 5 player stats
              └─► 7 Play Value (team ratings from single plays)
```

| # | Model | Projects | Method | Trained on | Code |
| --- | --- | --- | --- | --- | --- |
| 1 | Player ratings | 0-99 rating, every position but kickers | Kalman filter, five settings per position | Settings fitted on games to 2018 | `matchup/ratings.py` |
| 2 | Expected snaps | Share of the unit's snaps | Boosted trees (LightGBM) | The six seasons before | `matchup/features.py` |
| 3 | Team stats | 19 stats, including points | Ridge regression | Every season since 2014 before this one, recent ones count more | `matchup/teams.py` |
| 4 | Winner | Margin and win chance | Difference of the two point projections on a bell curve, 13 points wide | | `matchup/teams.py` |
| 5 | Player stats | 29 stats, one model each | Boosted trees (LightGBM). Passers half ridge. Kickers a Poisson straight line | Trees: the seven seasons before | `matchup/players.py` |
| 6 | Season simulation | Playoff, seed and title chances | 20,000 simulated seasons | | `season/` |
| 7 | Play Value | Offense, defense, special teams rating | Weighted play outcomes, adjusted for opponent | Weights fitted to 2010 | `playvalue/` |

Accuracy and what was tried and dropped: [matchup](../matchup/README.md), [game reviews](../review/README.md), [season](../season/README.md), [Play Value](../playvalue/README.md).

## 1. Player ratings

Each player has a hidden skill that moves after every game: a lot after many snaps, a little after few, allowing for the opponent.
It starts from last season's skill and the Madden launch rating. The number shown is the player's place among his position.

| Position | KPI that moves the rating |
| --- | --- |
| Quarterback | Expected points added per dropback and run |
| Running back, receiver, tight end | Yards per offensive snap, a touchdown counting as 10 more yards |
| Offensive line | The team's points added per run, minus sacks per dropback (shared by the line) |
| Defenders | Sacks, quarterback hits, tackles for loss, passes defended, interceptions, forced fumbles and tackles, per snap |
| Cornerbacks, safeties, linebackers (2018 on) | The above, minus yards allowed in coverage |
| Edge and interior line (2018 on) | The above, plus pressures |

These are fixed formulas, so they have no fitted importances.

## 2. Expected snaps

Reads recent and longer-run snap share, depth chart place, injury and practice status, snaps left by hurt teammates, and rating.
A player ruled out gets none. The expected starting quarterback gets 96%.

## 3. Team stats

Points, pass attempts, completions, passing yards and touchdowns, interceptions, sacks taken, rushes, rushing yards and
touchdowns, total yards, turnovers, penalty yards, first downs, plays, pass rate, third-down rate, and red zone trips and touchdowns. Every stat is fitted twice from the same KPIs: once without betting
lines and once with the line added. The projected points use the line when there is one, and our own points and winner never do.

| KPI group | What is in it, for both teams |
| --- | --- |
| Team form | Points added per pass and run, success rate, points, plays, dropbacks, passing more than expected, Elo |
| Player ratings | Strength of each position group, weighted by expected snaps, and today's quarterback against the ones behind the form |
| Injuries | Strength lost at each position group, share of snaps missing, inexperienced quarterback |
| Coaching | Pass lean, pace, fourth-down nerve, games in charge |
| Weather | Indoors, rain, snow, cold, wind |
| Game importance | Playoff and first-seed chances at stake |
| Always | Home field, neutral field, division game, playoff game |

Travel, rest and news tone are measured and shown on the site, but no model reads them.

## 4. Winner

Margin is one team's projected points minus the other's. The win chance is where that margin falls on a bell curve 13 points wide.

## 5. Player stats

| Players | Stats |
| --- | --- |
| Quarterbacks | Attempts, completions, passing yards, air yards, first downs and touchdowns, interceptions, sacks taken |
| Runners and receivers | Rushes, rushing yards, touchdowns and first downs, share of team rushes; targets, share of team targets, receptions, receiving yards, air yards, touchdowns and first downs |
| Defenders | Tackles, sacks, quarterback hits, tackles for loss, passes defended, interceptions |
| Kickers | Field goals tried and made, extra points made |

The tree models read the player's expected snaps, his own recent and longer-run numbers, his rating, what the opponent allows the
position, the opposing unit's strength, the team's projected volume and points, teammates' injuries and the weather. They use
the betting line by default. On top of that:

| Stats | Extra |
| --- | --- |
| Passing | Half of each projection is a ridge model on finished starts and pulled rates (`matchup/passing.py`) |
| Rushes, rushing yards, share of rushes | Who is back or out, the lead role, goal line and quarterback runs (`matchup/rushing.py`). Rushes and yards are averaged with a route through share of team rushes |
| Targets, receptions, receiving yards | Targets per snap and draft pick (`matchup/receiving.py`) |
| Kickers | Expected points both ways, indoors, wind and cold |

Stats with a team total are moved halfway toward adding up to the team's projection. Each number also gets an 80% range or, for rare
things, the chance of at least one (`matchup/ranges.py`).

## 6. Season simulation

This week's games use model 4. Later games use each team's recent strength from the same model. Seeding follows the NFL's rules.

## 7. Play Value

Scores each play on success, big gain, loss, turnover and touchdown, split by pass and run, against the average play for that
situation. The fitted point values are in [weights.json](../playvalue/weights.json). The matchup models do not read these
ratings yet.

## Older win models

`src/experiments/win_percentage` holds two saved models from September 2024 (a baseline and a tuned XGBoost) that predict the
winner from spread, Elo and recent team averages. They need a local MLflow server and are not part of the weekly projections.

## Reading the importances

The saved importance tables were made before the current player models. `matchup.importance` reads the trees only, so it does not
describe the ridge half of passing or the kicker models.

- Boosted trees: share of the error removed by splits on the KPI. Ridge: share of the total weight, all KPIs on the same scale.
- A share says what the model leans on. It does not say the KPI causes the result.
- KPIs that move together split the credit between them, so look at the group too.
- A player's recent and longer-run averages of one KPI are added together.

To remake them: `python -m matchup.importance --season 2026` (needs the same data and memory as a weekly projection).
