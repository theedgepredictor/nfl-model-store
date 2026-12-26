# Player props

Sets our numbers beside the final player prop lines and the game's own lines, tests each stat against them, and writes the website's line and paper bet files.

```
odds-data prop lines ─► match to player and game ─► drop lines not set before kickoff ─┐
matchup projections, each made from earlier seasons and finished weeks ────────────────┼─► test ─► record.json ─► props.json, bets.json
results ────────────────────────────────────────────────────────────────────────────────┘
```

```
python -m props.backtest                  # test on 2025 and 2026 weeks 1-5, writes props/record.json (about ten minutes, 3 GB)
python -m props.backtest --check          # play the winners once on the later weeks of 2026, rules unchanged
python -m props.publish --site <folder>   # after webdata: writes props.json and bets.json beside week.json
python -m pytest props/tests
```

## Result

Chosen on 2023-2024, judged on 2025 and weeks 1-5 of 2026. Profit is per unit bet at the stated price, with a 90% range over games. When this ran, 2026 week 5 was only half collected, with no tackles, and weeks 1 and 3 each missed tackles for one game.

| | Lines | Our miss | Line's miss | Picks | Won | Profit | At real books | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Tackles | 3,636 | 2.03 | 2.07 | 1,000 | 62.0% | +12.2% (7.6 to 16.8) | +12.9% (7.7 to 18.1) | Passed here, failed the check |
| Rushing + receiving yards | 2,141 | 26.0 | 25.5 | 410 | 62.2% | +16.8% (9.6 to 24.0) | +15.0% (7.8 to 22.2) | Passed here, failed the check |
| Receiving yards | 4,567 | 19.4 | 18.7 | 722 | 57.3% | +8.6% (2.8 to 14.5) | +7.6% (2.4 to 12.9) | Short of the bar |
| Rushes | 1,881 | 2.99 | 2.92 | 310 | 59.4% | +10.6% (2.0 to 18.9) | +12.4% (4.5 to 20.2) | Short of the bar |
| Rushing yards | 2,061 | 18.3 | 17.7 | 1,361 | 55.6% | +5.1% (1.1 to 8.9) | +2.5% (-1.4 to 6.4) | Short of the bar |
| Sacks | 1,493 | 0.48 | 0.55 | 1,356 | 73.0% | +8.6% (5.2 to 11.8) | +4.9% (0.2 to 9.3) | Short of the bar: betting every under did as well |

The rest showed no edge or gave too few picks: spread, total, winner, attempts, completions, passing yards, touchdowns and interceptions, passing + rushing yards, receptions, field goals, extra points, kicking points.

19 stats with 6 thresholds each make 114 tries. A stat passes only when redrawn games show no profit less than 1 time in 380 (0.05 / 19), at the consensus line and again at the numbers and prices of three real books.

## How a pick is made

The line's own chance, with the books' cut taken out, is moved by a weight on the gap between our number and the line. Both the weight and the least expected profit come from 2023-2024. A gap alone is not a pick: our number is an average that allows for the player sitting out, while a line is nearer the middle result, so ours can sit below the line without meaning "under".

## The check

A winner is shown as a plain comparison until it also wins on weeks the test never saw. The bar was set before looking: no profit in at most 10% of redrawn seasons, at the consensus and at the real books, with at least 20 picks at each. It was played once, on 2026 weeks 6-15, with nothing changed. **Neither winner passed, so no stat has an edge.**

| | Picks | Won | Profit | No profit in | At real books | No profit in | |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Tackles | 260 | 60.3% | +9.0% (0.5 to 17.8) | 4% | +4.1% (-4.1 to 12.6) | 21% | Failed at the books |
| Rushing + receiving yards | 147 | 47.6% | -10.7% (-22.9 to 1.8) | 92% | -11.7% (-22.7 to -1.1) | 97% | Failed |

These weeks are used up: a changed rule needs weeks after 15 to prove itself. The lines were collected after the games, like nearly all of the test's.

## The paper bets

`bets.json` puts $100 on every pick each stat's rule makes, proven or not, at the consensus price. A bet can change until kickoff, is locked then, and is graded from the box score. Nothing is bet on a player ruled out, nor on his team while our numbers still give him a role: ESPN has the inactive lists 90 minutes before kickoff, a day before our numbers do. If that list cannot be read, no new bets are made and the ones already placed stay as they were at the last good read. A player ruled out since then is refunded, but bets on his teammates stay and count. Totals come for the proven stats, for all bets and by stat, with the chance that the profit is luck. These lines are always taken before kickoff, which the past ones cannot all show, so this is the cleanest test here.

## Limits

- Nearly all past final lines were collected after their game. They are closing lines: they sit about as close to the result as lines collected before kickoff. A few taken during play could still be among them. Only 53 judged tackle picks have a line collected before kickoff; they lost 6.7%, too few to say either way.
- The three real books are tested together, not one by one.

- The projections were built while looking at 2022-2026, so new games may go worse. The check covers the pick rules, not that.
- Final lines only. Against lines collected earlier in the week of the same games, tackles made +8.1% (0.3 to 15.7) and rushing + receiving yards +4.8% (-5.9 to 15.5).
- 2022 is left out: many of its final lines were taken during games. Later seasons keep only lines with ordinary prices close to the books.
- 84% of the tackle picks and all of the rushing + receiving picks were unders.
- Projections use the closing game line and the weather at kickoff.
- Lines are as fresh as odds-data. One older than four days is not shown, and a game that has started keeps the lines published before it did.
