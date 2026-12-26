# nfl-model-store

Trains NFL models and saves their predictions, matchup projections and player ratings.

## Where things live

- `matchup/`: weekly projections and player ratings; `matchup/README.md` holds the method, results and limits.
- `season/`: season simulation; `review/`: why finished games missed their projections; `playvalue/`: team ratings from single plays; `props/`: our numbers against player prop lines; `webdata/`: the website's data files. All but `webdata/` have their own README.
- `research/metrics/`: catalog of metrics and what to test next, if present.
- `docs/`: the models and their KPIs, if present.
- `ratings_runner.py`: saves player ratings to `data/ratings/`.
- `model_runner.py`, `src/`: win percentage models and their reports.
- `src/experiments/<experiment>/<run>/`: registered `model.pkl` and `config.json`.
- `data/`: saved outputs; `data/matchup_cache/` is the git-ignored download cache.

## Run and test

Run from the repo root (`src/` uses `./data` and `./src` paths).

```
pip install -r matchup/requirements.txt
python -m matchup.project --season 2026 --week 16 --out week.json --refresh
python -m matchup.backtest --season 2026
python -m matchup.score data/matchup_projections/*.json
python ratings_runner.py            # --rebuild replaces saved rows
python -m season.project --season 2026 --refresh
python -m review.run --season 2026    # needs review.tables first (heavy)
python -m webdata --season 2026 --week 16 --out <folder>
python -m props.publish --site <folder>   # after webdata
python -m pytest matchup/tests playvalue/tests props/tests review/tests season/tests webdata/tests

pip install -r requirements.txt     # for src/
python model_runner.py              # see README: does not match the current feature store
```

## Data rules

Do not hand edit generated files:

| Files | Written by |
| --- | --- |
| `data/ratings/<season>.parquet` | `ratings_runner.py` |
| `data/matchup_projections/*.json` | `matchup.project --out` |
| `data/season_sim/*.json` | `season.project`, `season.backtest` |
| `data/game_reviews/*.json` | `review.run`, `review.spike` (`ideas.json`) |
| `matchup/range_table.json` | `matchup.ranges` fit |
| `data/predictions/`, `data/*_report/` | `model_runner.py` |
| `src/experiments/*/*/model.pkl`, `config.json` | the trainer (`src/modeling/training/trainer.py`) |
| `matchup/rating_params.json` | `matchup.ratings.fit` |
| `props/record.json` | `props.backtest` |

- A game that has kicked off keeps its saved projection, and a week that has started keeps its saved ratings. Keep it that way.
- `data/ratings/README.md` is hand written.

## Conventions

- Use pregame inputs, except that historical weather uses kickoff observations. Matchup models train on earlier seasons. Weekly inference in `src/` also trains on earlier weeks of the same season.
- A known limit is marked with a `shortcut:` comment.
- Teams and games are keyed on `(game_id, team)`, players on `(game_id, player_id)` (nflverse ids).
- Tests run offline on made-up data; those needing real data skip until the cache is filled.

## Domain docs

Domain docs: single-context. Read GLOSSARY.md before naming things and use its words; read docs/adr/ if present.
