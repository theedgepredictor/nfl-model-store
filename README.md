# nfl-model-store

**What we run today:** [the models and the KPIs each one uses](docs/models.md).

Trains NFL models and saves what they predict. Its parts:

| Part | What it does | Code |
| --- | --- | --- |
| Matchup projections and ratings | One week of games: player ratings and stat lines, team stats, points, winner. Prototype. | [matchup/](matchup/README.md) |
| Season simulation | Playoff, seed and title chances | [season/](season/README.md) |
| Game reviews | Actual against projected, and why each game missed | [review/](review/README.md) |
| Play Value | Team ratings from single plays | [playvalue/](playvalue/README.md) |
| Player props | Our numbers against prop lines, tested stat by stat | [props/](props/README.md) |
| Website files | Writes the data the website reads | `webdata/` |
| Win percentage models | Refits registered models week by week and builds reports. | `src/`, `model_runner.py` |

## Data

### Sources

| Source | Used by |
| --- | --- |
| [nflverse-data](https://github.com/nflverse/nflverse-data) releases (CC BY 4.0) | matchup |
| [Open-Meteo](https://open-meteo.com) forecasts | matchup, upcoming outdoor games |
| [GDELT](https://www.gdeltproject.org) news tone | matchup, only when downloaded |
| [nfl-madden-data](https://github.com/theedgepredictor/nfl-madden-data) | matchup, launch ratings |
| [odds-data](https://github.com/theedgepredictor/odds-data) player props | props |
| [fantasy-data-pump](https://github.com/theedgepredictor/fantasy-data-pump) ESPN projections | `matchup.backtest`, comparison only |
| [nfl-feature-store](https://github.com/theedgepredictor/nfl-feature-store) `event/regular_season_game` | `src/` |
| ESPN API (`espn_api_orm`) | `src/utils.py` |

### Outputs

| Path | Contents | Seasons in the repo |
| --- | --- | --- |
| `data/matchup_projections/<season>_<week>.json` | Per game: kickoff, weather, betting line, and for each side points and win chance with (`points`, `win`) and without (`own_points`, `own_win`) the line, team stats, players | 2026 week 16 |
| `data/ratings/<season>.parquet` | One row per player and week, 2013 on. [Columns](data/ratings/README.md) | none committed yet |
| `data/season_sim/` | `<season>.json` (season chances) and `backtest.json` | 2026 |
| `data/game_reviews/` | `<season>_<week>.json`, `index.json`, `ideas.json` | 2026 weeks 1-15 |
| `data/predictions/win_percentage/<run>/<season>.parquet` | `home_team`, `away_team`, `season`, `week`, `away_team_win`, `prediction`, `model_uuid`, `updated_at` | 2022-2024 |
| `data/inference_report/<season>.parquet` | Each game with its line, win chances from Elo and both runs, and the Vegas pick (`away_wp_vegas` is 1 for a negative spread, 0 otherwise) | 2022-2024 |
| `data/evaluation_report/<season>.parquet` | The same plus results and errors | 2022-2024 |
| `data/weekly_inference_report/<week>/*.csv` | The inference report split by week | weeks 1-4 |

`data/matchup_cache/` holds the downloads (about 400 MB, git-ignored).

## Matchup projections and ratings

```
pip install -r matchup/requirements.txt
python -m matchup.project  --season 2026 --week 16 --out week.json --refresh
python -m matchup.backtest --season 2026
python -m matchup.score    data/matchup_projections/*.json
python -m matchup.news      # optional news tone download, about an hour the first time
python ratings_runner.py    # --rebuild works every season out again
python -m pytest matchup/tests
```

`python -m webdata --season 2026 --week 16 --out <folder>` writes the website's files. `python -m props.publish --site <folder>` then adds the prop lines.

`MATCHUP_DATA` moves the download cache. Method, measured results and limits are in [matchup/README.md](matchup/README.md).

## Win percentage models

```
pip install -r requirements.txt
python model_runner.py
```

`model_runner.py` runs both registered runs (`baseline`, a random forest, and `xgboost_optuna_tuner`), then writes the reports. Run it from the repo root.

**It does not match the current feature store.** The code reads columns such as `away_team_win`, `away_score` and `home_avg_qbr_offense`; current feature store files name results `actual_*` and have no QBR columns. The saved outputs are from 2022-2024.

### Training

`src/modeling/training/trainer.py` logs runs to a local MLflow server and keeps the best model in `src/experiments/<experiment>/<run>/`. The notebooks in `src/experiments/win_percentage/` drive it.

```
mlflow server --host 127.0.0.1 --port 8080 --backend-store-uri ./mlflow_data
```

No workflow runs anything on a schedule; every command above is run by hand.
