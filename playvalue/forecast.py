"""Ratings going into every game, from earlier weeks only:  python -m playvalue.forecast

Writes before_game.parquet: one row per game and team, in percent against an average team. Lower is better for pv_def.
The point values come from published tables up to 2010, so nothing in a rating from 2012 on knows a later season.
"""
import json

import numpy as np
import pandas as pd

from matchup import data

from . import quarterback, rate
from .plays import FIRST, OUT

SETTINGS = dict(half=10., summer=.5, lam=250., lam_kick=12.)


def values(last=2026, first=FIRST, which="early"):
    """Every game in percent: scrimmage value by offense, and special teams by team."""
    w = json.loads(rate.WEIGHTS.read_text("utf8"))[which]
    g = rate.value(rate.games(last, first), [w["play"][c] for c in rate.FEATURES])
    k = pd.concat([rate.kick_games(y, as_known=True) for y in range(first, last + 1)], ignore_index=True)
    return g, rate.kick_value(k, list(w["kick"].values()))


def attach(b, first, last):
    g = data.games(range(first, last + 1))
    sides = [g[["game_id", "season", "week", f"{s}_team", f"{s}_qb_id"]].rename(columns={f"{s}_team": "team", f"{s}_qb_id": "qb"}) for s in ("home", "away")]
    return pd.concat(sides).merge(b, on=["season", "week", "team"]).sort_values(["season", "week", "game_id"], ignore_index=True)


def main(last=2026):
    gv, kv = values(last)
    sched = data.games(range(FIRST + 1, last + 1))[["season", "week"]]
    out = attach(rate.before(gv, kv, sched, **SETTINGS), FIRST + 1, last)
    # the starter is the one who started, or the one the schedule lists for a game to come; 0 when nobody is listed
    out = quarterback.gap(quarterback.passer_games(FIRST + 1, last, out), out, **quarterback.SETTINGS).rename(columns={"qb_change": "pv_qb_change"})
    out.drop(columns=["qb", "qb_value"]).to_parquet(OUT / "before_game.part")
    (OUT / "before_game.part").replace(OUT / "before_game.parquet")  # whole or not at all: others read this file
    print(len(out), "rows", out.season.min(), "to", out.season.max())


if __name__ == "__main__":
    main()
