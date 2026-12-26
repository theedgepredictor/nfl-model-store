"""How much better the expected starter is than the passers a team's rating was built on.

A team rating is earned by whoever threw the passes. When the starter changes it is wrong, so carry each passer's own value and compare.
"""
import json

import numpy as np
import pandas as pd

from . import rate
from .plays import OUT, PARTS

SETTINGS = dict(half_qb=22., pull=500., newcomer=-16.)  # chosen on 2004-2016 margins


def passer_games(first, last, before=None):
    """One row per game and passer: dropbacks (scrambles included) and their value above what this defense usually allowed."""
    w = np.array([json.loads(rate.WEIGHTS.read_text("utf8"))["early"]["play"][f"pass_{c}"] for c in PARTS])
    before = pd.read_parquet(OUT / "before_game.parquet") if before is None else before
    before = before[["game_id", "team", "pv_def_pass"]].rename(columns={"team": "defteam"})
    out = []
    for y in range(first, last + 1):
        p = pd.read_parquet(OUT / f"plays_{y}.parquet", columns=["game_id", "season", "week", "posteam", "defteam", "is_pass", *PARTS, "passer_player_id", "rusher_player_id"])
        p = p[p.is_pass == 1]
        p["qb"] = p.passer_player_id.fillna(p.rusher_player_id)
        p["v"] = p[PARTS].to_numpy() @ w
        g = p[p.qb.notna()].groupby(["season", "week", "game_id", "posteam", "defteam", "qb"]).v.agg(["sum", "size"]).reset_index()
        g = g.merge(before, on=["game_id", "defteam"], how="left")
        g["sum"] -= g["size"] * g.pv_def_pass.fillna(0)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def gap(q, starters, half_qb, pull, newcomer, half=10., summer=.5):
    """Add qb_value and qb_change (percent per pass) to rows of season, week, team and qb, from earlier weeks only.

    newcomer: what a passer nobody has seen is worth, against the average pass. half_qb: weeks until a passer's game counts half.
    """
    ids = {x: i for i, x in enumerate(pd.unique(pd.concat([q.qb, starters.qb]).dropna()))}
    who, team, t = q.qb.map(ids).to_numpy(), q.posteam.map(rate.AT).to_numpy(), rate.when(q).to_numpy()
    sea, total, n = q.season.to_numpy(), q["sum"].to_numpy(float), q["size"].to_numpy(float)
    out = []
    for (y, wk), d in starters.groupby(["season", "week"]):
        now = (y - rate.FIRST) * 22 + wk
        i = t < now
        w = .5 ** ((now - t[i]) / half_qb)
        level = (w * total[i]).sum() / (w * n[i]).sum()
        value = (np.bincount(who[i], w * (total[i] - level * n[i]), len(ids)) + pull * newcomer) / (np.bincount(who[i], w * n[i], len(ids)) + pull)
        j = i & (sea >= y - 2)
        w = n[j] * .5 ** ((now - t[j]) / half) * summer ** (y - sea[j])
        mix = np.bincount(team[j], w * value[who[j]], 32) / np.bincount(team[j], w, 32).clip(1e-9)
        s = d.qb.map(ids)
        v = np.where(s.notna(), value[s.fillna(0).astype(int)], np.nan)
        out.append(pd.DataFrame({"qb_value": v, "qb_change": v - mix[d.team.map(rate.AT)]}, d.index))
    return starters.join(pd.concat(out)).fillna({"qb_change": 0})
