"""Team ratings from scored plays: offense, defense, special teams and total, allowing for the opponent and home field.

`games()` sums each season's plays to one row per game, side and play kind. `solve()` splits those into what the offense did and what the defense
allowed. Every step is linear, so parts can be rated one by one and weighted afterwards.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from matchup import data

from .plays import FIRST, KICKS, OUT, PARTS

TEAMS = ["ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE", "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
         "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG", "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS"]
AT = {t: i for i, t in enumerate(TEAMS)}
WEIGHTS = Path(__file__).with_name("weights.json")
FEATURES = [f"{k}_{c}" for k in ("pass", "run") for c in PARTS]


def season_games(y):
    """One row per game and offense: plays, and the sum of every part split by pass and run."""
    p = pd.read_parquet(OUT / f"plays_{y}.parquet")
    key = ["season", "week", "season_type", "game_id", "posteam", "defteam", "home_team"]
    out = p.groupby(key).size().rename("n").to_frame()
    for name, d in (("pass", p[p.is_pass == 1]), ("run", p[p.is_pass == 0])):
        g = d.groupby(key)
        out[f"n_{name}"] = g.size()
        out[[f"{name}_{c}" for c in PARTS]] = g[PARTS].sum()
    out["run_interception"] = 0.  # a handful of trick plays: too few to say what one is worth
    return out.fillna(0).reset_index()


def usual(k, prev=None, few=20):
    """What a kick from that spot usually brings: the season's average or, given last season's kicks, only what was known by the end of that week."""
    key = ["play_type", "bin"]
    if prev is None:
        return k.groupby(key).epa.transform("mean")
    t = k.groupby([*key, "week"]).epa.agg(["sum", "size"]).sort_index().groupby(level=key).cumsum().reset_index()
    t = t.merge(prev.groupby(key).epa.mean().rename("old").reset_index(), on=key, how="left")
    t["old"] = t.old.fillna(t["sum"] / t["size"])
    t["usual"] = (t["sum"] + few * t.old) / (t["size"] + few)
    return pd.Series(k[[*key, "week"]].merge(t, on=[*key, "week"], how="left").usual.to_numpy(), k.index)


def kicks(y):
    k = pd.read_parquet(OUT / f"kicks_{y}.parquet")
    return k.assign(bin=np.where(k.play_type == "field_goal", k.spot // 4, k.spot // 10))


def kick_games(y, as_known=False, regular=False):
    """One row per game and kicking team: points above the usual kick from the same spot, by kind. `regular`: leave the playoffs out of everything."""
    k = kicks(y)
    k = k[k.season_type == "REG"].copy() if regular else k
    k["gain"] = k.epa - usual(k, kicks(max(y - 1, FIRST)) if as_known else None)
    t = k.pivot_table(index=["season", "week", "season_type", "game_id", "posteam", "defteam", "home_team"], columns="play_type", values="gain", aggfunc="sum")
    return t.reindex(columns=KICKS).fillna(0).reset_index()


def games(last=2026, first=FIRST):
    return pd.concat([season_games(y) for y in range(first, last + 1)], ignore_index=True)


def solve(g, cols, lam=60., weight=None):
    """Per-play offense and defense ratings (rows: teams, columns: `cols`). Weighted ridge; lam is in plays of an average team added to each side."""
    n = g.n.to_numpy(float) * (1 if weight is None else np.asarray(weight, float))
    return split(sides(g), g[cols].to_numpy(float) / g.n.to_numpy(float)[:, None], n, lam)


def sides(g):
    """Row numbers of the offense and defense, and which side is at home."""
    return g.posteam.map(AT).to_numpy(), g.defteam.map(AT).to_numpy(), np.select([g.home_team == "", g.posteam == g.home_team], [0, .5], -.5)


def split(who, y, n, lam):
    o, d, home = who
    # each row has four entries: the offense, the defense, the league average and home field, so sum those instead of a wide matrix
    at = np.stack([o, 32 + d, np.full(len(o), 64), np.full(len(o), 65)], 1)
    x = np.stack([np.ones(len(o))] * 3 + [home], 1)
    A = np.bincount((at[:, :, None] * 66 + at[:, None, :]).ravel(), ((x[:, :, None] * x[:, None, :]) * n[:, None, None]).ravel(), 66 * 66).reshape(66, 66)
    B = np.stack([np.bincount(at.ravel(), (x * (n * c)[:, None]).ravel(), 66) for c in y.T], 1)
    b = np.linalg.solve(A + np.diag([lam] * 64 + [1e-6, 1e-3]), B)
    return b[:32], b[32:64], b[64:]


def published(path=data.DATA.parent / "published_ratings" / "seasons.csv"):
    """The yardstick: published season ratings in percent (season, team, total, off, deff, st). Kept on this machine only, never committed."""
    return pd.read_csv(path)


def value(g, w):
    """Weight the parts of each play into one value, in percent: all plays (`v`), and passes and runs per play of that kind."""
    out = g[["season", "week", "season_type", "game_id", "posteam", "defteam", "home_team", "n", "n_pass", "n_run"]].copy()
    x = g[FEATURES].to_numpy() * np.asarray(w)
    out["v"], out["v_pass"], out["v_run"] = x.sum(1), x[:, :len(PARTS)].sum(1), x[:, len(PARTS):].sum(1)
    return out


def when(g):
    """A running week number with the summers taken out."""
    return (g.season - FIRST) * 22 + g.week


def before(gv, kv, schedule, half=10., summer=.5, lam=250., lam_kick=12.):
    """Ratings going into every week of `schedule` (season, week), from finished games of earlier weeks only.

    half: weeks until a game counts half. summer: how much of last season's weight survives into the next. lam: plays of an average team mixed in.
    """
    rows, t, tk = [], when(gv).to_numpy(), when(kv).to_numpy()
    who, sea, sk = sides(gv), gv.season.to_numpy(), kv.season.to_numpy()
    n = gv[["n", "n_pass", "n_run"]].to_numpy(float).clip(1)
    v, team, st = gv[["v", "v_pass", "v_run"]].to_numpy(float) / n, kv.team.map(AT).to_numpy(), kv.st.to_numpy()
    for y, wk in schedule[["season", "week"]].drop_duplicates().sort_values(["season", "week"]).itertuples(index=False):
        now = (y - FIRST) * 22 + wk
        i, j = (t < now) & (sea >= y - 2), (tk < now) & (sk >= y - 2)
        if not i.any():
            continue
        wt = .5 ** ((now - t[i]) / half) * summer ** (y - sea[i])
        r = {"season": y, "week": wk, "team": TEAMS}
        for c, name in enumerate(("", "_pass", "_run")):
            o, d, _ = split([x[i] for x in who], v[i][:, [c]], n[i, c] * wt, lam)
            r["pv_off" + name], r["pv_def" + name] = o[:, 0] - o.mean(), d[:, 0] - d.mean()
        wt = .5 ** ((now - tk[j]) / (2 * half)) * summer ** (y - sk[j])
        s = np.bincount(team[j], st[j] * wt, 32) / (np.bincount(team[j], wt, 32) + lam_kick)
        r["pv_st"] = s - s.mean()
        rows.append(pd.DataFrame(r))
    out = pd.concat(rows, ignore_index=True)
    out["pv_total"] = out.pv_off - out.pv_def + out.pv_st
    return out


def kick_value(k, w):
    """Special teams in percent per team and game, from its own kicks and the ones it faced."""
    w = np.asarray(w)
    own = k.assign(team=k.posteam, st=k[KICKS].to_numpy() @ w[:4])
    opp = k.assign(team=k.defteam, st=k[KICKS].to_numpy() @ w[4:])
    return pd.concat([own, opp]).groupby(["season", "week", "season_type", "game_id", "team"], as_index=False).st.sum()
