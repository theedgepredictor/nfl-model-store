"""Fit the point values of each part to the published ratings on even seasons, then measure on odd seasons never used for any choice.

    python -m playvalue.fit          # prints the tables and writes weights.json
"""
import json

import numpy as np
import pandas as pd

from . import rate
from .plays import FIRST, KICKS

LAM = 120.  # plays of an average team mixed into each side; chosen on the even seasons
LAST = 2023  # the last season with a published table to compare with
EVEN = [y for y in range(FIRST, LAST + 1) if y % 2 == 0]
ODD = [y for y in range(FIRST, LAST + 1) if y % 2]


def center(a, teams):
    return a - a[teams].mean(0)


def table(lam=LAM, lam_kick=0., seasons=range(FIRST, LAST + 1)):
    """One row per published team season: ours for every part (o_, d_, k_, r_) beside the published numbers."""
    pub, rows = rate.published(), []
    for y in seasons:
        g = rate.season_games(y); g = g[g.season_type == "REG"]
        k = rate.kick_games(y, regular=True)
        t = pub[pub.season == y].reset_index(drop=True)
        i = t.team.map(rate.AT).to_numpy()
        o, d, _ = rate.solve(g, rate.FEATURES, lam)
        played = g.groupby("posteam").game_id.nunique()
        own, against = k.groupby("posteam")[KICKS].sum(), k.groupby("defteam")[KICKS].sum()
        # `posteam` receives on kickoffs and kicks on everything else
        cols = [t, pd.DataFrame(center(o, i)[i], columns=[f"o_{c}" for c in rate.FEATURES]), pd.DataFrame(center(d, i)[i], columns=[f"d_{c}" for c in rate.FEATURES])]
        for pre, s in (("k_", own), ("r_", against)):
            s = s.div(played, axis=0).reindex(t.team).fillna(0)
            cols.append((s - s.mean()).add_prefix(pre).reset_index(drop=True))
        rows.append(pd.concat(cols, axis=1))
    return pd.concat(rows, ignore_index=True)


def ridge(X, y, a):
    s = X.std(0) + 1e-12
    Z = X / s
    return np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ y) / s


KICK_COLS = [f"{p}{c}" for p in ("k_", "r_") for c in KICKS]


def fit(t, a=3.):
    """One set of point values for offense and defense (a play is worth the same to both), and one for the kicking game."""
    X = np.vstack([t[[f"{s}_{c}" for c in rate.FEATURES]].to_numpy() for s in "od"])
    return dict(play=ridge(X, np.r_[t.off, t.deff], a), kick=ridge(t[KICK_COLS].to_numpy(), t.st.to_numpy(), a))


def apply(t, w):
    p = pd.DataFrame({c: t[[f"{s}_{x}" for x in rate.FEATURES]].to_numpy() @ w["play"] for c, s in (("off", "o"), ("deff", "d"))}, t.index)
    p["st"] = t[KICK_COLS].to_numpy() @ w["kick"]
    p["total"] = p.off - p.deff + p.st
    return p


def agreement(t, p):
    rows = []
    for c in ("off", "deff", "st", "total"):
        rank = np.mean([p[c][i].corr(t[c][i], method="spearman") for i in t.groupby("season").groups.values()])
        within = np.mean([(p[c][i].rank() - t[c][i].rank()).abs().mean() for i in t.groupby("season").groups.values()])
        rows.append(dict(what=c, n=len(t), corr=p[c].corr(t[c]), avg_miss=(p[c] - t[c]).abs().mean(), rank_corr=rank, places_off=within, guess_zero=t[c].abs().mean()))
    return pd.DataFrame(rows).round(3)


def crossval(t, a):
    """Average miss inside the tuning seasons, leaving one season out at a time. Every setting is chosen on this."""
    p = pd.concat([apply(t[t.season == y], fit(t[t.season != y], a)) for y in t.season.unique()]).loc[t.index]
    return agreement(t, p)


def main():
    t = table()
    even, odd = t[t.season.isin(EVEN)], t[t.season.isin(ODD)]
    w = fit(even)
    print("tuning seasons, one left out at a time\n", crossval(even, 3.).to_string(index=False))
    print("held-out odd seasons\n", agreement(odd, apply(odd, w)).to_string(index=False))
    # what goes into forecasts must not know later seasons, so it gets values fitted on tables up to 2010
    early = fit(even[even.season <= 2010])
    print("held-out odd seasons after 2010, values from 2000-2010 only\n", agreement(odd[odd.season > 2010], apply(odd[odd.season > 2010], early)).to_string(index=False))
    names = dict(play=rate.FEATURES, kick=KICK_COLS)
    rate.WEIGHTS.write_text(json.dumps({v: {k: dict(zip(names[k], x[k].round(3).tolist())) for k in names} for v, x in (("all", w), ("early", early))}, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
