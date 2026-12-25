"""Do the ratings improve the matchup model?  python -m playvalue.backtest <teams.parquet>

The file is the matchup package's table of teams by game (World.teams). Each season is predicted by models fitted on earlier ones only.
"""
import sys

import numpy as np
import pandas as pd

from matchup import teams as T

from .plays import OUT

PERIODS = ((2017, 2021), (2022, 2026))
PV = ["pv_off", "pv_def", "pv_st"]
QB = "pv_qb_change"
SPLIT = ["pv_off_pass", "pv_off_run", "pv_def_pass", "pv_def_run"]


def join(f):
    b = pd.read_parquet(OUT / "before_game.parquet").drop(columns=["season", "week"])
    f = f.merge(b, on=["game_id", "team"], how="left")
    o = b.rename(columns={"team": "opp", **{c: f"opp_{c}" for c in b if c.startswith("pv_")}})
    return f.merge(o, on=["game_id", "opp"], how="left").sort_values(["kickoff", "game_id", "is_home_side"], ignore_index=True)


def variants():
    now, pv, split = T.columns(T.DROPPED), T.both(*PV), T.both(*SPLIT)
    form = [c for c in T.FACTORS["team form"] if "elo" not in c]
    return {"today": now, "add ratings": now + pv, "add ratings and quarterback": now + pv + T.both(QB), "add ratings and splits": now + pv + split,
            "only elo, ratings and quarterback": T.ALWAYS + T.both("elo", *PV, QB),
            "swap team form for ratings": [c for c in now if c not in form] + pv + split}


def winners(f, p):
    """Winner right, chance score and average margin miss, by period."""
    d = f[["game_id", "season", "is_home_side", "margin", "points"]].assign(p=p)
    h = d[d.is_home_side == 1].merge(d[d.is_home_side == 0][["game_id", "p"]], on="game_id", suffixes=("", "_o"))
    h = h[h.p.notna() & h.p_o.notna() & h.margin.notna()].assign(m=lambda x: x.p - x.p_o)
    out = []
    for lo, hi in PERIODS:
        x = h[h.season.between(lo, hi)]
        k = x.margin != 0
        out += [len(x), 100 * ((x.m > 0) == (x.margin > 0))[k].mean(), ((T.win_prob(x.m) - (x.margin > 0)) ** 2)[k].mean(), (x.m - x.margin).abs().mean()]
    return out


def gain(f, stat, base, new, draws=1000):
    """Percent of squared error removed in each period with a 90% range, from redrawing whole weeks (games of one week share teams' form and weather)."""
    e, out = (base - f[stat]) ** 2, []
    x = e - (new - f[stat]) ** 2
    ok = e.notna() & x.notna()
    for lo, hi in PERIODS:
        i = ok & f.season.between(lo, hi)
        w = pd.DataFrame({"x": x[i], "e": e[i]}).groupby([f.season[i], f.week[i]]).sum().to_numpy()
        d = w[np.random.default_rng(0).integers(0, len(w), (draws, len(w)))].sum(1)
        out += [100 * w[:, 0].sum() / w[:, 1].sum(), *np.percentile(100 * d[:, 0] / d[:, 1], [5, 95])]
    return out


ALPHAS = (300, 1500, 6000)


def predict(f, stat, cols):
    """Walk forward; how hard to pull the weights in is chosen for each set of columns on 2015 and 2016, before the first test season."""
    p = {a: T.walk(f, stat, cols, alpha=a, first=2015) for a in ALPHAS}
    early = f.season < 2017
    a = min(p, key=lambda k: ((p[k] - f[stat]) ** 2)[early].mean())
    return p[a].where(~early), a


def main(path, stats, line=False):
    f = join(pd.read_parquet(path))
    print("rows without a rating since 2014:", int(f[f.season >= 2014].pv_off.isna().sum()), "| betting line used:", line)
    for s in stats:
        p = {k: predict(f, s, c + (T.MARKET if line else [])) for k, c in variants().items()}
        for k, (new, a) in p.items():
            g = gain(f, s, p["today"][0], new)
            print(f"{s:16}{k:28}alpha {a:<6}" + ("" if k == "today" else "  |  ".join("{:+.2f} ({:+.2f} to {:+.2f})".format(*g[i:i + 3]) for i in (0, 3))), flush=True)
        if s == "points":
            for k, (new, _) in p.items():
                print(f"  winners {k:28}" + "  ".join(f"{x:.4g}" for x in winners(f, new)))
            print("  winners betting line".ljust(38) + "  ".join(f"{x:.4g}" for x in winners(f, f.mkt_points)))


if __name__ == "__main__":
    main(sys.argv[1], [a for a in sys.argv[2:] if a != "line"] or ["points"], "line" in sys.argv)
