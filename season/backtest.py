"""Simulate past seasons from the same week, knowing only what was known then:  python -m season.backtest --season 2026"""
import argparse
import json
from functools import partial

import numpy as np
import pandas as pd

from matchup import data

from . import project, simulate, strength


def one(world, season, week, tau, rate, sims):
    out = project.build(world, season, sims, tau=tau, rate=rate, week=week, now=pd.Timestamp("1900-01-01"))
    g = world.games[world.games.season == season]
    post = g[g.playoff == 1]
    made = set(post.home_team) | set(post.away_team)
    sb = post[post.game_type == "SB"].iloc[0]
    champion = sb.home_team if sb.result > 0 else sb.away_team
    p = np.array([t["chances"]["playoffs"] for t in out["teams"]])
    y = np.array([t["code"] in made for t in out["teams"]], float)
    q = np.clip(p, 1 / sims, 1 - 1 / sims)
    return dict(brier=float(((p - y) ** 2).mean()), log=float(-(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()),
                equal=float(((simulate.spots(season) / 16 - y) ** 2).mean()), champion=champion,
                champion_chance=next(t["chances"]["super_bowl"] for t in out["teams"] if t["code"] == champion),
                favorite=out["champion"])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--season", type=int, required=True, help="the season being played; the ones before it are scored")
    a.add_argument("--weeks", type=int, nargs="+", default=[8, 12, 16])
    a.add_argument("--first", type=int, default=2018)
    a.add_argument("--taus", type=float, nargs="+", default=[0, 1.5, 3, 4.5])
    a.add_argument("--halflives", type=float, nargs="+", default=[.5, 2, 4], help="games over which a team's strength is averaged")
    a.add_argument("--sims", type=int, default=4000)
    a = a.parse_args()
    data.download(a.season)
    w = project.load_world(a.season)
    seasons = range(a.first, a.season)
    runs = []
    variants = [("this", h, partial(strength.rate, halflife=h), tau) for h in sorted({*a.halflives, strength.HALFLIFE}) for tau in sorted({*a.taus, project.TAU})]
    variants.append(("elo", strength.HALFLIFE, strength.rate_elo, project.TAU))
    for name, h, rate, tau in variants:
        for season in seasons:
            for week in a.weeks:
                runs.append(dict(model=name, halflife=h, tau=tau, season=season, week=week, **one(w, season, week, tau, rate, a.sims)))
    d = pd.DataFrame(runs)
    print(d.groupby(["model", "halflife", "tau", "week"])[["brier", "log", "equal", "champion_chance"]].mean().round(4).to_string())
    print(d.groupby(["model", "halflife", "tau"])[["brier", "log", "champion_chance"]].mean().round(4).to_string())
    ours = d[(d.model == "this") & (d.halflife == strength.HALFLIFE) & (d.tau == project.TAU)]
    elo = d[d.model == "elo"]
    by_week = []
    for week in a.weeks:
        o, e = ours[ours.week == week], elo[elo.week == week]
        by_week.append(dict(week=week, brier=round(o.brier.mean(), 4), brier_elo=round(e.brier.mean(), 4), brier_equal=round(o.equal.mean(), 4),
                            beats_elo=bool(o.brier.mean() < e.brier.mean()), beats_equal=bool(o.brier.mean() < o.equal.mean()),
                            champions=[dict(season=int(r.season), champion=r.champion, chance=r.champion_chance, favorite=r.favorite) for r in o.itertuples()]))
    out = dict(seasons=list(seasons), score="Brier score for making the playoffs, lower is better",
               caution="Title chances have one winner a year, so they are reported without claiming proof. "
                       "The winner model's settings were chosen looking at some of these seasons.", weeks=by_week)
    project.OUT.mkdir(parents=True, exist_ok=True)
    (project.OUT / "backtest.json").write_text(json.dumps(out, indent=1), "utf8")


if __name__ == "__main__":
    main()
