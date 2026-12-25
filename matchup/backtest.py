"""Score the system on past seasons, each predicted only from the ones before it:  python -m matchup.backtest --season 2026"""
import argparse
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import data, pipeline, players, teams

ESPN = "https://raw.githubusercontent.com/theedgepredictor/fantasy-data-pump/main/processed/football/nfl/projections"
ESPN_COLS = {"targets": "receiving_targets", "receptions": "receiving_receptions", "receiving_yards": "receiving_yards", "receiving_tds": "receiving_touchdowns",
             "carries": "rushing_attempts", "rushing_yards": "rushing_yards", "rushing_tds": "rushing_touchdowns", "attempts": "passing_attempts",
             "completions": "passing_completions", "passing_yards": "passing_yards", "passing_tds": "passing_touchdowns", "passing_interceptions": "passing_interceptions"}


def rmse(p, y, w=None):
    return float(np.sqrt(np.average((p - y) ** 2, weights=w)))


def score_games(f, first=2019):
    """Winner, margin and points: our own number, Elo and the betting line."""
    f = f[(f.season >= first) & f.points.notna()].copy()
    base = f.groupby("season").points.transform("mean")
    f["elo_points"] = base + ((f.elo - f.opp_elo) * 100 / 25 + f.home * 1.8 - (1 - f.is_home_side) * (1 - f.neutral) * 1.8) / 2
    rows = []
    for name, c in (("our number, no betting line", "own_points"), ("Elo", "elo_points"), ("betting line", "mkt_points")):
        h = f[f.is_home_side == 1].merge(f[f.is_home_side == 0][["game_id", c]], on="game_id", suffixes=("", "_o"))
        m, tie = h[c] - h[f"{c}_o"], h.margin == 0
        rows.append(dict(what=name, games=len(h), winner_right=((m > 0) == (h.margin > 0))[~tie].mean(), brier=((teams.win_prob(m) - (h.margin > 0)) ** 2)[~tie].mean(),
                         margin_miss=(m - h.margin).abs().mean(), points_miss=(f[c] - f.points).abs().mean()))
        if c == "own_points":
            edge, res = m - h.spread, h.margin - h.spread
            for gap in (0, 3):
                k = (edge.abs() > gap) & (res != 0)
                rows[-1][f"beat_line_by{gap}"] = float((np.sign(edge) == np.sign(res))[k].mean())
                rows[-1][f"n_by{gap}"] = int(k.sum())
    return pd.DataFrame(rows)


def score_factors(f, target="points", first=2019):
    """How much worse the forecast of one team stat gets without each factor (positive: the factor helps)."""
    def miss(drop):
        p = teams.walk(f, target, teams.columns(drop), first=first)
        ok = p.notna() & f[target].notna()
        return ((p - f[target]) ** 2)[ok], ok
    have = [k for k in teams.FACTORS if k != "news tone" or f.news_tone.abs().sum() > 0]
    out = []
    for k in have:
        rest = tuple(x for x in teams.DROPPED if x != k)
        with_, _ = miss(rest)
        without, _ = miss(rest + (k,))
        d = without - with_
        g = d.groupby(f.game_id[d.index]).mean().to_numpy()
        boot = np.random.default_rng(0).choice(g, (1000, len(g))).mean(1)
        out.append(dict(target=target, factor=k, pct_rmse=100 * (np.sqrt(without.mean() / with_.mean()) - 1), gain=g.mean(), low=np.percentile(boot, 5), high=np.percentile(boot, 95), used=k not in teams.DROPPED))
    return pd.DataFrame(out).sort_values("gain", ascending=False)


def score_ratings(before, panel, first=2019):
    """Next-game error of the moving rating against the launch rating alone and the season's average so far."""
    b = before.merge(panel[["game_id", "player_id", "pos", "season", "kickoff"]], on=["game_id", "player_id"]).sort_values("kickoff")
    b["yw"] = b.y * b.w
    g = b.groupby(["player_id", "season"])
    b["avg"] = ((g.yw.cumsum() - b.yw) / (g.w.cumsum() - b.w)).fillna(b.pred - b.skill - b.opp_allow)
    b = b[b.season >= first]
    return pd.DataFrame([dict(pos=p, games=len(d), ours=rmse(d.pred, d.y, d.w), madden_only=rmse(d.start, d.y, d.w), season_average=rmse(d.avg, d.y, d.w))
                         for p, d in b.groupby("pos")])


def score_players(panel, proj, espn=None):
    """Every expected player, sat out or not, against a recent average; and against ESPN where it listed at least 3 fantasy points."""
    rows = []
    for s in players.STATS:
        d = panel.assign(p=proj[s], avg=players.recent_average(panel, s), y=panel[s].fillna(0))
        d = d[d.p.notna() & d.snap.notna() & (d.career_games > 0)]
        r = dict(stat=s, n=len(d), ours=rmse(d.p, d.y), recent_average=rmse(d.avg, d.y))
        if espn is not None and s in ESPN_COLS:
            e = d.merge(espn[["season", "week", "player_id", "projected_points", s]].rename(columns={s: "espn"}), on=["season", "week", "player_id"])
            e = e[(e.projected_points > 3)]
            r.update(espn_n=len(e), ours_same=rmse(e.p, e.y), espn=rmse(e.espn, e.y), both=rmse((e.p + e.espn) / 2, e.y))
        rows.append(r)
    return pd.DataFrame(rows)


def consistent(e):
    """Drop rows whose stat line is not worth ESPN's own fantasy total. About 2% have yards near double, or far worse, which would flatter us."""
    worth = (e.passing_yards / 25 + 4 * e.passing_tds - 2 * e.passing_interceptions + (e.rushing_yards + e.receiving_yards) / 10
             + 6 * (e.rushing_tds + e.receiving_tds) + e.receptions)
    return e[(worth - e.projected_points).abs() < 1]


def load_espn(seasons):
    """ESPN's weekly projections as saved after each season, so they already leave out players scratched on the day."""
    e = pd.concat([pd.read_parquet(f"{ESPN}/{y}.parquet") for y in seasons], ignore_index=True)
    ids = data.read("players")[["gsis_id", "espn_id"]].dropna().drop_duplicates("espn_id")
    e["espn_id"] = e.player_id.astype(str).str.replace(r"\.0$", "", regex=True)
    e = e.drop(columns="player_id").merge(ids.rename(columns={"gsis_id": "player_id"}), on="espn_id")
    out = e[["season", "week", "player_id", "projected_points"]].copy()
    for s, c in ESPN_COLS.items():
        out[s] = pd.to_numeric(e[f"projected_{c}"], errors="coerce").fillna(0).astype(float)
    return consistent(out).drop_duplicates(["season", "week", "player_id"])


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--season", type=int, required=True, help="last season to load")
    a.add_argument("--out", default="backtest.json")
    a.add_argument("--inactives", action="store_true")
    a.add_argument("--no-line", action="store_true", help="keep the betting line out of the player and team stats too")
    a = a.parse_args()
    w = pipeline.build(a.season, a.inactives, not a.no_line)
    proj = dict(zip(players.STATS, Parallel(5)(delayed(players.project)(w.panel, s) for s in players.STATS)))
    out = dict(games=score_games(w.teams), factors=pd.concat([score_factors(w.teams, s) for s in ("points", "passing_yards", "rushing_yards")]), ratings=score_ratings(w.before, w.panel),
               players=score_players(w.panel, proj, load_espn(range(2019, min(a.season, 2025) + 1))))
    for k, d in out.items():
        print(f"\n{k}\n{d.round(4).to_string(index=False)}")
    with open(a.out, "w") as f:
        json.dump({k: d.to_dict("records") for k, d in out.items()}, f, indent=1)


if __name__ == "__main__":
    main()
