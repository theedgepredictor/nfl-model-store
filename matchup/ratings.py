"""Player ratings that move with every game.

Each player has a hidden skill in their position's own unit (EPA a play for a quarterback, yards a snap for a
receiver, big plays a snap for a defender). It starts from the Madden launch rating and last season's skill,
then a Kalman update moves it after each game: a lot after 40 snaps, a little after 5, and allowing for
the opponent. The number shown is that skill's place among players at the same position, on Madden's 0-99 scale.
"""
import json

import numpy as np
import pandas as pd

from . import data

GROUPS = ["QB", "RB", "WR", "TE", "OL", "ED", "DI", "LB", "CB", "S"]
PARAMS = data.HERE / "rating_params.json"
# log of: noise in one unit of work, trust in Madden, week-to-week drift, summer drift, opponent learning rate
DEFAULT = {"noise": 0.0, "prior": -3.0, "week": -7.0, "summer": -4.0, "opp": -3.0}


def performances(tg, stats, snaps, pbp):
    """One row per player and game: how well they did (y) and over how much work (w)."""
    s = stats.merge(snaps.drop(columns="team"), on=["game_id", "player_id"], how="outer")
    s["pos"] = data.pos_of(s.player_id, s.position)
    sn = snaps.set_index(["game_id", "player_id"]).team
    s["team"] = s.team.fillna(pd.Series(pd.MultiIndex.from_frame(s[["game_id", "player_id"]]).map(sn.to_dict()), index=s.index))
    s = s.drop(columns=["season", "week", "opponent_team", "season_type"]).merge(
        tg[["game_id", "team", "opp", "season", "week", "kickoff"]], on=["game_id", "team"])
    num = s.select_dtypes("number").columns.difference(["season", "week"])
    s[num] = s[num].fillna(0)

    f = data.DATA
    cov = [pd.read_parquet(f / f"advstats_week_def_{y}.parquet", columns=["game_id", "pfr_player_id", "def_yards_allowed", "def_targets", "def_pressures"])
           for y in sorted(tg.season.unique()) if (f / f"advstats_week_def_{y}.parquet").exists()]
    cov = pd.concat(cov)
    ids = data.id_map().dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    cov["player_id"] = cov.pfr_player_id.map(ids)
    s = s.merge(cov.dropna(subset=["player_id"]).drop_duplicates(["game_id", "player_id"]).drop(columns="pfr_player_id"),
                on=["game_id", "player_id"], how="left")
    s["has_cov"] = s.def_yards_allowed.notna()

    y, w = pd.Series(np.nan, s.index), pd.Series(0., s.index)
    q = s.pos.eq("QB")
    w[q] = (s.attempts + s.sacks_suffered + s.carries)[q]
    y[q] = ((s.passing_epa + s.rushing_epa) / w)[q]
    k = s.pos.isin(["RB", "WR", "TE"])
    w[k] = s.offense_snaps[k]
    y[k] = ((s.rushing_yards + s.receiving_yards + 10 * (s.rushing_tds + s.receiving_tds)) / w)[k]
    # Defenders: plays that win downs, in rough expected points
    big = (1.0 * s.def_sacks + .4 * s.def_qb_hits + .5 * s.def_tackles_for_loss + .6 * s.def_pass_defended + 2. * s.def_interceptions
           + 1. * s.def_fumbles_forced + .1 * (s.def_tackles_solo + .5 * s.def_tackle_assists))
    d = s.pos.isin(["ED", "DI", "LB", "CB", "S"])
    w[d] = s.defense_snaps[d]
    # yards allowed in coverage (from 2018) and pressures are measured against the league's rate a snap, so older games stay comparable
    c = s[s.has_cov].groupby(["pos", "season"])[["def_yards_allowed", "def_pressures", "defense_snaps"]].sum()
    rate = c[["def_yards_allowed", "def_pressures"]].div(c.defense_snaps, axis=0)
    rate = rate.groupby("pos").shift().fillna(rate)  # last season's rate; only the first season has to use its own
    at = pd.MultiIndex.from_frame(s[["pos", "season"]])
    allowed, press = (s[x] - rate[x].reindex(at).to_numpy() * s.defense_snaps for x in ("def_yards_allowed", "def_pressures"))
    big = big + np.where(s.has_cov & s.pos.isin(["CB", "S", "LB"]), -.05 * allowed.fillna(0), 0) + np.where(s.has_cov & s.pos.isin(["ED", "DI"]), .3 * press.fillna(0), 0)
    y[d] = (big / w)[d]
    # Linemen have no stats of their own: they share their line's result, which moves them slowly
    tm = pbp.merge(stats.groupby(["game_id", "team"]).sacks_suffered.sum().reset_index(), on=["game_id", "team"])
    tm["line"] = tm.rush_epa - 1.5 * tm.sacks_suffered / tm.dropbacks
    o = s.pos.eq("OL")
    w[o] = s.offense_snaps[o]
    y[o] = s[["game_id", "team"]].merge(tm[["game_id", "team", "line"]], on=["game_id", "team"], how="left").line.to_numpy()[o]
    out = s[["game_id", "season", "week", "kickoff", "player_id", "team", "opp", "pos"]].assign(y=y, w=w)
    return out[(out.w > 0) & np.isfinite(out.y) & out.pos.isin(GROUPS)].drop_duplicates(["game_id", "player_id"])


def priors(rosters, madden):
    """Madden rating as a z-score within season and position; unrated players get their draft slot's rookie average."""
    r = rosters[rosters.pos.isin(GROUPS)].sort_values("week").drop_duplicates(["season", "player_id"])
    r = r[["season", "player_id", "pos", "draft_number", "years_exp"]].merge(madden, on=["season", "player_id"], how="left")
    g = r.groupby(["season", "pos"]).madden
    r["z"] = (r.madden - g.transform("mean")) / g.transform("std")
    r["slot"] = pd.cut(r.draft_number.fillna(300), [0, 16, 32, 64, 105, 180, 262, 999], labels=False)
    rook = r[(r.years_exp == 0) & (r.season <= 2018)].groupby("slot").z.mean()  # learned before the test seasons
    r["z_guess"] = r.slot.map(rook)
    r["z"] = r.z.fillna(r.z_guess)
    return r


def run(perf, pri, pos, prm):
    """Walk one position through time. Returns the skill known before each game, and every player's skill each week."""
    noise, prior, qweek, qsum, lr = (np.exp(prm[k]) for k in ("noise", "prior", "week", "summer", "opp"))
    p = perf[perf.pos == pos].sort_values(["season", "week"])
    pr = pri[pri.pos == pos]
    ids = pd.Index(pd.unique(pd.concat([p.player_id, pr.player_id])))
    teams = pd.Index(sorted(set(p.team) | set(p.opp)))
    th, var = np.full(len(ids), np.nan), np.full(len(ids), prior)
    opp = np.zeros(len(teams))
    league, slope = None, 0.0
    acc = np.zeros((2, 2)), np.zeros(2)  # running regression of season results on Madden, for the starting point
    before, weekly = [], []
    for season, s in p.groupby("season"):
        q = pr[pr.season == season]
        i = ids.get_indexer(q.player_id)
        z = q.z.to_numpy()
        if league is None:
            league = np.average(s.y, weights=s.w)  # the first season only warms the system up
        start = z * slope
        # last season's skill and Madden's opinion, each trusted by how sure it is
        old, ov = th[i], var[i] + qsum
        new = np.where(np.isnan(old), start, (old / ov + start / prior) / (1 / ov + 1 / prior))
        th[i], var[i] = new, np.where(np.isnan(old), prior, 1 / (1 / ov + 1 / prior))
        opp *= .5
        zall = np.zeros(len(ids)); zall[i] = z
        for week, d in s.groupby("week"):
            j, o, w = ids.get_indexer(d.player_id), teams.get_indexer(d.opp), d.w.to_numpy(float)
            miss = np.isnan(th[j])
            th[j[miss]] = 0
            var += qweek
            pred = league + th[j] + opp[o]
            before.append(pd.DataFrame({"game_id": d.game_id.values, "player_id": d.player_id.values, "skill": th[j], "sd": np.sqrt(var[j]),
                                        "opp_allow": opp[o], "pred": pred, "start": league + zall[j] * slope, "y": d.y.values, "w": w}))
            weekly.append((season, week, th[i].copy(), i))
            err = d.y.to_numpy() - pred
            gain = var[j] / (var[j] + noise / w)
            th[j] += gain * err
            var[j] *= 1 - gain
            n = np.bincount(o, w, len(teams)); e = np.bincount(o, w * err, len(teams))
            opp += lr * np.divide(e, n, out=np.zeros_like(e), where=n > 0)
            league += .02 * np.average(err, weights=w)
        t = s.assign(z=pd.Series(zall, ids).reindex(s.player_id).values)
        yy = t.y - np.average(t.y, weights=t.w)
        X = np.c_[np.ones(len(t)), t.z]
        A, b = acc
        A += (X * t.w.values[:, None]).T @ X; b += (X * t.w.values[:, None]).T @ yy.values
        slope = np.linalg.solve(A, b)[1]
    weekly.append((season, week + 1, th[i].copy(), i))  # after the last game played: what the next one will use
    wk = pd.concat([pd.DataFrame({"season": a, "week": b, "player_id": ids[i], "skill": v}) for a, b, v, i in weekly])
    return pd.concat(before, ignore_index=True), wk.assign(pos=pos)


def loss(before, seasons=None):
    b = before if seasons is None else before[before.game_id.str[:4].astype(int).isin(seasons)]
    return np.average((b.y - b.pred) ** 2, weights=b.w)


def fit(perf, pri, last=2018):
    """Choose each position's five settings on seasons up to `last`, by next-game error."""
    from joblib import Parallel, delayed
    from scipy.optimize import minimize
    perf, pri = perf[perf.season <= last], pri[pri.season <= last]
    keys = list(DEFAULT)

    def one(pos):
        p = perf[perf.pos == pos]
        v = np.average((p.y - np.average(p.y, weights=p.w)) ** 2, weights=p.w)
        n0 = np.log(v * np.average(p.w))
        x0 = np.array([n0, np.log(v) - 2.5, np.log(v) - 6, np.log(v) - 4, -3.0])
        f = lambda x: loss(run(p, pri, pos, dict(zip(keys, x)))[0], range(2014, last + 1))
        r = minimize(lambda x: f(np.r_[x0[0], x]), x0[1:], method="Nelder-Mead", options=dict(maxfev=50, initial_simplex=np.vstack([x0[1:]] + [x0[1:] + 1.2 * e for e in np.eye(4)])))
        return pos, dict(zip(keys, map(float, np.r_[x0[0], r.x])))
    out = dict(Parallel(n_jobs=10)(delayed(one)(g) for g in GROUPS))
    PARAMS.write_text(json.dumps(out, indent=1))
    return out


def build(perf, pri):
    """All positions. `before` has one row per player and game; `weekly` one per rostered player and week, with the 0-99 rating."""
    prm = json.loads(PARAMS.read_text())
    parts = [run(perf, pri, g, prm[g]) for g in GROUPS]
    before = pd.concat([a for a, _ in parts], ignore_index=True)
    weekly = pd.concat([b for _, b in parts], ignore_index=True)
    weekly["rating"] = _scale(weekly, pri)
    return before, weekly


def _scale(weekly, pri):
    """Rank within position and week, read off against the most recent Madden launch list for that position."""
    out = pd.Series(index=weekly.index, dtype=float)
    have = pri.dropna(subset=["madden"])
    for (season, pos), d in weekly.groupby(["season", "pos"]):
        ref = have[(have.pos == pos) & (have.season <= season)]
        ref = np.sort(ref[ref.season == ref.season.max()].madden)
        pct = d.groupby("week").skill.rank(pct=True, method="average")
        out[d.index] = np.interp(pct, np.linspace(0, 1, len(ref)), ref)
    return out.round(1)
