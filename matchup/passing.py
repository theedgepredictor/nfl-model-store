"""Passers have too few games for trees alone, so half of each projection comes from a straight-line (ridge) model with these inputs."""
import numpy as np
import pandas as pd

STATS = ["attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered", "passing_air_yards", "passing_first_downs"]
# attempts' worth of an average passer mixed into each rate per attempt
PULL = {"completions": 250, "passing_yards": 400, "passing_tds": 600, "passing_interceptions": 1500, "sacks_suffered": 200, "passing_air_yards": 150}
COLS = ["pts", "opp_pts", "opp_lead", "blow", "home", "indoor", "windy", "cold", "rain", "snow", "imp_playoff", "coach_pass_lean", "coach_tempo", "off_proe", "qb_skill", "unit_OL",
        "opp_unit_ED", "opp_unit_DI", "opp_unit_LB", "opp_unit_CB", "opp_unit_S", "exp_snap", "starts", "hurt", "practice", "same_team", "rating", "skill", "vac_tgt", "snap_p_f", "snap_p_s",
        "t_attempts", "t_carries", "t_completions", "t_passing_yards", "t_passing_tds", "v", "v_team_yards", "v_team_tds", "v_team_comp"]


def pulled_rate(b, num, den, k):
    """A player's rate over earlier games (each counts half after 20 more), with `k` plays of last season's average at his position mixed in."""
    d = b[[num, den]].astype(float).fillna(0)
    used = (b.targets.fillna(0) + b.carries.fillna(0) + b.attempts.fillna(0)) > 0
    past = d.where(used).groupby(b.player_id).ewm(halflife=20, ignore_na=True, adjust=True).sum().droplevel(0).reindex(b.index)
    past = past.groupby(b.player_id).ffill().groupby(b.player_id).shift().fillna(0)
    year = d.groupby([b.season, b.pos]).sum()
    usual = (year[num] / year[den].replace(0, np.nan)).groupby("pos").shift().groupby("pos").ffill()
    r = pd.Series(pd.MultiIndex.from_frame(b[["season", "pos"]]).map(usual), b.index).astype(float)
    return (past[num] + k * r) / (past[den] + k)


def add(b):
    """b: the player panel after join_team, in kickoff order. Adds the columns to quarterbacks."""
    q = b[b.pos == "QB"]
    g, new = q.player_id, pd.DataFrame(index=q.index)
    before = lambda x: x.groupby(g).shift(fill_value=0)
    full = ((q.snap >= .8) & (q.played == 1)).astype(float)  # games he started and finished
    n = before(full.groupby(g).cumsum())
    new["starts"] = np.log1p(n)
    for s in STATS + ["carries"]:
        x = q[s].where(full == 1).astype(float)
        usual = q.season.map(x.groupby(q.season).mean().shift().ffill().bfill())  # last season's typical finished start
        for h, k, name in ((3, 2, "f"), (12, 3, "s")):
            avg = lambda v: before(v).groupby(g).transform(lambda z: z.ewm(halflife=h).mean())
            w = n.clip(upper=1 / (1 - .5 ** (1 / h)))
            new[f"{s}_full_{name}"] = ((avg(x.fillna(0)) / avg(full).replace(0, np.nan)).fillna(usual) * w + k * usual) / (w + k) - usual
    # the passes he should throw, times his rates
    play = q.exp_snap.fillna(0)
    new["v"] = q.t_attempts * play
    for s, k in PULL.items():
        new[f"v_{s}"] = new.v * pulled_rate(q, s, "attempts", k)
    new["v_team_yards"], new["v_team_tds"], new["v_team_comp"] = q.t_passing_yards * play, q.t_passing_tds * play, q.t_completions * play
    new["blow"] = (q.opp_lead.abs() - 6).clip(lower=0)
    return b.join(new)


def cols(stat):
    return COLS + [f"{s}_full_{n}" for s in dict.fromkeys(["attempts", "completions", stat]) for n in "fs"] + ["carries_full_s"] + ([f"v_{stat}"] if stat in PULL else [])


def ridge(d, stat, first, last, start=2015):
    """Walk forward by season; recent seasons count more. d: the passers players.usable() lets through."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    x, out = d[cols(stat)].astype(float), pd.Series(np.nan, d.index)
    for y in range(first, last + 1):
        tr, te = d.season.between(max(start, y - 11), y - 1) & d.snap.notna(), d.season == y
        z = x.fillna(x[tr].mean()).fillna(0)  # an input with no history yet says nothing
        m = make_pipeline(StandardScaler(), Ridge(alpha=1000)).fit(z[tr], d.loc[tr, stat].fillna(0), ridge__sample_weight=.5 ** ((y - d.season[tr]) / 6))
        out[te] = m.predict(z[te]).clip(0)
    return out
