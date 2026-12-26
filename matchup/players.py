"""Player stat lines for one matchup.

One small boosted-tree model per stat. Inputs: expected snaps, the player's own recent and longer-run numbers, ratings on both
sides, what this opponent allows to the position, the team's expected volume and points, health of teammates, and weather.
"""
import numpy as np
import pandas as pd

from . import passing, receiving, rushing
from .features import DEF, lgb_params

BALL = ["QB", "RB", "WR", "TE"]
STATS = {  # stat: (positions, kind)
    "attempts": (["QB"], "count"), "completions": (["QB"], "count"), "passing_yards": (["QB"], "yards"), "passing_tds": (["QB"], "count"),
    "passing_interceptions": (["QB"], "count"), "sacks_suffered": (["QB"], "count"),
    "carries": (["QB", "RB", "WR"], "count"), "rushing_yards": (["QB", "RB", "WR"], "yards"), "rushing_tds": (["QB", "RB", "WR", "TE"], "count"),
    "targets": (["RB", "WR", "TE"], "count"), "receptions": (["RB", "WR", "TE"], "count"),
    "receiving_yards": (["RB", "WR", "TE"], "yards"), "receiving_tds": (["RB", "WR", "TE"], "count"),
    "tackles": (DEF, "count"), "def_sacks": (DEF, "count"), "def_pass_defended": (DEF, "count"), "def_interceptions": (DEF, "count"),
    "def_tackles_for_loss": (DEF, "count"),
    "fg_made": (["K"], "count"), "pat_made": (["K"], "count"), "fg_att": (["K"], "count"),
    # the share a player gets of his team's targets and rushes, zero if he sits out
    "tgt_share": (["RB", "WR", "TE"], "yards"), "car_share": (["QB", "RB", "WR"], "yards"),
    "passing_air_yards": (["QB"], "yards"), "receiving_air_yards": (["RB", "WR", "TE"], "yards"),
    "passing_first_downs": (["QB"], "count"), "rushing_first_downs": (["QB", "RB", "WR"], "count"), "receiving_first_downs": (["RB", "WR", "TE"], "count"),
    "def_qb_hits": (DEF, "count"),
}
# the player's own history that speaks to each stat
OWN = {
    "attempts": ["attempts", "completions"], "completions": ["attempts", "completions"], "passing_yards": ["attempts", "completions", "passing_yards"],
    "passing_tds": ["attempts", "passing_yards", "passing_tds"], "passing_interceptions": ["attempts", "passing_interceptions"],
    "sacks_suffered": ["attempts", "sacks_suffered"],
    "carries": ["carries", "car_share"], "rushing_yards": ["carries", "car_share", "rushing_yards"], "rushing_tds": ["carries", "car_share", "rushing_yards", "rushing_tds"],
    "targets": ["targets", "tgt_share", "receptions"], "receptions": ["targets", "tgt_share", "receptions"],
    "receiving_yards": ["targets", "tgt_share", "receptions", "receiving_yards", "receiving_air_yards"],
    "receiving_tds": ["targets", "tgt_share", "receiving_yards", "receiving_tds", "receiving_air_yards"],
    "tackles": ["tackles"], "def_sacks": ["def_sacks", "def_qb_hits"], "def_pass_defended": ["def_pass_defended", "def_interceptions"],
    "def_interceptions": ["def_pass_defended", "def_interceptions"], "def_tackles_for_loss": ["def_tackles_for_loss", "tackles"],
    "fg_made": ["fg_att", "fg_made"], "pat_made": ["pat_made"], "fg_att": ["fg_att", "fg_made"],
    "tgt_share": ["targets", "tgt_share", "receptions"], "car_share": ["carries", "car_share"],
    "passing_air_yards": ["attempts", "passing_yards", "passing_air_yards"], "receiving_air_yards": ["targets", "tgt_share", "receiving_yards", "receiving_air_yards"],
    "passing_first_downs": ["attempts", "passing_yards", "passing_first_downs"], "rushing_first_downs": ["carries", "car_share", "rushing_yards", "rushing_first_downs"],
    "receiving_first_downs": ["targets", "tgt_share", "receiving_yards", "receiving_first_downs"], "def_qb_hits": ["def_qb_hits", "def_sacks"],
}
# the projected team stat each player stat should add up to
TEAM_TOTAL = {"carries": "carries", "rushing_yards": "rushing_yards", "rushing_tds": "rushing_tds", "targets": "attempts",
              "receptions": "completions", "receiving_yards": "passing_yards", "receiving_tds": "passing_tds", "tackles": "tackles"}
COMMON = ["posc", "exp_snap", "snap_p_f", "snap_p_s", "rating", "z", "skill", "rank", "pos_rank", "career_games", "same_team", "hurt", "practice",
          "vac_tgt", "vac_car", "vac_snap", "home", "indoor", "windy", "cold", "rain", "snow", "pts", "opp_pts",
          "imp_playoff", "coach_pass_lean", "coach_tempo", "allow_f", "allow_s", "opp_lead"]
TEAM_OFF = ["t_attempts", "t_carries", "qb_skill", "unit_OL", "off_proe", "opp_unit_ED", "opp_unit_DI", "opp_unit_LB", "opp_unit_CB", "opp_unit_S"]
TEAM_DEF = ["o_attempts", "o_carries", "opp_qb_skill", "opp_unit_OL", "opp_off_proe", "opp_unit_WR", "opp_unit_RB"]


def allowed(b, stat):
    """What this opponent has given up to the position in this stat, against what those players usually get."""
    d = b[b.pos.isin(STATS[stat][0])]
    over = (d[stat].fillna(0) - (d[f"{stat}_s"].fillna(0) * d.exp_snap / d.snap_p_s.clip(lower=.05)).clip(upper=60 if STATS[stat][1] == "count" else 450)).where(d.snap.notna())
    a = over.groupby([d.opp, d.kickoff, d.game_id, d.pos]).sum(min_count=1).reset_index(name="x").sort_values("kickoff")
    g = a.groupby(["opp", "pos"]).x
    a["allow_f"] = g.transform(lambda s: s.shift().ewm(halflife=4, ignore_na=True).mean())
    a["allow_s"] = g.transform(lambda s: s.shift().ewm(halflife=14, ignore_na=True).mean())
    return d[["game_id", "opp", "pos"]].merge(a.drop(columns=["x", "kickoff"]), on=["game_id", "opp", "pos"], how="left").set_index(d.index)[["allow_f", "allow_s"]]


def join_team(b, teamf, pts, opp_pts, volume):
    """Attach the game's setting. `pts` is expected points; `volume` holds the projected team stats named in TEAM_TOTAL."""
    t = teamf[["game_id", "team", "home", "indoor", "windy", "cold", "rain", "snow", "imp_playoff", "coach_pass_lean", "coach_tempo",
               "qb_skill", "unit_OL", "off_proe", "opp_qb_skill", "opp_unit_OL", "opp_off_proe"] + [f"opp_unit_{p}" for p in DEF + ["WR", "RB"]]].copy()
    t["pts"], t["opp_pts"] = pts, opp_pts
    t["opp_lead"] = t.opp_pts - t.pts
    for s, v in volume.items():
        t[f"t_{s}"] = v
    o = t[["game_id", "team", "t_attempts", "t_carries"]].rename(columns={"team": "opp", "t_attempts": "o_attempts", "t_carries": "o_carries"})
    return place_shares(ball_shares(b.merge(t, on=["game_id", "team"]).merge(o, on=["game_id", "opp"])))


def ball_shares(b):
    """Split each team's targets and carries among those expected to play, so a teammate's absence lifts the rest."""
    b = b.sort_values(["kickoff", "game_id"], kind="stable")
    team = [b.game_id, b.team]
    for c, vol in (("tgt", "t_attempts"), ("car", "t_carries")):
        for s in "fs":
            role = (b.exp_snap / b.snap_p_f.clip(lower=.1)).clip(0, 2).fillna(0)
            v = (b[f"{c}_share_{s}"].fillna(0) * role).where(b.hurt < 3, 0)
            b[f"{c}_norm_{s}"] = v / v.groupby(team).transform("sum").clip(lower=.3)
        b[f"{c}_last"] = b.groupby("player_id")[f"{c}_share"].shift()
        b[f"{c}_exp"] = b[f"{c}_norm_f"] * b[vol]
    return b


def place_shares(b):
    """What this team has lately given its first, second, third... man at the position, whoever he was, and the place each player holds now."""
    b["place"] = b.exp_snap.where(b.hurt < 3, 0).groupby([b.game_id, b.team, b.pos]).rank(ascending=False, method="first")
    games = b.groupby(["game_id", "team"], sort=False).agg(done=("snap", lambda s: s.notna().any()))  # b is in kickoff order
    d = b[b.pos.isin(BALL[1:]) & (b.played == 1)]
    for c in ("tgt", "car"):
        place = d[f"{c}_share"].groupby([d.game_id, d.team, d.pos]).rank(ascending=False, method="first").rename("place")
        w = d[f"{c}_share"].groupby([d.game_id, d.team, d.pos, place]).sum().unstack(["pos", "place"]).fillna(0).reindex(games.index)
        w = w[[x for x in w if x[1] <= 5]].where(games.done, np.nan)
        w = w.groupby(level="team", sort=False).transform(lambda s: s.shift().ewm(halflife=6, ignore_na=True).mean())
        b = b.merge(w.stack(["pos", "place"], future_stack=True).rename(f"{c}_place").reset_index(), on=["game_id", "team", "pos", "place"], how="left")
    return b


def cols(stat):
    own = [f"{c}_{s}" for c in OWN[stat] for s in "fs"]
    ball = "tgt" if "targets" in OWN[stat] else "car" if "carries" in OWN[stat] else None
    own += [f"{ball}_{x}" for x in ("norm_f", "norm_s", "last", "exp", "place")] + ["place"] if ball else []
    own += receiving.COLS if stat in receiving.STATS else [c for c in rushing.COLS if c not in COMMON] if stat in rushing.STATS else []
    return COMMON + own + (TEAM_DEF if STATS[stat][0] == DEF else TEAM_OFF)


def usable(b, stat):
    """Players with a real chance to play; quarterbacks only when they are the expected starter."""
    ok = b.pos.isin(STATS[stat][0]) & (b.exp_snap > .08)
    return ok & (b.pos.ne("QB") | b.qb1.eq(1))


def fit(b, stat, train, drop=(), **kw):
    """The fitted model for one stat and the columns it reads."""
    from lightgbm import LGBMRegressor
    c = [x for x in cols(stat) if x not in drop]
    y = b.loc[train, stat].fillna(0)  # a player who sat out had nothing: the projection carries that risk
    p = dict(objective="poisson") if STATS[stat][1] == "count" else {}
    trees = 220 if len(STATS[stat][0]) == 1 else 400  # passers and kickers have a tenth of the rows
    m = LGBMRegressor(**lgb_params(n_estimators=trees, learning_rate=.03, num_leaves=15, min_child_samples=100, **{**p, **kw}))
    return m.fit(b.loc[train, c], y.clip(lower=0) if p else y), c


def fit_predict(b, stat, train, test, drop=(), **kw):
    m, c = fit(b, stat, train, drop, **kw)
    return m.predict(b.loc[test, c])


def project(b, stat, first=2019, last=None, start=2015, drop=()):
    """Walk forward: each season predicted by a model that has only seen earlier ones (and, for rushes and targets, this season's finished blocks of weeks)."""
    last = int(last or b.season.max())
    if STATS[stat][0] == ["K"]:
        return kicker_line(b, stat, first, last, start)
    p = _trees(b, stat, first, last, start, drop)
    if stat in passing.STATS:
        return (p + passing.ridge(b[usable(b, stat)], stat, first, last, start).reindex(b.index)) / 2
    # two ways to the same number miss differently, so their average misses less
    if stat == "carries":
        return (p + _to_team(b, stat, (project(b, "car_share", first, last, start, drop) * b.t_carries).clip(lower=0), start)) / 2
    if stat == "rushing_yards":
        return (p + _to_team(b, stat, (project(b, "carries", first, last, start, drop) * b.ypc.fillna(4.2)).clip(lower=0), start)) / 2
    return p


KICK = ["pts", "opp_pts", "indoor", "windy", "cold"]


def kicker_line(b, stat, first=2019, last=None, start=2015):
    """A kicker has too few games for trees. Trained on kickers who played, then multiplied by the chance he does; recent seasons count more."""
    from sklearn.linear_model import PoissonRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    out, ok = pd.Series(np.nan, b.index), b.pos.eq("K") & (b.exp_snap > .08) & b[KICK].notna().all(axis=1)
    for y in range(first, (last or b.season.max()) + 1):
        tr, te = ok & b.season.between(start, y - 1) & b.played.eq(1), ok & b.season.eq(y)
        m = make_pipeline(StandardScaler(), PoissonRegressor(alpha=.02, max_iter=500))
        m.fit(b.loc[tr, KICK], b.loc[tr, stat], poissonregressor__sample_weight=.5 ** ((y - b.season[tr]) / 6))
        out[te] = m.predict(b.loc[te, KICK]) * b.exp_snap[te]
    return out


def _trees(b, stat, first, last, start, drop):
    d = b[usable(b, stat)].drop(columns=["allow_f", "allow_s"], errors="ignore").join(allowed(b, stat))
    out, kw = pd.Series(np.nan, b.index), {}
    if stat in ("receiving_yards", "receiving_air_yards"):  # many zeros and a long right tail
        d[stat], kw = d[stat].clip(lower=0), dict(objective="tweedie", tweedie_variance_power=1.3)
    refit = (0, 4, 8, 12) if stat in receiving.STATS + rushing.STATS else (0,)  # learn again after these weeks
    for y in range(first, last + 1):
        for lo, hi in zip(refit, refit[1:] + (99,)):
            te = (d.season == y) & d.week.gt(lo) & d.week.le(hi)
            tr = d.snap.notna() & (d.season.between(max(start, y - 7), y - 1) | (d.season == y) & d.week.le(lo))
            if te.any():
                p = pd.Series(fit_predict(d, stat, tr, te, drop, **kw), d.index[te])
                out[p.index] = toward_team(d, stat, tr, te, p) if stat in TEAM_TOTAL else p
    return out


def _to_team(b, stat, p, start):
    d, out = b[usable(b, stat)], p.copy()
    for y in b.season[p.notna()].unique():
        tr, te = d.season.between(max(start, y - 7), y - 1) & d.snap.notna(), (d.season == y) & p[d.index].notna()
        out[d.index[te]] = toward_team(d, stat, tr, te, p[d.index[te]])
    return out


def team_tackles(f, b, kind="p"):
    """Tackles each team's defense should be credited with: plays it should face, times the league's rate, times this stadium's habit.

    Assists are the home scorer's call, and some give far more than others. `f` has a row per team and game, `b` is the player panel.
    Unplayed games have no tackles, so they only read what came before.
    """
    k = ["game_id", "team"]
    faced = f[["game_id", "opp"]].assign(faced=f.carries + f.completions, will=f[f"{kind}_carries"] + f[f"{kind}_completions"]).rename(columns={"opp": "team"})
    made = b[b.snap.gt(0)].groupby(k).tackles.sum(min_count=1).rename("made").reset_index()
    t = f[k + ["opp", "kickoff", "is_home_side", "neutral"]].merge(faced, on=k, how="left").merge(made, on=k, how="left")
    t["home"] = np.where(t.neutral.eq(1), "neutral", np.where(t.is_home_side.eq(1), t.team, t.opp))
    g = t.groupby("game_id").agg(kickoff=("kickoff", "first"), home=("home", "first"), made=("made", lambda s: s.sum(min_count=2)),
                                 faced=("faced", lambda s: s.sum(min_count=2))).sort_values("kickoff", kind="stable")
    g[["made", "faced"]] = g[["made", "faced"]].where(g[["made", "faced"]].notna().all(axis=1))
    before = lambda s, h: s.shift().ewm(halflife=h, ignore_na=True)
    league = before(g.made, 150).mean() / before(g.faced, 150).mean()
    g["league"] = league.groupby(g.kickoff.dt.date).transform("first")  # games on the same day do not see each other
    g["usual"] = g.faced * g.league
    seen = g.groupby("home")[["made", "usual"]].transform(lambda s: before(s.where(g.usual.notna()), 16).sum()).fillna(0)
    few = 480  # about four games of tackles from an average scorer
    g["scorer"] = ((seen.made + few) / (seen.usual + few)).where(g.home.ne("neutral"), 1)
    return (t.will * t.game_id.map(g.league * g.scorer)).set_axis(f.index)


def toward_team(d, stat, train, test, p):
    """Move each player halfway to where his team's players would add up to their usual part of the team's projected total.

    Each player is predicted alone, so without this the sum drifts. Halfway did best on 2017-2021 and helped again after.
    """
    vol, game = f"t_{TEAM_TOTAL[stat]}", ["game_id", "team"]
    past = d[train & d[vol].notna()]
    usual = past[stat].fillna(0).sum() / past.drop_duplicates(game)[vol].sum()
    now = d[test]
    ratio = now[vol] * usual / p.groupby([now.game_id, now.team]).transform("sum")
    return p * (1 + .5 * (ratio.fillna(1) - 1))


def recent_average(b, stat):
    """The simple rival: the player's average over recent games played, zero if ruled out."""
    return b[f"{stat}_f"].fillna(0).where(b.hurt < 3, 0)
