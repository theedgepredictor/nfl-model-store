"""The pre-game picture: who should play and how much, how strong each unit is, and how each team is going.

Every row describes a game with what was known before kickoff. The rows for games not yet played come out the same way.
"""
import numpy as np
import pandas as pd

from . import data, ratings

OFF = ["QB", "RB", "WR", "TE", "OL"]
DEF = ["ED", "DI", "LB", "CB", "S"]
USAGE = ["targets", "carries", "attempts", "receptions", "completions", "receiving_yards", "rushing_yards", "passing_yards",
         "receiving_tds", "rushing_tds", "passing_tds", "passing_interceptions", "sacks_suffered", "receiving_air_yards",
         "tackles", "def_sacks", "def_qb_hits", "def_interceptions", "def_pass_defended", "def_tackles_for_loss",
         "fg_att", "fg_made", "pat_made", "passing_air_yards", "passing_first_downs", "rushing_first_downs", "receiving_first_downs"]
FAST, SLOW = 2.5, 10  # half-lives in games: current form, and the level behind it


def _ew(df, cols, by, halflife, suffix):
    """Weighted average of a player's (or team's) earlier games; blanks are skipped, not counted as zero."""
    prev = df.groupby(by, sort=False)[cols].shift()
    out = prev.groupby([df[c] for c in by] if isinstance(by, list) else df[by], sort=False).ewm(halflife=halflife, ignore_na=True).mean()
    out.index = out.index.get_level_values(-1)
    return out.reindex(df.index).add_suffix(suffix)


def panel(tg, stats, snaps, weekly, pri, inactives=False, *, pregame_games=()):
    """Every rostered player for every team game, played or not, with usage history, health and rating.

    `pregame_games` scopes roster-confirmed inactives to selected upcoming games.
    """
    seasons = tg.season.unique()
    r = data.rosters(seasons)
    # a starter named from the practice squad is not on the active roster until the day before the game
    named = tg[tg.points.isna()][["season", "week", "actual_qb"]].rename(columns={"actual_qb": "player_id"})
    named = pd.MultiIndex.from_frame(r[["season", "week", "player_id"]]).isin(pd.MultiIndex.from_frame(named))
    r = r[(r.status.isin(["ACT", "INA"]) | (r.status.eq("DEV") & named)) & r.pos.isin(OFF + DEF + ["K"])]
    base = tg[["game_id", "season", "week", "kickoff", "team", "opp"]].merge(
        r[["season", "week", "team", "player_id", "pos", "years_exp", "status"]], on=["season", "week", "team"])
    s = stats.copy()
    s["tackles"] = s.def_tackles_solo + s.def_tackles_with_assist.fillna(0) + s.def_tackle_assists
    base = base.merge(snaps.drop(columns="team"), on=["game_id", "player_id"], how="left")
    base = base.merge(s[["game_id", "player_id"] + USAGE].drop_duplicates(["game_id", "player_id"]), on=["game_id", "player_id"], how="left", indicator="_s")
    base = base.merge(data.injuries(seasons), on=["season", "week", "team", "player_id"], how="left")
    base = base.merge(data.depth(tg)[["game_id", "player_id", "rank"]], on=["game_id", "player_id"], how="left")
    done = base.game_id.isin(tg[tg.points.notna()].game_id)
    offp = base.pos.isin(OFF)
    share = pd.Series(np.where(offp, base.offense_pct, base.defense_pct), base.index)
    base["played"] = ((share.fillna(0) > 0) | (base._s == "both")).where(done).astype(float)
    base["snap"] = share.fillna(0).where(done)
    k = base.pos.eq("K") | base.season.eq(2012)
    base.loc[k, "snap"] = base.played[k]
    base[USAGE] = base[USAGE].fillna(0).where(base.played == 1)
    base = base.sort_values(["kickoff", "game_id", "player_id"], kind="stable").reset_index(drop=True)

    # shares of the team's targets and carries
    tot = base.groupby(["game_id", "team"])[["targets", "carries"]].transform("sum")
    base["tgt_share"] = base.targets / tot.targets.replace(0, np.nan)
    base["car_share"] = base.carries / tot.carries.replace(0, np.nan)
    hist = USAGE + ["tgt_share", "car_share"]
    base["snap_p"] = base.snap.where(base.played == 1)
    parts = [base, _ew(base, hist + ["snap_p"], "player_id", FAST, "_f"), _ew(base, hist + ["snap_p"], "player_id", SLOW, "_s")]
    g = base.groupby("player_id", sort=False)
    parts.append(pd.DataFrame({
        "last_snap": g.snap.shift(), "last_snap2": g.snap.shift(2), "last_played": g.played.shift(),
        "played_rate": g.played.shift().groupby(base.player_id).ewm(halflife=4).mean().reset_index(level=0, drop=True),
        "career_games": g.played.transform(lambda x: x.shift().cumsum()),
        "same_team": (g.team.shift() == base.team).astype(int), "new_season": (g.season.shift() != base.season).astype(int),
        "days_off": (base.kickoff - g.kickoff.shift()).dt.days.clip(upper=60)}))
    b = pd.concat(parts, axis=1)
    b["hurt"] = b.report_status.map({"Questionable": 1, "Doubtful": 2, "Out": 3}).fillna(0)
    if inactives:
        b.loc[b.status == "INA", "hurt"] = 3
    if pregame_games:
        inactive = b.game_id.isin(pregame_games) & b.status.eq("INA")
        b.loc[inactive, "hurt"] = 3
        b.loc[inactive, "report_status"] = "Inactive"
    b["practice"] = b.practice_status.fillna("").str[:3].map({"Ful": 1, "Lim": 2, "Did": 3}).fillna(0)
    b["rank"] = b["rank"].fillna(9)

    wk = weekly.drop_duplicates(["season", "week", "player_id"], keep="last")
    # `weekly` has a row for each week with games; the next, unplayed week reads the row after the last result
    b = b.merge(wk[["season", "week", "player_id", "skill", "rating"]], on=["season", "week", "player_id"], how="left")
    b = b.merge(pri[["season", "player_id", "madden", "z"]].drop_duplicates(["season", "player_id"]), on=["season", "player_id"], how="left")
    last = b.groupby("player_id")[["skill", "rating"]].ffill()
    b["skill"], b["rating"] = b.skill.fillna(last.skill), b.rating.fillna(last.rating)
    # room left by hurt teammates: their usual share of the ball and of the snaps
    out = b.hurt.ge(2)
    for c, n in (("tgt_share_s", "vac_tgt"), ("car_share_s", "vac_car")):
        b[n] = b[c].fillna(0).mul(b.snap_p_f.fillna(0) > .15).where(out, 0).groupby([b.game_id, b.team]).transform("sum")
    b["vac_snap"] = b.snap_p_f.fillna(0).where(out, 0).groupby([b.game_id, b.team, b.pos]).transform("sum")
    b["pos_snap"] = b.snap_p_f.fillna(0).where(~out, 0).groupby([b.game_id, b.team, b.pos]).transform("sum")
    b["pos_rank"] = b.snap_p_f.fillna(0).where(~out, 0).groupby([b.game_id, b.team, b.pos]).rank(ascending=False, method="first")
    return b


SNAP_X = ["posc", "snap_p_f", "snap_p_s", "last_snap", "last_snap2", "last_played", "played_rate", "career_games", "same_team",
          "new_season", "days_off", "hurt", "practice", "rank", "rating", "z", "years_exp", "vac_snap", "pos_snap", "pos_rank", "week"]


def lgb_params(**kw):
    return dict(dict(n_estimators=250, learning_rate=.04, num_leaves=31, min_child_samples=80, subsample=.8, subsample_freq=1,
                     colsample_bytree=.7, reg_lambda=5, verbose=-1, n_jobs=2, random_state=1), **kw)


def expected_snaps(b, first=2014):
    """Share of the unit's snaps each player should get, trained only on earlier seasons."""
    from lightgbm import LGBMRegressor
    b["posc"] = b.pos.map({p: i for i, p in enumerate(OFF + DEF + ["K"])})
    b["exp_snap"] = np.nan
    for y in range(first, b.season.max() + 1):
        tr, te = b[(b.season < y) & (b.season >= max(2013, y - 6)) & b.snap.notna()], b.season == y
        m = LGBMRegressor(**lgb_params()).fit(tr[SNAP_X], tr.snap)
        b.loc[te, "exp_snap"] = m.predict(b.loc[te, SNAP_X]).clip(0, 1)
    b.loc[b.hurt == 3, "exp_snap"] = 0
    return b


def pick_starters(b, tg, everywhere=False, *, pregame_games=()):
    """Name one quarterback per team: the schedule's listed starter for games still to come, else the player most likely to play.

    Played games list who did start, which was not always known, so they use it only when `everywhere` is set.
    """
    t = tg[["game_id", "team", "actual_qb"]].assign(listed=tg.points.isna() | everywhere)
    b = b.merge(t, on=["game_id", "team"], how="left")
    q = b.pos.eq("QB")
    named = q & b.listed & (b.player_id == b.actual_qb)
    team = [b.game_id, b.team]
    scoped = q & b.game_id.isin(pregame_games)
    eligible = ~scoped | b.hurt.lt(3) if pregame_games else ~scoped
    named &= eligible
    if pregame_games:
        needs_starter = scoped & eligible & ~named.groupby(team).transform("any")
        best = b.exp_snap.where(needs_starter).groupby(team).rank(ascending=False, method="first").eq(1)
        named |= best
        b.loc[~eligible, "exp_snap"] = 0
    settled = named.groupby(team).transform("any") & q & eligible
    b.loc[settled, "exp_snap"] = np.where(named[settled], .96, .04)
    b = b.drop(columns=["actual_qb", "listed"])
    top = b[q].groupby(["game_id", "team"]).exp_snap.transform("max")
    b.loc[q, "qb1"] = ((b.exp_snap[q] == top) & eligible[q]).astype(float)
    return b


def units(b):
    """Skill of each position group, weighted by who should play, and what injuries cost against full strength."""
    d = b[b.pos.isin(OFF + DEF)].copy()
    d["sk"] = d.skill.fillna(0)
    rows = {}
    healthy = d.snap_p_f.fillna(d.exp_snap).where(d.pos_rank < 12, 0)
    for name, w in (("unit", d.exp_snap.fillna(0)), ("full", np.maximum(healthy, d.exp_snap.fillna(0)))):
        r = d.assign(w=w)
        num = (r.w * r.sk).groupby([r.game_id, r.team, r.pos]).sum()
        den = r.w.groupby([r.game_id, r.team, r.pos]).sum()
        rows[name] = (num / den.replace(0, np.nan)).unstack().add_prefix(f"{name}_")
    u = rows["unit"].join(rows["full"]).fillna(0)
    # share of the usual snaps that are missing through injury, by side of the ball
    miss = d.snap_p_f.fillna(0).where(d.hurt >= 2, 0).groupby([d.game_id, d.team, d.pos.isin(OFF)]).sum().unstack()
    u["out_off"], u["out_def"] = miss[True], miss[False]
    qb = d[(d.pos == "QB") & (d.qb1 == 1)].drop_duplicates(["game_id", "team"]).set_index(["game_id", "team"])
    u["qb_skill"], u["qb_id"] = qb.skill, qb.player_id
    u["qb_games"] = qb.career_games.clip(upper=48)
    return u.reset_index()


def quarterback_gap(u, b, tg):
    """How much better today's quarterback is than the ones who built this team's form, which moves and fades like passing form does."""
    skill = b[b.pos.eq("QB")].drop_duplicates(["game_id", "player_id"])[["game_id", "player_id", "skill"]].rename(columns={"player_id": "actual_qb", "skill": "started"})
    t = tg.merge(skill, on=["game_id", "actual_qb"], how="left").merge(u[["game_id", "team", "qb_skill"]], on=["game_id", "team"], how="left").sort_values("kickoff", kind="stable")
    rate, keep = FORM["pass_epa"]
    now, season, past = {}, {}, []
    for r in t.itertuples():
        x = now.get(r.team, 0) * (keep if season.get(r.team, r.season) != r.season else 1)
        past.append(x)
        season[r.team] = r.season
        now[r.team] = x + rate * (r.started - x) if pd.notna(r.points) and pd.notna(r.started) else x
    return t[["game_id", "team"]].assign(qb_gap=(t.qb_skill - past).to_numpy())


FORM = {"pass_epa": (.09, .55), "rush_epa": (.07, .5), "off_success": (.09, .55), "points": (.08, .6), "plays": (.08, .5),
        "dropbacks": (.12, .6), "proe": (.14, .6)}  # how fast each moves in a game, and how much survives the summer


def team_form(tg, pbp, speeds=None):
    """Offense and defense level for each team before each game, allowing for who they played."""
    t = tg.merge(pbp, on=["game_id", "team"], how="left").sort_values(["kickoff", "game_id"])
    out = t[["game_id", "team"]].copy()
    teams = {x: i for i, x in enumerate(sorted(t.team.unique()))}
    me, op, sea = t.team.map(teams).to_numpy(), t.opp.map(teams).to_numpy(), t.season.to_numpy()
    for c, (lr, keep) in (speeds or FORM).items():
        y = t[c].to_numpy(float)
        off, de, lg = np.zeros(32), np.zeros(32), np.nanmean(y[:500])
        a, b = np.empty(len(t)), np.empty(len(t))
        i = 0
        while i < len(t):  # two rows per game, read together before either is used
            if i and sea[i] != sea[i - 1]:
                off, de = off * keep, de * keep
            j = [i, i + 1]
            for r in j:
                a[r], b[r] = off[me[r]], de[me[r]]
            e = [y[r] - lg - off[me[r]] - de[op[r]] for r in j]
            for r, x in zip(j, e):
                if np.isfinite(x):
                    off[me[r]] += lr * x; de[op[r]] += lr * x; lg += .002 * x
            i += 2
        out[f"off_{c}"], out[f"def_{c}"] = a, b
    # short-term form: how much better than expected the last few games went
    t["over"] = t.margin - t.spread
    out["streak"] = t.groupby("team").over.transform(lambda s: s.shift().ewm(halflife=2, ignore_na=True).mean()).fillna(0).values
    return out
