"""Team stats, points and winner for one game."""
import numpy as np
import pandas as pd
from scipy.stats import norm

from . import context, features

STATS = ["points", "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
         "carries", "rushing_yards", "rushing_tds", "total_yards", "turnovers", "penalty_yards", "first_downs",
         "plays", "pass_rate", "third_down_rate", "red_zone_trips", "red_zone_tds"]
MARKET = ["mkt_points", "mkt_opp_points"]
# Stats whose own past helps predict them: how fast each moves in a game, and how much survives the summer
FAST, SLOW = (.06, .6), (.03, .75)
OWN_FORM = {**dict.fromkeys(["attempts", "completions", "passing_yards", "sacks_suffered", "carries", "rushing_yards", "total_yards", "first_downs", "pass_rate"], FAST), "penalty_yards": SLOW}
LUCK = {"passing_interceptions": 3000, "turnovers": 6000}  # mostly luck, so pulled harder toward average


def frame(g, tg, stats_team, units, form, importance, travel, weather, coaching, elo, news=None):
    """One row per team and game: both teams' level, health and situation, plus what then happened."""
    f = tg.drop(columns="opp_rest").merge(units, on=["game_id", "team"], how="left").merge(form, on=["game_id", "team"], how="left")
    f = f.merge(importance, on=["game_id", "team"], how="left").merge(travel, on=["game_id", "team"], how="left")
    f = f.merge(coaching, on=["game_id", "team"], how="left")
    e = pd.concat([elo.merge(g[["game_id", c]], on="game_id").rename(columns={c: "team", x: "elo"})[["game_id", "team", "elo"]]
                   for c, x in (("home_team", "elo_home"), ("away_team", "elo_away"))])
    f = f.merge(e, on=["game_id", "team"], how="left")
    if news is not None:
        f = f.merge(news, on=["game_id", "team"], how="left")
    else:
        f["news_tone"] = np.nan
    f["rest"] = f.rest.clip(4, 14)
    f["rookie_qb"] = (12 - f.qb_games.fillna(0)).clip(lower=0)
    for p in features.OFF + features.DEF:
        f[f"hurt_{p}"] = f[f"unit_{p}"] - f[f"full_{p}"]
    f["elo"] = (f.elo - 1500) / 100
    side = [c for c in f if c.startswith(("unit_", "hurt_", "off_", "def_", "coach_", "news_"))] + [
        "elo", "rest", "miles", "tz_shift", "alt_gain", "imp_playoff", "imp_first", "playoff_odds", "out_off", "out_def",
        "rookie_qb", "streak", "qb_skill", "qb_gap"]
    num = f[side].apply(pd.to_numeric)
    f[side] = num.fillna(num.groupby(f.season).mean().shift().reindex(f.season).set_axis(f.index)).fillna(0)  # a gap gets last season's average, never this one's
    opp = f[["game_id", "team"] + side].rename(columns={"team": "opp", **{c: f"opp_{c}" for c in side}})
    f = f.merge(opp, on=["game_id", "opp"]).merge(weather, on="game_id")
    f["mkt_opp_points"] = f.total_line - f.mkt_points
    s = stats_team.copy()
    s["total_yards"] = s.passing_yards + s.rushing_yards + s.sack_yards_lost.abs() * -1
    s["turnovers"] = s.passing_interceptions + s.fumbles_lost_total
    s["first_downs"] = s.passing_first_downs + s.rushing_first_downs
    f = f.merge(s[["game_id", "team"] + STATS[1:]], on=["game_id", "team"], how="left")
    return f.sort_values(["kickoff", "game_id", "is_home_side"]).reset_index(drop=True)


def own_form(f, tg):
    """What this team makes of each stat and what its opponents make against it, allowing for who they played, before each game."""
    t = features.team_form(tg, f[["game_id", "team"] + list(OWN_FORM)], OWN_FORM).drop(columns="streak")
    t = t.rename(columns={c: f"own_{c}" for c in t if c not in ("game_id", "team")})
    o = t.rename(columns={"team": "opp", **{c: f"opp_{c}" for c in t if c not in ("game_id", "team")}})
    return f.merge(t, on=["game_id", "team"], how="left", validate="1:1").merge(o, on=["game_id", "opp"], how="left", validate="1:1")


def project(f, stat, market=False, first=2015):
    """One team stat, walking forward. Points use none of the extras, so the winner is unchanged."""
    own = both(f"own_off_{stat}", f"own_def_{stat}") if stat in OWN_FORM else []
    return walk(f, stat, columns(DROPPED, market) + own, alpha=LUCK.get(stat, 1500), first=first)


def both(*cols):
    return [c for x in cols for c in (x, f"opp_{x}")]


# Named factors, so each can be switched off and its worth measured
FACTORS = {
    "team form": both(*[f"{s}_{c}" for s in ("off", "def") for c in features.FORM], "elo"),  # not `streak`: it is measured against past betting lines, so it is only shown
    "player ratings": both(*[f"unit_{p}" for p in features.OFF + features.DEF], "qb_gap"),
    "injuries": both(*[f"hurt_{p}" for p in features.OFF + features.DEF], "out_off", "out_def", "rookie_qb"),
    "coaching": both("coach_pass_lean", "coach_tempo", "coach_go", "coach_games"),
    "weather": ["indoor", "rain", "snow", "cold", "windy"],
    "travel and rest": both("miles", "tz_shift", "alt_gain", "rest"),
    "game importance": both("imp_playoff", "imp_first", "playoff_odds"),
    "news tone": both("news_tone"),
}
# Measured and found not to help on 2019-2026 (see README), so shown but not used
DROPPED = ("travel and rest", "news tone")
ALWAYS = ["home", "neutral", "div_game", "playoff"]


def columns(drop=(), market=False):
    return ALWAYS + [c for k, v in FACTORS.items() if k not in drop for c in v] + (MARKET if market else [])


def _ridge(alpha):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def walk(f, target, cols, alpha=1500, first=2019, start=2014, halflife=6):
    """Predict each season from the ones before it; recent seasons count more."""
    out = pd.Series(np.nan, f.index)
    ok = f[target].notna() & f[cols].notna().all(axis=1)
    for y in range(first, f.season.max() + 1):
        tr, te = ok & f.season.between(start, y - 1), (f.season == y) & f[cols].notna().all(axis=1)
        m = _ridge(alpha)
        m.fit(f.loc[tr, cols], f.loc[tr, target], ridge__sample_weight=.5 ** ((y - f.season[tr]) / halflife))
        out[te] = m.predict(f.loc[te, cols])
    return out


def explain(f, year, cols=None, alpha=1500, start=2014, halflife=6):
    """Points each factor is worth to each team this season, against an average team in an average spot (ridge is a plain sum)."""
    cols = cols or columns(DROPPED)
    tr = f.season.between(start, year - 1) & f.points.notna()
    m = _ridge(alpha).fit(f.loc[tr, cols], f.loc[tr, "points"], ridge__sample_weight=.5 ** ((year - f.season[tr]) / halflife))
    now = f[f.season == year]
    part = pd.DataFrame(m[0].transform(now[cols]) * m[1].coef_, now.index, cols)
    out = pd.DataFrame({k: part[[c for c in v if c in part]].sum(axis=1) for k, v in FACTORS.items() if k not in DROPPED})
    out["home field"] = part[ALWAYS].sum(axis=1)
    return pd.concat([now[["game_id", "team", "is_home_side"]], out], axis=1)


SIGMA = 13.0  # how far final margins spread around a good forecast, in points


def win_prob(margin, sigma=SIGMA):
    return norm.cdf(margin / sigma)
