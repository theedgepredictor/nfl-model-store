"""Team strength, the only thing the simulator takes from a game model. To drop in a better model, write another `rate`.

A `rate` returns (rating, home_edge, known): points better than an average team by team, home field in points, and
{game_id: home margin} for the games of `week` the model can price itself. It may only read what was known by `week`.
"""
import numpy as np
import pandas as pd

from matchup import teams
from matchup.teams import _ridge  # matchup's own model, so the two cannot drift apart

HALFLIFE = 2  # games: one odd week (resting starters, a late injury) does not set a team's strength for the winter


def known_rows(f, season, week):
    """The season's rows up to `week`, without the ones nflverse has no rosters for yet (all teams look the same)."""
    f = f[(f.season == season) & (f.week <= week)]
    return f[f.groupby("week").unit_QB.transform("nunique") > 1]


def smooth(f, s, halflife):
    """Each team's recent weighted average of `s`, newest game counting most."""
    d = f.assign(s=s).sort_values("week")
    age = d.groupby("team").cumcount(ascending=False)
    d["w"] = .5 ** (age / halflife)
    d["ws"] = d.w * d.s
    g = d.groupby("team")[["ws", "w"]].sum()
    out = g.ws / g.w
    return (out - out.mean()).to_dict()


def rate_elo(world, season, week, halflife=HALFLIFE):
    """The same, from Elo alone: the yardstick the backtest has to beat."""
    f = world.teams[world.teams.season == season].sort_values("week")
    # `elo` is pre-game, so a team on a bye is read from its next game, which includes its latest result
    f = pd.concat([f[f.week >= week].drop_duplicates("team"), f.drop_duplicates("team", keep="last")]).drop_duplicates("team")
    s = f.set_index("team").elo * 100 / 25  # `elo` is (rating - 1500) / 100, and 25 rating points make one point
    return (s - s.mean()).to_dict(), 1.8, {}


def rate(world, season, week, halflife=HALFLIFE, alpha=1500, start=2014, decay=6):
    """The matchup win model. It is a plain weighted sum, so a margin splits exactly into home minus away plus home field."""
    f = world.teams
    cols = teams.columns(teams.DROPPED)
    train = f.season.between(start, season - 1) & f.points.notna()
    m = _ridge(alpha).fit(f.loc[train, cols], f.loc[train, "points"], ridge__sample_weight=.5 ** ((season - f.season[train]) / decay))
    coef = dict(zip(cols, m[-1].coef_ / m[0].scale_))
    own = [c for c in cols if not c.startswith("opp_") and f"opp_{c}" in coef]
    now = known_rows(f, season, week)
    part = pd.DataFrame({c: now[c] * (coef[c] - coef[f"opp_{c}"]) for c in own})
    # this week's games, exactly as the model has them
    this = now[now.week == week]
    total = part.sum(axis=1)[this.index] + coef["home"] * this.home
    home, away = this.is_home_side == 1, this.is_home_side == 0
    by_game = pd.Series(total[away].to_numpy(), this.game_id[away])
    known = {g: float(t - by_game[g]) for g, t in zip(this.game_id[home], total[home])}
    # later games: what a game means for the standings belongs to that one game, so it is left out of a team's strength
    lasting = part.drop(columns=[c for c in teams.FACTORS["game importance"] if c in part]).sum(axis=1)
    return smooth(now, lasting, halflife), float(coef["home"]), known
