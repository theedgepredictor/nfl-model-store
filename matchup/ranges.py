"""How far off a projection can be: 80% ranges, the chance of at least one, and how likely a player is to bust or boom.

All of it is read off past projections of about the same size at the same position, and what then happened. `fit` turns walk-forward
projections from earlier seasons into a small table; the `*_fields` functions read this week's projections off it. Fit it again whenever the
projections change, on seasons before the one being projected.
"""
import json

import numpy as np
import pandas as pd

from . import data
from .features import DEF
from .players import STATS

SMALL = ["passing_tds", "passing_interceptions", "sacks_suffered", "rushing_tds", "receiving_tds", "def_sacks", "def_pass_defended",
         "def_interceptions", "def_tackles_for_loss", "def_qb_hits", "fg_made", "fg_att", "pat_made"]  # get a chance of at least one, not a range
SIGNED = ["passing_air_yards", "receiving_air_yards"]  # passes behind the line make these truly negative
FLAT = ["passing_interceptions"]  # the projection says nothing here: it scored worse than the plain rate for all starters
TABLE = data.HERE / "range_table.json"  # fitted on 2015-2025, so ranges on a rerun of an earlier season have seen its results
MAIN = {"QB": "passing_yards", "RB": "scrimmage_yards", "WR": "receiving_yards", "TE": "receiving_yards", **dict.fromkeys(DEF, "tackles")}
LEVELS = ["steady", "typical", "volatile"]
ENOUGH = 300  # past rows needed before players on the injury report get a curve of their own
# Team counts too small for "projection plus or minus": the fewest whole numbers that held 80%. Rushing yards spread more when more are expected.
TEAM_SMALL = ["passing_tds", "passing_interceptions", "sacks_suffered", "rushing_tds", "turnovers", "red_zone_trips", "red_zone_tds"]
TEAM_SIZED = TEAM_SMALL + ["rushing_yards"]


def _edges(y, whole=False, signed=False):
    """80% of these results. When a tenth or more were zero the range starts at zero, so the 20% left out is all on top."""
    lo = np.quantile(y, .1, method="inverted_cdf" if whole else "linear")
    if whole:  # the fewest whole numbers from there up that hold 80%
        up = np.sort(y[y >= lo])
        return lo, up[min(int(np.ceil(.8 * len(y))), len(up)) - 1]
    if lo > 0 or (signed and lo < 0):
        return lo, np.quantile(y, .9)
    return 0., np.quantile(y, min(.8 + (y < 0).mean(), 1))


def curve(p, y, what, share=.08, least=150):
    """`what` of the results of past projections nearest in size, at up to 40 sizes: [sizes, values, ...]."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)  # the first seasons have no projection
    p, y = p[ok], y[ok]
    o = np.argsort(p, kind="stable")
    p, y = p[o], y[o]
    k = min(len(p), max(least, int(share * len(p))))
    at = np.unique(np.linspace(0, len(p) - k, 40).astype(int))
    v = np.array([what(y[i:i + k]) for i in at], float).reshape(len(at), -1)
    return [[round(float(p[i:i + k].mean()), 4) for i in at]] + v.T.round(4).tolist()


def read(c, p, whole=False):
    """Values of a curve at new projections, one column each. Whole numbers come from the nearest size, the rest from between sizes."""
    p, at, v = np.atleast_1d(np.asarray(p, float)), np.array(c[0]), np.array(c[1:])
    return v.T[np.abs(p[:, None] - at).argmin(1)] if whole else np.column_stack([np.interp(p, at, x) for x in v])


def main_stat(b):
    """Headline stat and its projection for each player, as `main` and `p_main`. Rows without one are dropped."""
    b = b.assign(scrimmage_yards=b.rushing_yards.fillna(0) + b.receiving_yards.fillna(0), p_scrimmage_yards=b.p_rushing_yards + b.p_receiving_yards)
    d = pd.concat([g.assign(main=g[MAIN[pos]].fillna(0), p_main=g[f"p_{MAIN[pos]}"]) for pos, g in b.groupby("pos") if pos in MAIN])
    return d[d.p_main.notna()]


def fit(b, t):
    """The table, from played games only.

    b: one row per player and game with pos, hurt, each stat (blank if he sat out, which counts as zero) and p_<stat>, its walk-forward projection.
    t: one row per team and game with each team stat and p_<stat>; `total` and `margin` are added here from points and opp_points.
    """
    out = {"range": {}, "any": {}, "swing": {}, "team": {}}
    for s in STATS:
        for pos, q in b[b[f"p_{s}"].notna()].groupby("pos"):
            p, y = q[f"p_{s}"], q[s].fillna(0)
            if s in SMALL:
                c = curve(p, y >= 1, np.mean, share=1 if s in FLAT else .08)
                out["any"].setdefault(s, {})[pos] = [c[0], np.maximum.accumulate(c[1]).tolist()]  # more projected never means less likely
                continue
            what = lambda y: _edges(y, STATS[s][1] == "count", s in SIGNED)
            hurt = q.hurt > 0
            out["range"].setdefault(s, {})[pos] = [curve(p[i], y[i], what) if i.sum() >= ENOUGH else curve(p, y, what) for i in (~hurt, hurt)]
    d = main_stat(b)
    odds = []
    for pos, q in d.groupby("pos"):
        c = curve(q.p_main, q.main < .5 * q.p_main, np.mean), curve(q.p_main, q.main > 1.5 * q.p_main, np.mean)
        out["swing"][pos] = [c[0][0], c[0][1], c[1][1]]
        odds.append(read(out["swing"][pos], q.p_main).sum(1))
    out["levels"] = np.quantile(np.concatenate(odds), [1 / 3, 2 / 3]).round(4).tolist()
    t = t.assign(total=t.points + t.opp_points, margin=t.points - t.opp_points, p_total=t.p_points + t.p_opp_points, p_margin=t.p_points - t.p_opp_points)
    for s in [c[2:] for c in t if c.startswith("p_") and c != "p_opp_points" and c[2:] in t]:  # p_tackles has no team outcome
        q = t[[s, f"p_{s}"]].dropna()
        out["team"][s] = (curve(q[f"p_{s}"], q[s], lambda y: _edges(y, s in TEAM_SMALL), share=.25, least=300) if s in TEAM_SIZED
                          else np.quantile(q[s] - q[f"p_{s}"], [.1, .9]).round(4).tolist())  # else the same usual misses at every size
    return out


def saved():
    return json.loads(TABLE.read_text("utf8"))


def player_range(table, stat, pos, hurt, p):
    return read(table["range"][stat][pos][int(hurt > 0)], p, STATS[stat][1] == "count")


def chance(table, stat, pos, p):
    return read(table["any"][stat][pos], p)[:, 0]


def swing(table, pos, p):
    """Chance to bust (under half his projection), chance to boom (over one and a half times it), and 0-2 for steady to volatile."""
    v = read(table["swing"][pos], p)
    return v[:, 0], v[:, 1], np.searchsorted(table["levels"], v.sum(1))


def team_range(table, stat, p):
    """One team stat, the game total, or the margin from the side `p` is written for."""
    c, p = table["team"][stat], np.atleast_1d(np.asarray(p, float))
    if stat in TEAM_SIZED:
        return read(c, p, stat in TEAM_SMALL)
    v = np.column_stack([p + c[0], p + c[1]])
    v = v if stat == "margin" else v.clip(min=0)
    return v if stat.endswith("rate") else v.round()


def player_fields(table, pos, hurt, proj):
    """`range`, `any` and `swing` for one player. proj: {stat: projection} for the stats the page shows (and what `swing` needs)."""
    proj = {s: v for s, v in proj.items() if pd.notna(v)}
    out = dict(range={}, any={})
    for s, v in proj.items():
        if pos in table["range"].get(s, {}):
            lo, hi = player_range(table, s, pos, hurt, v)[0].tolist()
            if hi > 0:  # 0 to 0 says nothing: he usually gets none
                out["range"][s] = [round(lo, 1), round(hi, 1)] if hi > 1 or STATS[s][1] == "count" else [round(lo, 3), round(hi, 3)]
        elif pos in table["any"].get(s, {}):
            out["any"][s] = round(float(chance(table, s, pos, v)[0]), 2)
    m = MAIN.get(pos)
    p = proj.get("rushing_yards", 0) + proj.get("receiving_yards", 0) if m == "scrimmage_yards" else proj.get(m)
    if m and p is not None:
        bust, boom, level = swing(table, pos, p)
        out["swing"] = dict(stat=m, level=LEVELS[int(level[0])], boom=round(float(boom[0]), 2), bust=round(float(bust[0]), 2))
    return out


def team_fields(table, proj):
    """`range` for one team: {stat: projection} to {stat: [low, high]}."""
    return {s: team_range(table, s, v)[0].round(3).tolist() for s, v in proj.items() if s in table["team"] and pd.notna(v)}


def game_fields(table, home_points, away_points):
    """`range` for one game: the total, and the home side's margin."""
    return dict(total=team_range(table, "total", home_points + away_points)[0].tolist(), margin_home=team_range(table, "margin", home_points - away_points)[0].tolist())
