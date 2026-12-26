"""Player stat lines: projected against real, whether the miss was inside the player's range, and what it came from."""
import numpy as np
import pandas as pd

from matchup.project import KEEP, SHOW

MAIN = {"QB": "passing_yards", "RB": "rushing_yards", "WR": "receiving_yards", "TE": "receiving_yards", "K": "fg_made"}  # defenders: tackles
WORK = {"passing_yards": "attempts", "rushing_yards": "carries", "receiving_yards": "targets"}
ORDER = {"WR": "p_targets", "TE": "p_targets", "RB": "p_carries"}


def n_of(k, unit):
    return f"1 {unit[:-2] if unit != 'targets' else 'target'}" if round(k) == 1 else f"{k:.0f} {unit}"


def ranges(players, y, back=6, bins=12):
    """Add low and high to every projected stat: where 8 in 10 past results landed for players projected about the same at that position."""
    old, now = players[(players.season < y) & (players.season >= y - back) & players.snap.notna()], players[players.season == y].copy()
    for s in sorted({s for v in SHOW.values() for s in v if f"p_{s}" in players}):
        now[f"low_{s}"], now[f"high_{s}"] = np.nan, np.nan
        for pos in [p for p, v in SHOW.items() if s in v]:
            o = old[(old.pos == pos) & old[f"p_{s}"].notna()]
            i = now.index[(now.pos == pos) & now[f"p_{s}"].notna()]
            if len(o) < 200 or not len(i):
                continue
            o = o.assign(y=o[s].fillna(0), b=pd.qcut(o[f"p_{s}"], bins, labels=False, duplicates="drop"))
            g = o.groupby("b")
            at, lo, hi = g[f"p_{s}"].mean(), g.y.quantile(.1), g.y.quantile(.9)
            p = now.loc[i, f"p_{s}"]
            now.loc[i, f"low_{s}"] = np.interp(p, at, lo).round(1)
            # past the last bin the high end keeps growing with the projection
            now.loc[i, f"high_{s}"] = (np.interp(p, at, hi) * np.maximum(1, p / at.iloc[-1])).round(1)
    return now


def shown(d):
    """The same players the projections show for each team."""
    d = d[(d.exp_snap > .1) & (d.pos.ne("QB") | d.qb1.eq(1))].copy()
    d["_o"] = d.exp_snap
    for p, c in ORDER.items():
        d.loc[d.pos == p, "_o"] = d.loc[d.pos == p, c]
    d["_r"] = d.groupby(["game_id", "team", "pos"])._o.rank(ascending=False, method="first")
    return d[d._r <= d.pos.map(KEEP)].drop(columns=["_o", "_r"])


def split(p_yards, p_work, p_team, yards, work, team):
    """Split a miss in yards into the team's volume, the player's share of it and yards per try. The three add up to the miss."""
    rate, share = p_yards / p_work, p_work / p_team
    by_team = (team - p_team) * share * rate
    by_share = (work - team * share) * rate
    return dict(team=by_team, share=by_share, rate=yards - p_yards - by_team - by_share)


def reason(r, away, script):
    """Why a player landed outside his range: (reason, note). `away` is his row in the lineup table, if any; `script` his team's plays and lead."""
    main = MAIN.get(r.pos, "tackles")
    p, a = getattr(r, f"p_{main}"), getattr(r, main)
    a = 0 if pd.isna(a) else a
    if getattr(r, f"low_{main}") <= a <= getattr(r, f"high_{main}") or pd.isna(getattr(r, f"low_{main}")):
        return None, None
    if not r.snap > 0 and a > 0:
        return "variance", "His snap count is missing, so the cause can't be checked."
    if not r.snap > 0 and r.played == 1:
        return "playing time", "The snap counts give him no plays on offense or defense."
    if not r.snap > 0:
        q = isinstance(r.report_status, str) and r.report_status
        return "did not play", f"Never played. {'He was listed as ' + q.lower() + '.' if q else 'He was not on the injury report as doubtful or out.'}"
    if away is not None and away.kind in ("left", "left_likely") and a < p:
        when = f" in quarter {int(away.qtr)}" if pd.notna(away.qtr) and away.qtr <= 4 else ""
        sure = "Hurt" if away.kind == "left" else "Probably hurt (he missed time soon after)"
        return "injury", f"{sure}{when}. Played {r.snap:.0%} of the snaps, not the {r.exp_snap:.0%} we expected."
    if main not in WORK:
        return ("playing time", f"Played {r.snap:.0%} of the snaps against {r.exp_snap:.0%} expected.") if (r.snap - r.exp_snap) * (a - p) > 0 and abs(r.snap - r.exp_snap) >= .2 else ("variance", "Nothing in the data explains it beyond chance.")
    work, unit = WORK[main], {"attempts": "passes", "carries": "rushes", "targets": "targets"}[WORK[main]]
    pw, w = getattr(r, f"p_{work}"), getattr(r, work)
    w = 0 if pd.isna(w) else w
    if not (pw > 0 and r.team_work_p > 0):
        return "variance", "Nothing in the data explains it beyond chance."
    x = split(p, pw, r.team_work_p, a, w, r.team_work)
    s = 1 if a > p else -1
    top = max(x, key=lambda k: x[k] * s)
    if top == "rate":
        long = f"{a / w:.1f} yards each against {p / pw:.1f} projected" if w else "no work at all"
        return "yards per try", f"{n_of(w, unit)}, close to the {pw:.1f} projected, but {long}. Yards per try barely carry over from game to game." if abs(w - pw) <= .25 * pw else f"{n_of(w, unit)} against {pw:.1f} projected, and {long}. Yards per try barely carry over from game to game."
    if top == "share":
        snaps = f" He played {r.snap:.0%} of the snaps against {r.exp_snap:.0%} expected." if abs(r.snap - r.exp_snap) >= .15 else ""
        return "role", f"{n_of(w, unit)} against {pw:.1f} projected, a {'bigger' if w > pw else 'smaller'} part of the offense than we expected.{snaps}"
    more = r.team_work > r.team_work_p
    trailing, leading = script.lead <= -4, script.lead >= 4
    if (work == "carries" and ((more and leading) or (not more and trailing))) or (work != "carries" and ((more and trailing) or (not more and leading))):
        return "game script", f"His team was {'behind' if trailing else 'ahead'} by {abs(script.lead):.0f} on average, so it {'ran' if work == 'carries' else 'passed'} {r.team_work:.0f} times against {r.team_work_p:.0f} projected."
    return "team volume", f"His team {'ran' if work == 'carries' else 'passed'} {r.team_work:.0f} times against {r.team_work_p:.0f} projected."
