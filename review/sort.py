"""Work out how far off each game was, what moved it, and whether anyone could have known.

Every weight and range is fitted on seasons before the one being reviewed.
"""
import numpy as np
import pandas as pd

from .facts import PARTS

CAUSES = {  # key: label, group, what it means
    "variance": ("Ordinary variance", "variance", "The result landed inside the range we gave. Football is this random, so there is nothing to fix."),
    "qb_left": ("Quarterback hurt during the game", "not_ours", "The starting quarterback was injured after kickoff."),
    "injuries": ("Other injuries during the game", "not_ours", "Regulars were injured after kickoff."),
    "turnovers": ("Turnovers", "not_ours", "Interceptions and lost fumbles swung more points than expected. They barely repeat from game to game."),
    "kicks": ("Kicks and returns", "not_ours", "Field goals, punts and returns swung more points than expected."),
    "late_downs": ("Third and fourth downs", "not_ours", "One team won far more of the few plays that decide drives."),
    "weather": ("Weather", "not_ours", "Wind, rain or snow with much less scoring than projected."),
    "extra_scores": ("Defensive scores or overtime", "not_ours", "Points came from returns or an extra period."),
    "wrong_starter": ("Wrong quarterback projected", "knowable", "We projected a quarterback who did not start. The starter is usually named before kickoff."),
    "scratches": ("Expected regulars who never played", "knowable", "Inactive lists come out 90 minutes before kickoff."),
    "line_knew": ("The betting line was much closer", "knowable", "The line was at least 3 points off ours and much closer to the result, so something public was missing from our number."),
    "outplayed": ("Outplayed, reason not found", "unexplained", "One team was better play after play and nothing in our data says why. These are the games to look for new measures in."),
    "scoring": ("Scoring rate, reason not found", "unexplained", "Teams scored far more or less per play than projected."),
}
SIDE = {**dict.fromkeys(["RB", "WR", "TE", "OL"], "off"), **dict.fromkeys(["ED", "DI", "LB", "CB", "S"], "def")}


def frame(teams, games):
    """One row per played game, home side first, with our margin and total and how far off they were."""
    cols = ["game_id", "team", "opp", "season", "week", "kickoff", "points", "opp_points", "margin", "own_points", "opp_own_points", "spread", "total_line",
            "actual_qb", "qb_id", "indoor", "temp", "wind", "rain", "snow"]
    h = teams[(teams.is_home_side == 1) & teams.points.notna()][cols]
    a = teams[teams.is_home_side == 0][["game_id", "actual_qb", "qb_id"]].rename(columns={"actual_qb": "away_qb", "qb_id": "away_qb_id"})
    if "p_plays" in teams:
        h = h.merge(teams.groupby("game_id").p_plays.sum(min_count=2).rename("proj_plays").reset_index(), on="game_id", how="left")
    d = h.merge(a, on="game_id").merge(games.drop(columns="season"), on="game_id")
    d["proj"], d["proj_total"] = d.own_points - d.opp_own_points, d.own_points + d.opp_own_points
    d["total"] = d.points + d.opp_points
    if "proj_plays" not in d:
        by = d.groupby("season").plays.mean().shift()  # the season before; the first one has none and is never reviewed
        d["proj_plays"] = d.season.map(by)
    return d.dropna(subset=["proj"]).sort_values(["kickoff", "game_id"]).reset_index(drop=True)


def lost_snaps(d, lineup):
    """Home minus away share of snaps lost, by kind. A quarterback we wrongly expected counts only if someone else started."""
    x = lineup.merge(d[["game_id", "team", "actual_qb", "away_qb"]].rename(columns={"team": "home"}), on="game_id")
    started = np.where(x.team == x.home, x.actual_qb, x.away_qb)
    qb = x.pos.eq("QB")
    x["what"] = np.select([qb & x.kind.str.startswith("left"), qb & (x.player_id != started), ~qb & x.kind.str.startswith("left"), ~qb & x.pos.ne("K")],
                          ["qb_left", "wrong_starter", "left_" + x.pos.map(SIDE).fillna(""), "out_" + x.pos.map(SIDE).fillna("")], "")
    x = x[x.what != ""]
    d["qb_lost"] = d.game_id.map(x[x.what == "qb_left"].groupby("game_id").lost.sum()).fillna(0)
    x["net"] = x.lost * np.where(x.team == x.home, 1, -1)
    names = ["qb_left", "wrong_starter", "left_off", "left_def", "out_off", "out_def"]
    n = x.groupby(["game_id", "what"]).net.sum().unstack(fill_value=0).reindex(columns=names, fill_value=0)
    return d[["game_id"]].join(n, on="game_id").set_index(d.index)[names].fillna(0), x


def _fit(x, y, ridge=0.):
    x = np.column_stack([np.ones(len(x)), x])
    return np.linalg.solve(x.T @ x + ridge * np.diag([0] + [1] * (x.shape[1] - 1)), x.T @ y)


def season_parts(d, net, y, back=8):
    """Add ranges, expected parts and what lost snaps were worth, learned on earlier seasons only."""
    old, now = d[(d.season < y) & (d.season >= y - back)], d[d.season == y].copy()
    miss = old.margin - old.proj
    now["margin_reach"] = miss.abs().quantile(.8)
    low, high = (old.total - old.proj_total).quantile([.1, .9])
    now["total_low"], now["total_high"] = (now.proj_total + low).round(1), (now.proj_total + high).round(1)
    for p in PARTS:
        b = _fit(old[["proj"]].to_numpy(), old[p].to_numpy())
        now[f"exp_{p}"] = b[0] + b[1] * now.proj
    now["exp_rest"] += now.proj - now[[f"exp_{p}" for p in PARTS]].sum(axis=1)
    w = _fit(net.loc[old.index].to_numpy(float), miss.to_numpy(), ridge=5.)[1:]  # shortcut: a light pull to zero, because some kinds happen a few dozen times
    w = np.minimum(w, 0)  # losing a regular never counts as a gain
    for c, k in zip(net.columns, w):
        now[f"pts_{c}"] = k * net.loc[now.index, c]
    now["freak_usual"], now["per_play"] = old.freak_tds.mean(), (old.total / old.plays).mean()
    return now, dict(zip(net.columns, w.round(2)))


def inside(r):
    """Judged on the rounded range the review shows, so the two never disagree."""
    return round(r.proj - r.margin_reach, 1) <= r.margin <= round(r.proj + r.margin_reach, 1)


def judge(r, lineup):
    """Every cause that moved this game's margin, and the one that best explains a miss outside the range."""
    miss = r.margin - r.proj
    s = 1 if miss > 0 else -1
    pts = {"qb_left": r.pts_qb_left, "injuries": r.pts_left_off + r.pts_left_def, "wrong_starter": r.pts_wrong_starter, "scratches": r.pts_out_off + r.pts_out_def,
           **{p: r[p] - r[f"exp_{p}"] for p in ("turnovers", "kicks", "late_downs")},
           "outplayed": sum(r[p] - r[f"exp_{p}"] for p in ("early_pass", "early_run"))}
    if pd.notna(r.spread):
        pts["line_knew"] = r.spread - r.proj
    out = [dict(cause=k, points=float(v), share=v * s / abs(miss) if miss else 0.) for k, v in pts.items() if abs(v) >= (3 if k == "line_knew" else 1)]
    size = {c["cause"]: c["share"] for c in out}
    line_closer = "line_knew" in size and abs(miss) - abs(r.margin - r.spread) >= 3
    for c in out:
        c["sure"] = "high" if c["share"] >= .6 else "medium" if c["share"] >= .35 else "low"
        if c["cause"] in ("qb_left", "wrong_starter"):  # that it happened is certain; what it was worth is not
            c["sure"] = "high" if c["share"] >= .35 else "medium"
        if c["cause"] in ("line_knew", "injuries", "scratches", "outplayed"):
            c["sure"] = "medium" if c["share"] >= .35 else "low"
    out = [c for c in out if c["cause"] != "line_knew" or line_closer]
    if not inside(r):
        pick = next((k for k in ("wrong_starter", "qb_left") if size.get(k, 0) >= .2), None)
        if not pick:
            top = max((k for k in ("turnovers", "kicks", "late_downs", "injuries", "scratches") if size.get(k, 0) >= .4), key=size.get, default=None)
            pick = top or ("line_knew" if line_closer and size["line_knew"] >= .2 else "outplayed")
        sure = next((c["sure"] for c in out if c["cause"] == pick), "low")
    elif not r.total_low <= r.total <= r.total_high:
        pick, sure = judge_total(r)
    else:
        pick, sure = "variance", "high"
    return sorted(out, key=lambda c: -abs(c["points"])), pick, sure


def total_parts(r):
    """What moved the total: overtime, return scores, the number of plays, and points per play for the rest. They add up to the miss."""
    out = {"overtime": r.ot_points, "returns": 7 * (r.freak_tds - r.freak_usual), "pace": (r.plays - r.proj_plays) * r.per_play}
    return {**out, "rate": r.total - r.proj_total - sum(out.values())}


def judge_total(r):
    miss, part = r.total - r.proj_total, total_parts(r)
    if (part["overtime"] + part["returns"]) / miss >= .4:
        return "extra_scores", "high"
    if miss < 0 and not r.indoor and (r.wind >= 15 or r.rain or r.snow):
        return "weather", "low"  # one low-scoring wet game proves little, and the forecast was already in our number
    if miss < 0 and r.qb_lost >= .3:
        return "qb_left", "low"
    return "scoring", "low"
