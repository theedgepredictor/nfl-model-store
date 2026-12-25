"""Write projections for one week as JSON:  python -m matchup.project --season 2026 --week 16 --out week.json"""
import argparse
import json

import numpy as np
import pandas as pd

from . import data, pipeline, players, teams
from .features import DEF, OFF

SHOW = {"QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered", "carries", "rushing_yards", "rushing_tds"],
        "RB": ["carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds"],
        "WR": ["targets", "receptions", "receiving_yards", "receiving_tds"], "TE": ["targets", "receptions", "receiving_yards", "receiving_tds"],
        "K": ["fg_made", "pat_made"], **{p: ["tackles", "def_sacks", "def_tackles_for_loss", "def_pass_defended", "def_interceptions"] for p in DEF}}
KEEP = {"QB": 1, "RB": 3, "WR": 5, "TE": 2, "OL": 5, "ED": 3, "DI": 3, "LB": 3, "CB": 3, "S": 3, "K": 1}
# Who lines up across from whom. shortcut: by position and expected snaps, because no free source says which corner covers which receiver
FACES = [("WR", 0, "CB", 0), ("WR", 1, "CB", 1), ("WR", 2, "CB", 2), ("TE", 0, "S", 0), ("RB", 0, "LB", 0), ("RB", 1, "LB", 1),
         ("OL", None, "ED", 0), ("OL", None, "ED", 1), ("OL", None, "DI", 0), ("QB", 0, "S", 1)]


def player_table(w, season, jobs=4):
    """Projected stat lines for every expected player in one season's games."""
    from joblib import Parallel, delayed
    fits = Parallel(jobs)(delayed(players.project)(w.panel, s, first=season, last=season) for s in players.STATS)
    d = w.panel[w.panel.season == season]
    return d[["game_id", "week", "team", "opp", "pos", "player_id", "exp_snap", "rating", "madden", "report_status", "report_primary_injury", "hurt", "qb1"]].join(
        pd.DataFrame(dict(zip(players.STATS, fits))))


def trend(weekly, season, week):
    """Rating now and its path over the last six weeks."""
    now = weekly[(weekly.season == season) & weekly.week.between(week - 6, week)].sort_values("week")
    return now.groupby("player_id").rating.apply(list)


def week_json(w, season, week, table=None):
    table = player_table(w, season) if table is None else table
    t = w.teams[(w.teams.season == season) & (w.teams.week == week)]
    why = teams.explain(w.teams, season).set_index(["game_id", "team"])
    names = data.id_map().set_index("gsis_id").display_name
    club = data.read("teams_colors_logos").drop_duplicates("team_abbr").set_index("team_abbr")
    path = trend(w.weekly, season, week)
    rank = _unit_ranks(w.teams, season, week)
    out = []
    for gid, two in t.groupby("game_id", sort=False):
        g = w.games[w.games.game_id == gid].iloc[0]
        gd = dict(id=gid, kickoff=g.kickoff.isoformat(), stadium=g.stadium, div=int(g.div_game), started=bool(g.kickoff < pd.Timestamp.now(tz="America/New_York").tz_localize(None)))
        x = two.iloc[0]
        gd["weather"] = dict(indoor=int(x.indoor), temp=round(x.temp), wind=round(x.wind), rain=int(x.rain), snow=int(x.snow))
        gd["spread_home"], gd["total"] = _n(g.spread_line), _n(g.total_line)
        roster = {}
        for r in two.itertuples():
            side = "home" if r.is_home_side else "away"
            d = table[(table.game_id == gid) & (table.team == r.team)]
            y = why.loc[(gid, r.team)]
            o = why.loc[(gid, r.opp)]
            m = r.own_points - r.opp_own_points
            lm = r.p_points - r.opp_p_points
            gd[side] = dict(
                code=r.team, name=club.team_name[r.team], nick=club.team_nick[r.team], color=club.team_color[r.team], color2=club.team_color2[r.team], coach=r.coach,
                own_points=_n(r.own_points), points=_n(r.p_points), own_win=_n(teams.win_prob(m), 3), win=_n(teams.win_prob(lm), 3),
                stats={s: _n(getattr(r, f"p_{s}")) for s in teams.STATS[1:]},
                why={k: _n(y[k] - o[k], 2) for k in why.columns if k != "is_home_side"},
                units=rank.loc[r.team].astype(int).to_dict(),
                situation=dict(miles=round(r.miles), rest=int(r.rest), playoff_odds=_n(r.playoff_odds, 2), imp_playoff=_n(r.imp_playoff, 2), imp_first=_n(r.imp_first, 2),
                               pass_lean=_n(r.coach_pass_lean * 100), go=_n(r.coach_go * 100, 0), tempo=_n(r.coach_tempo), streak=_n(r.streak),
                               news_tone=_n(r.news_tone) if w.news is not None else None),
                out=[dict(name=names.get(p.player_id), pos=p.pos, status=p.report_status, why=p.report_primary_injury if isinstance(p.report_primary_injury, str) else "", rating=_n(p.rating, 0))
                     for p in d[(d.hurt > 0) & (d.rating.notna())].sort_values(["hurt", "rating"], ascending=False).itertuples()])
            sq = {}
            for p, n in KEEP.items():
                dp = d[(d.pos == p) & (d.exp_snap > .1)]
                dp = dp[dp.qb1 == 1] if p == "QB" else dp
                dp = dp.sort_values("exp_snap" if p not in ("WR", "RB", "TE") else {"WR": "targets", "TE": "targets", "RB": "carries"}[p], ascending=False).head(n)
                sq[p] = [dict(name=names.get(q.player_id, "?"), pos=p, rating=_n(q.rating, 0), path=path.get(q.player_id, []), snap=_n(q.exp_snap, 2),
                              status=q.report_status if isinstance(q.report_status, str) else "",
                              **{s: _n(getattr(q, s), 2 if s.endswith(("tds", "sacks", "defended", "interceptions", "loss")) else 1) for s in SHOW.get(p, [])}) for q in dp.itertuples()]
            gd[side]["players"] = roster[side] = sq
        gd["faces"] = [dict(off=a, **f) for a, b in (("home", "away"), ("away", "home")) for f in _faces(roster[a], roster[b])]
        out.append(gd)
    return out


def _faces(off, de):
    rows = []
    for op, i, dp, j in FACES:
        if len(de[dp]) <= j or (i is not None and len(off[op]) <= i):
            continue
        rows.append(dict(o=[op, i], d=[dp, j]))
    return rows


def _unit_ranks(f, season, week):
    """Each unit's place in the league (1 is best) by the skill of who should play this week."""
    now = f[(f.season == season) & (f.week <= week)].sort_values("week").drop_duplicates("team", keep="last").set_index("team")
    return pd.DataFrame({p: now[f"unit_{p}"].rank(ascending=False, method="first") for p in OFF + DEF})


def _n(v, d=1):
    return None if v is None or pd.isna(v) else round(float(v), d)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--season", type=int, required=True)
    a.add_argument("--week", type=int, required=True)
    a.add_argument("--out", default="week.json")
    a.add_argument("--inactives", action="store_true", help="use the inactive lists from 90 minutes before kickoff")
    a.add_argument("--refresh", action="store_true", help="download the schedule and this season's files again")
    a = a.parse_args()
    data.download(a.season, refresh_current=a.refresh)
    w = pipeline.build(a.season, a.inactives)
    with open(a.out, "w", encoding="utf8") as f:
        json.dump(dict(season=a.season, week=a.week, made=pd.Timestamp.now(tz="UTC").isoformat(), games=week_json(w, a.season, a.week)), f, ensure_ascii=False, default=str)


if __name__ == "__main__":
    main()
