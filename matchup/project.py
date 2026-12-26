"""Write projections for one week as JSON:  python -m matchup.project --season 2026 --week 16 --out week.json"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, pipeline, players, ranges, teams
from .features import DEF, OFF

SHOW = {"QB": ["completions", "attempts", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered", "carries", "rushing_yards", "rushing_tds",
               "passing_air_yards", "passing_first_downs", "rushing_first_downs"],
        "RB": ["carries", "rushing_yards", "rushing_tds", "targets", "receptions", "receiving_yards", "receiving_tds",
               "car_share", "tgt_share", "rushing_first_downs", "receiving_first_downs"],
        **{p: ["targets", "receptions", "receiving_yards", "receiving_tds", "tgt_share", "receiving_air_yards", "receiving_first_downs"] for p in ("WR", "TE")},
        "K": ["fg_made", "pat_made", "fg_att"],
        **{p: ["tackles", "def_sacks", "def_tackles_for_loss", "def_pass_defended", "def_interceptions", "def_qb_hits"] for p in DEF}}
DIGITS = {"tgt_share": 3, "car_share": 3, "pass_rate": 3, "third_down_rate": 3,
          **dict.fromkeys(["passing_tds", "rushing_tds", "receiving_tds", "def_sacks", "def_tackles_for_loss", "def_pass_defended", "def_interceptions", "def_qb_hits", "passing_interceptions"], 2)}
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


def reserve(w, season, week):
    """Players on a reserve list that week, by team, best first. They are not in the projections at all."""
    r = data.read_seasons("roster_weekly", [season])
    r = r[(r.week == week) & r.status.isin(["RES", "EXE", "SUS"])].rename(columns={"gsis_id": "player_id"})
    r["team"], r["pos"] = data.fix_team(r.team), data.pos_of(r.player_id, r.position)
    now = w.weekly[(w.weekly.season == season) & (w.weekly.week <= week)].sort_values("week").drop_duplicates("player_id", keep="last")
    r = r.merge(now[["player_id", "rating"]], on="player_id").dropna(subset=["rating", "pos"]).sort_values("rating", ascending=False)
    r["report_status"] = np.where(r.status_description_abbr.isin(["R01", "R48"]), "Injured reserve", "Reserve list")
    return r.assign(report_primary_injury="")


# What a site can show of each defense: the stats that matter most for each position facing it
ALLOWS = {"QB": ["passing_yards", "passing_tds"], "RB": ["rushing_yards", "rushing_tds", "receiving_yards"],
          "WR": ["receptions", "receiving_yards", "receiving_tds"], "TE": ["receptions", "receiving_yards", "receiving_tds"]}


def defense_allows(panel, season, week):
    """{(game_id, defense): {pos: {stat: x}}}. x is what that defense lately gave up per game to the position, above (+) or below (-) what
    those players usually get, from earlier games only. It is the same number the player model reads."""
    out = {}
    for stat in dict.fromkeys(s for v in ALLOWS.values() for s in v):
        d = panel[players.usable(panel, stat)]
        a = d[["game_id", "opp", "pos", "season", "week"]].assign(x=players.allowed(d, stat).allow_f)
        for r in a[(a.season == season) & (a.week == week) & a.x.notna()].drop_duplicates(["game_id", "opp", "pos"]).itertuples():
            if stat in ALLOWS.get(r.pos, []):
                out.setdefault((r.game_id, r.opp), {}).setdefault(r.pos, {})[stat] = _n(r.x, 2 if stat.endswith("tds") else 1)
    return out


def check_starters(t, table):
    """Every team needs exactly one quarterback. Say so when it is not the schedule's listed one, who must then be on a reserve list."""
    for r in t[t.points.isna()].itertuples():
        q = table[(table.game_id == r.game_id) & (table.team == r.team) & (table.qb1 == 1)].player_id.tolist()
        if len(q) != 1:
            raise SystemExit(f"{r.game_id}: {r.team} has {len(q)} starting quarterbacks")
        if q[0] != r.actual_qb:
            print(f"{r.game_id}: {r.team} uses {q[0]}, the schedule lists {r.actual_qb}")


def keep_started(new, old, now):
    """Games that kicked off keep the projection saved before, so a rerun can never change what gets scored."""
    done = {g["id"]: {"made": old["made"], **g} for g in old["games"] if pd.Timestamp(g["kickoff"]) <= now}
    return [done.get(g["id"], g) for g in new]


def week_json(w, season, week, table=None):
    table = player_table(w, season) if table is None else table
    t = w.teams[(w.teams.season == season) & (w.teams.week == week)]
    if not ((w.panel.season == season) & (w.panel.week == week)).any():
        raise SystemExit(f"nflverse has no {season} week {week} rosters yet; they come out early that week. Try again with --refresh")
    check_starters(t, table)
    away = reserve(w, season, week)
    made = pd.Timestamp.now(tz="UTC").isoformat()
    why = teams.explain(w.teams, season).set_index(["game_id", "team"])
    names = data.id_map().set_index("gsis_id").display_name
    club = data.read("teams_colors_logos").drop_duplicates("team_abbr").set_index("team_abbr")
    path = trend(w.weekly, season, week)
    rank = _unit_ranks(w.teams, season, week)
    allows = defense_allows(w.panel, season, week)
    likely = ranges.saved()
    out = []
    for gid, two in t.groupby("game_id", sort=False):
        g = w.games[w.games.game_id == gid].iloc[0]
        gd = dict(id=gid, made=made, kickoff=g.kickoff.isoformat(), stadium=g.stadium, div=int(g.div_game), started=bool(g.kickoff < pd.Timestamp.now(tz="America/New_York").tz_localize(None)))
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
                stats={s: _n(getattr(r, f"p_{s}"), 3 if s.endswith("rate") else 1) for s in teams.STATS[1:]},
                range=ranges.team_fields(likely, {s: getattr(r, f"p_{s}") for s in teams.STATS}),
                why={k: _n(y[k] - o[k], 2) for k in why.columns if k != "is_home_side"},
                units=rank.loc[r.team].astype(int).to_dict(),
                opp_allows=allows.get((gid, r.opp), {}),  # what the defense this side faces gives up to each position
                situation=dict(miles=round(r.miles), rest=int(r.rest), playoff_odds=_n(r.playoff_odds, 2), imp_playoff=_n(r.imp_playoff, 2), imp_first=_n(r.imp_first, 2),
                               pass_lean=_n(r.coach_pass_lean * 100), go=_n(r.coach_go * 100, 0), tempo=_n(r.coach_tempo), streak=_n(r.streak),
                               news_tone=_n(r.news_tone) if w.news is not None else None),
                out=_hurt(pd.concat([d[d.hurt == 3], away[away.team == r.team]]), names), in_doubt=_hurt(d[d.hurt.isin([1, 2])], names))
            sq = {}
            for p, n in KEEP.items():
                dp = d[(d.pos == p) & (d.exp_snap > .1)]
                dp = dp[dp.qb1 == 1] if p == "QB" else dp
                dp = dp.sort_values("exp_snap" if p not in ("WR", "RB", "TE") else {"WR": "targets", "TE": "targets", "RB": "carries"}[p], ascending=False).head(n)
                sq[p] = [dict(id=q.player_id, name=names.get(q.player_id, "?"), pos=p, rating=_n(q.rating, 0), path=path.get(q.player_id, []), snap=_n(q.exp_snap, 2),
                              status=q.report_status if isinstance(q.report_status, str) else "",
                              **{s: _n(getattr(q, s), DIGITS.get(s, 1)) for s in SHOW.get(p, [])},
                              **ranges.player_fields(likely, p, q.hurt, {s: getattr(q, s) for s in SHOW.get(p, [])})) for q in dp.itertuples()]
            gd[side]["players"] = roster[side] = sq
        home = two[two.is_home_side == 1].iloc[0]
        gd["range"] = ranges.game_fields(likely, home.p_points, home.opp_p_points)
        gd["faces"] = [dict(off=a, **f) for a, b in (("home", "away"), ("away", "home")) for f in _faces(roster[a], roster[b])]
        out.append(gd)
    return out


def _hurt(d, names):
    return [dict(id=p.player_id, name=names.get(p.player_id), pos=p.pos, status=p.report_status if isinstance(p.report_status, str) else "Inactive",
                 why=p.report_primary_injury if isinstance(p.report_primary_injury, str) else "", rating=_n(p.rating, 0))
            for p in d[d.rating.notna()].sort_values("rating", ascending=False).itertuples()]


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
    games, out = week_json(w, a.season, a.week), Path(a.out)
    if out.exists():
        old = json.loads(out.read_text("utf8"))
        if (old["season"], old["week"]) == (a.season, a.week):
            games = keep_started(games, old, pd.Timestamp.now(tz="America/New_York").tz_localize(None))
    out.write_text(json.dumps(dict(season=a.season, week=a.week, made=pd.Timestamp.now(tz="UTC").isoformat(), games=games), ensure_ascii=False, default=str), "utf8")


if __name__ == "__main__":
    main()
