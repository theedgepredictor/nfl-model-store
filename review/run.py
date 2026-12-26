"""Write the reviews:  python -m review.run --season 2026 [--weeks 14 15]"""
import argparse
import json

import numpy as np
import pandas as pd

from matchup import data, teams
from matchup.project import SHOW

from . import lines, sort, tables
from .facts import PARTS, has_snaps
from .words import evidence, writeup

OUT = tables.ROOT / "data" / "game_reviews"
SURE = {"high": 0, "medium": 1, "low": 2}


def n(v, d=1):
    return None if v is None or pd.isna(v) else round(float(v), d)


def with_saved(tm, pl, saved):
    """Put the numbers saved before kickoff in place of the rebuilt ones, for the games that have them."""
    tm, pl = tm.copy(), pl.copy()
    k = tm.game_id.isin(saved)
    for i, r in tm[k].iterrows():
        g = saved[r.game_id]
        me, them = ("home", "away") if r.is_home_side else ("away", "home")
        tm.loc[i, ["own_points", "opp_own_points"]] = g[me]["own_points"], g[them]["own_points"]
        for s, v in g[me]["stats"].items():
            tm.loc[i, f"p_{s}"] = v
        for s, v in g["weather"].items():
            tm.loc[i, s] = v
    row = {(r.game_id, r.player_id): i for i, r in pl[pl.game_id.isin(saved)][["game_id", "player_id"]].iterrows()}
    for gid, g in saved.items():
        for q in (q for side in ("home", "away") for group in g[side]["players"].values() for q in group if "id" in q):
            i = row.get((gid, q["id"]))
            if i is not None:
                pl.loc[i, [f"p_{s}" for s in SHOW.get(q["pos"], [])]] = [q.get(s) for s in SHOW.get(q["pos"], [])]
                pl.loc[i, "exp_snap"] = q["snap"]
                if q["pos"] == "QB":
                    pl.loc[i, "qb1"] = 1
    known = {k for k in row if k[1] in {q["id"] for side in ("home", "away") for group in saved[k[0]][side]["players"].values() for q in group if "id" in q}}
    # a player the saved file does not show has only a rebuilt number, so he is left out of that game
    return tm, pl[[g not in saved or (g, p) in known for g, p in zip(pl.game_id, pl.player_id)]]


def game(r, two, squad, away, script, saved, names):
    causes, pick, sure = sort.judge(r, away)
    miss, total = r.margin - r.proj, r.total - r.proj_total
    in_m, in_t = sort.inside(r), r.total_low <= r.total <= r.total_high
    label, group, _ = sort.CAUSES[pick]
    g = dict(id=r.game_id, kickoff=r.kickoff.isoformat(), home=r.team, away=r.opp, source="saved" if saved else "rebuilt", made=saved["made"] if saved else None,
             projected=dict(home=n(r.own_points), away=n(r.opp_own_points), margin=n(r.proj), total=n(r.proj_total), home_win=n(teams.win_prob(r.proj), 3)),
             actual=dict(home=int(r.points), away=int(r.opp_points), margin=int(r.margin), total=int(r.total)),
             line=None if pd.isna(r.spread) or pd.isna(r.total_line) else dict(home=n((r.total_line + r.spread) / 2), away=n((r.total_line - r.spread) / 2), margin=n(r.spread), total=n(r.total_line)),
             miss=dict(margin=n(miss), total=n(total), winner_right=None if r.margin == 0 else bool((r.proj > 0) == (r.margin > 0)),
                       margin_range=[n(r.proj - r.margin_reach), n(r.proj + r.margin_reach)], total_range=[n(r.total_low), n(r.total_high)],
                       margin_in_range=bool(in_m), total_in_range=bool(in_t)))
    who = [dict(id=x.player_id, name=names.get(x.player_id, "?"), team=x.team, pos=x.pos, kind=x.kind, quarter=n(x.qtr, 0), snaps_expected=n(x.exp_snap, 2), snaps=n(x.snap, 2))
           for x in away.sort_values("lost", ascending=False).itertuples()]
    g["causes"] = [dict(cause=c["cause"], label=sort.CAUSES[c["cause"]][0], group=sort.CAUSES[c["cause"]][1], points=n(abs(c["points"])), helped=r.team if c["points"] > 0 else r.opp,
                        sure=c["sure"], evidence=evidence(c["cause"], r, who)) for c in causes]
    g["points_from"] = [dict(part=p, label=t, points=n(r[p]), expected=n(r[f"exp_{p}"])) for p, t in PARTS.items()]
    g["lineup"] = who
    side = {"home": two[two.is_home_side == 1].iloc[0], "away": two[two.is_home_side == 0].iloc[0]}
    g["team_stats"] = {k: {s: dict(p=n(x[f"p_{s}"]), a=n(x[s])) for s in teams.STATS[1:]} for k, x in side.items()}
    g["players"] = []
    lost = {x.player_id: x for x in away.itertuples()}
    for q in squad.itertuples():
        why, note = lines.reason(q, lost.get(q.player_id), script.loc[q.team])
        stats = {}
        for s in SHOW[q.pos]:
            p, a, lo, hi = getattr(q, f"p_{s}"), getattr(q, s), getattr(q, f"low_{s}"), getattr(q, f"high_{s}")
            a = 0 if pd.isna(a) else a
            stats[s] = dict(p=n(p, 2 if p < 3 else 1), a=n(a), low=n(lo), high=n(hi), in_range=None if pd.isna(lo) else bool(lo <= a <= hi))
        g["players"].append(dict(id=q.player_id, name=names.get(q.player_id, "?"), team=q.team, pos=q.pos, main=lines.MAIN.get(q.pos, "tackles"), stats=stats, reason=why, note=note))
    g["verdict"] = dict(cause=pick, label=label, group=group, sure=sure)
    g["verdict"]["headline"], g["writeup"] = writeup(g, r, sort.total_parts(r))
    return g


def review(y, tm, pl, facts):
    """Every played game of one season."""
    pl = pl[pl.season.ne(y) | has_snaps(pl)]
    saved = {k: g for k, g in tables.saved_games().items() if k in set(pl.game_id)}
    tm, pl = with_saved(tm, pl, saved)
    gm, script, away = facts
    d = sort.frame(tm, gm)
    d = d[d.season.lt(y) | d.game_id.isin(pl.game_id)].reset_index(drop=True)  # wait for snap counts
    net, away = sort.lost_snaps(d, away)
    now, _ = sort.season_parts(d, net, y)
    names = data.id_map().set_index("gsis_id").display_name
    sq = lines.shown(lines.ranges(pl, y))
    sq = sq[sq.game_id.isin(now.game_id) & sq.pos.isin(list(SHOW))]
    t = tm[tm.season == y].set_index(["game_id", "team"])
    k = pd.MultiIndex.from_frame(sq[["game_id", "team"]])
    runs = sq.pos.eq("RB").to_numpy()
    for c, pre in (("team_work_p", "p_"), ("team_work", "")):
        sq[c] = np.where(runs, t[f"{pre}carries"].reindex(k), t[f"{pre}attempts"].reindex(k))
    script = script.set_index(["game_id", "team"])
    by = {i: x for i, x in sq.groupby("game_id")}
    lost = {i: x for i, x in away.groupby("game_id")}
    two = {i: x for i, x in tm[tm.season == y].groupby("game_id")}
    return [(int(r.week), game(r, two[r.game_id], by[r.game_id], lost.get(r.game_id, away.iloc[:0]), script.loc[r.game_id], saved.get(r.game_id), names)) for _, r in now.iterrows()]


def summary(y, games):
    line = [g for g in games if g["line"]]
    right = [g["miss"]["winner_right"] for g in games if g["miss"]["winner_right"] is not None]
    lr = [(g["line"]["margin"] > 0) == (g["actual"]["margin"] > 0) for g in line if g["actual"]["margin"] and g["line"]["margin"]]
    count = pd.Series([g["verdict"]["cause"] for g in games]).value_counts()
    return dict(season=y, games=len(games), winner_right=n(np.mean(right), 3), margin_miss=n(np.mean([abs(g["miss"]["margin"]) for g in games]), 2),
                line_winner_right=n(np.mean(lr), 3), line_margin_miss=n(np.mean([abs(g["line"]["margin"] - g["actual"]["margin"]) for g in line]), 2),
                in_range=n(np.mean([g["miss"]["margin_in_range"] for g in games]), 3), saved_games=sum(g["source"] == "saved" for g in games), causes={k: int(v) for k, v in count.items()})


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--season", type=int, required=True)
    a.add_argument("--weeks", type=int, nargs="*", help="write only these weeks")
    a = a.parse_args()
    tm, pl = pd.read_parquet(tables.CACHE / "teams.parquet"), None
    stats = sorted({s for v in SHOW.values() for s in v})
    cols = ["game_id", "season", "week", "team", "player_id", "pos", "played", "snap", "exp_snap", "qb1", "report_status", "report_primary_injury"] + stats + [f"p_{s}" for s in stats]
    keep = [[("season", ">=", a.season - 6), ("season", "<=", a.season), ("exp_snap", ">", .08)]]
    saved = list(tables.saved_games())
    if saved:  # the file saved before kickoff decides who was expected, whatever the rebuilt share says
        keep.append([("season", "==", a.season), ("game_id", "in", saved)])
    pl = pd.read_parquet(tables.CACHE / "players.parquet", columns=cols, filters=keep)
    pl = pl[pl.pos.isin(list(SHOW))].reset_index(drop=True)
    done = review(a.season, tm, pl, tables.read_facts(range(tables.FIRST, a.season + 1)))
    OUT.mkdir(parents=True, exist_ok=True)
    made = pd.Timestamp.now(tz="UTC").isoformat()
    for old in [] if a.weeks else OUT.glob(f"{a.season}_*.json"):
        old.unlink()  # a week that no longer has a reviewable game must not keep an old file
    weeks = sorted({w for w, _ in done})
    for w in a.weeks or weeks:
        week = dict(season=a.season, week=w, made=made, games=[g for x, g in done if x == w])
        (OUT / f"{a.season}_{w}.json").write_text(json.dumps(week, ensure_ascii=False, allow_nan=False), "utf8")
    f = OUT / "index.json"
    old = json.loads(f.read_text("utf8"))["seasons"] if f.exists() else []
    rows = [s for s in old if s["season"] != a.season] + [{**summary(a.season, [g for _, g in done]), "weeks": weeks}]
    f.write_text(json.dumps(dict(made=made, seasons=sorted(rows, key=lambda s: -s["season"]), causes={k: dict(label=v[0], group=v[1], about=v[2]) for k, v in sort.CAUSES.items()}), ensure_ascii=False, indent=1), "utf8")


if __name__ == "__main__":
    main()
