"""Simulate the rest of a season and save it for the website:  python -m season.project --season 2026 --refresh"""
import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from matchup import data, pipeline
from matchup.context import DIV

from . import simulate, strength

TAU = 3.0  # points of doubt about each team's strength, picked on 2018-2025 (python -m season.backtest)
OUT = Path("data/season_sim")


def model_version():
    r = subprocess.run(["git", "log", "-1", "--format=%h", "--", "."], cwd=Path(pipeline.__file__).parent, capture_output=True, text=True)
    return f"matchup {r.stdout.strip() or 'unknown'}"


def load_world(season):
    """The two tables the simulator reads. Building them takes gigabytes, so they are kept until a data file changes."""
    path = data.DATA / f"season_world_{season}.pkl"
    if path.exists() and path.stat().st_mtime > max((p.stat().st_mtime for p in data.DATA.glob("*.parquet")), default=0):
        return SimpleNamespace(**pd.read_pickle(path))
    w = pipeline.build(season)
    pd.to_pickle(dict(games=w.games, teams=w.teams), path)
    return SimpleNamespace(games=w.games, teams=w.teams)


def rows(reg, rating, home_edge, known, saved, now):
    """The simulator's game rows and what to show for each unfinished game.

    A game under way keeps the chance saved before its kickoff until it is final.
    """
    games, shown = [], []
    for r in reg.itertuples():
        if pd.notna(r.result):
            games.append((r.home_team, r.away_team, float(r.result), 0.0))
            continue
        expected = known.get(r.game_id, rating[r.home_team] - rating[r.away_team] + (0 if r.neutral else home_edge))
        live = bool(r.kickoff <= now)
        if live and r.game_id in saved:
            expected = simulate.margin_for(saved[r.game_id])
        games.append((r.home_team, r.away_team, None, expected))
        shown.append(dict(id=r.game_id, week=int(r.week), kickoff=r.kickoff.isoformat(), home=r.home_team, away=r.away_team,
                          home_win=round(simulate.home_chance(expected), 4), under_way=live))
    return games, shown


def build(world, season, sims=20000, tau=TAU, seed=1, rate=strength.rate, previous=None, now=None, week=None):
    """`week`: pretend nothing from that week on has been played (for the backtest)."""
    now = now or pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    g = world.games[world.games.season == season].copy()
    if week:
        g = g[(g.playoff == 0) | (g.week < week)].copy()  # who later met in the playoffs was not known then
        g.loc[g.week >= week, "result"] = float("nan")
    reg, post = g[g.playoff == 0], g[g.playoff == 1]
    left = g[g.result.isna()]
    week = week or int(left.week.min() if len(left) else g.week.max())
    rating, home_edge, known = rate(world, season, week)
    decided = {frozenset((r.home_team, r.away_team)): r.home_team if r.result > 0 else r.away_team
               for r in post[post.result.notna()].itertuples()}
    saved = {x["id"]: x["home_win"] for x in (previous or {}).get("games", [])}
    games, shown = rows(reg, rating, home_edge, known, saved, now)
    # playoff games already on the schedule keep their own price, and one under way keeps the saved one
    ahead = post[post.result.isna()]
    _, playoff = rows(ahead, rating, home_edge, known, saved, now)
    priced = {frozenset((x["home"], x["away"])): (x["home"], simulate.margin_for(x["home_win"])) for x in playoff}
    shown += playoff
    past = world.games[(world.games.playoff == 0) & world.games.season.between(2017, season - 1) & world.games.result.notna()]
    tie_rate = float((past.result == 0).mean()) if len(past) else 0.0
    chances, seeds, wins, drawn = simulate.run(games, season, rating, home_edge, sims, tau, seed, tie_rate, decided, priced,
                                               {(r.home_team, r.away_team) for r in post[post.game_type == "WC"].itertuples()})
    status = simulate.settled(games, season)
    record = {t: [0, 0, 0] for t in DIV}
    for h, a, m, _ in games:
        if m is not None:
            for t, x in ((h, m), (a, -m)):
                record[t][0 if x > 0 else 1 if x < 0 else 2] += 1
    for r in post[post.result.notna()].itertuples():
        winner, loser = (r.home_team, r.away_team) if r.result > 0 else (r.away_team, r.home_team)
        status[loser]["super_bowl"] = "out"
        status[loser]["conference"] = "clinched" if r.game_type == "SB" else "out"
        if r.game_type == "SB":
            status[winner]["super_bowl"] = status[winner]["conference"] = "clinched"
        if r.game_type == "CON":
            status[winner]["conference"] = "clinched"
    if not drawn and all(m is not None for _, _, m, _ in games):  # the season is over and no run had to guess a tie
        for t in DIV:
            for k in ("playoffs", "division", "first_seed"):
                if chances[k][t] in (0, 1):
                    status[t][k] = "clinched" if chances[k][t] else "out"
                    if k == "playoffs" and not chances[k][t]:
                        status[t]["conference"] = status[t]["super_bowl"] = "out"
    teams = [dict(code=t, conference=DIV[t][:3], division=DIV[t], wins=record[t][0], losses=record[t][1], ties=record[t][2],
                  rating=round(rating[t], 2), average_wins=round(wins[t], 2),
                  chances={k: round(chances[k][t], 4) for k in simulate.OUTCOMES},
                  status={k: status[t].get(k, "open") for k in simulate.OUTCOMES},
                  seed_chances=[round(x, 4) for x in seeds[t]])
             for t in DIV]
    teams.sort(key=lambda x: (-chances["super_bowl"][x["code"]], -chances["playoffs"][x["code"]], x["code"]))
    return dict(made=pd.Timestamp.now(tz="UTC").isoformat(), season=season, week=week, runs=sims, random_seed=seed,
                model=model_version(), strength_doubt_points=tau, home_edge_points=round(home_edge, 2), tie_rate=round(tie_rate, 4),
                runs_needing_a_random_draw=round(drawn, 4),
                notes=["A game under way counts once, at its chance from before kickoff, until it is final.",
                       "Clinched and out come from the win counts and finished playoff games, not from the runs. "
                       "A place that is certain only through a tie-breaker stays open.",
                       "Games of the current week use the winner model's own chance. Later games use each team's recent strength, "
                       "because lineups and injuries for them are not known yet.",
                       "No betting lines are used."],
                champion=teams[0]["code"], teams=teams, games=shown)


def table(out):
    d = pd.DataFrame([dict(code=t["code"], record=f"{t['wins']}-{t['losses']}", avg_wins=t["average_wins"], rating=t["rating"],
                           **{k: round(100 * v, 1) for k, v in t["chances"].items()}) for t in out["teams"]])
    return d.to_string(index=False)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--season", type=int, required=True)
    a.add_argument("--sims", type=int, default=20000)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--out", help="default data/season_sim/<season>.json")
    a.add_argument("--refresh", action="store_true", help="download the schedule and this season's files again")
    a = a.parse_args()
    data.download(a.season, refresh_current=a.refresh)
    path = Path(a.out or OUT / f"{a.season}.json")
    previous = json.loads(path.read_text("utf8")) if path.exists() else None
    out = build(load_world(a.season), a.season, a.sims, seed=a.seed, previous=previous)
    test = OUT / "backtest.json"
    out["backtest"] = json.loads(test.read_text("utf8")) if test.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1), "utf8")
    print(table(out))


if __name__ == "__main__":
    main()
