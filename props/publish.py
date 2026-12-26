"""Write the website's props file for the week it already shows:  python -m props.publish --site <site>/public/data/football/nfl

Reads that folder's week.json, so the numbers here are the ones on the game page. Run it after `python -m webdata`.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from matchup import data

from . import backtest, lines

FRESH = pd.Timedelta(days=4)  # odds-data collects four days a week, at most three days apart; anything older has stopped updating
RECORD = ["lines", "right", "right_range", "lean_profit", "our_miss", "line_miss", "picks", "won", "profit", "profit_range", "check"]


def rows(game, x, stats, now):
    """One game's lines beside our numbers, widest gap first. A stat that has beaten the line also gets a pick, when the price is good enough."""
    out = []
    for side in ("away", "home"):
        for p in (q for group in game[side]["players"].values() for q in group):
            for r in x[(x.game_id == game["id"]) & (x.player_id == p["id"])].itertuples():
                ours, past = lines.total(p, r.stat), stats.get(r.stat)
                if ours is None or past is None or now - r.updated > FRESH:
                    continue
                gap = (ours - r.line) / past["scale"]
                one = pd.DataFrame([dict(chance=r.chance, gap=gap, over=r.over, under=r.under)])
                best = backtest.pick(one, past["weights"]).iloc[0]
                out.append(dict(id=p["id"], name=p["name"], team=game[side]["code"], pos=p["pos"], stat=r.stat, line=r.line, over=int(r.over), under=int(r.under),
                                ours=round(ours, 2), gap=round(gap, 2), updated=r.updated.tz_localize("UTC").isoformat(),
                                pick=str(best.side) if past["edge"] and best.expected > past["least"] else None))
    return sorted(out, key=lambda r: -abs(r["gap"]))


def build(week, x, record, old, now):
    """A game that has started keeps the lines published before it did: later files can hold lines taken during play."""
    # a stat that won the test stays a plain comparison until it has also won on weeks the test never saw
    proven = {s: dict(r, edge=r["edge"] and bool(record["checked"])) for s, r in record["stats"].items()}
    kept = old["games"] if old and (old["season"], old["week"]) == (week["season"], week["week"]) else {}
    games = {}
    for g in week["games"]:
        started = pd.Timestamp(g["kickoff"]).tz_localize("America/New_York") <= now.tz_localize("UTC")
        got = kept.get(g["id"], []) if started else rows(g, x, proven, now) if g["made"] else []
        if got:
            games[g["id"]] = got
    return dict(season=week["season"], week=week["week"], made=now.tz_localize("UTC").isoformat(), judged=record["judged"], checked=record["checked"], tried=record["tried"],
                record={s: dict({k: r.get(k) for k in RECORD}, edge=r["edge"]) for s, r in proven.items()}, games=games)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--site", type=Path, required=True)
    a = a.parse_args()
    week, f = json.loads((a.site / "week.json").read_text("utf8")), a.site / "props.json"
    season = week["season"]
    roster = data.read_seasons("roster_weekly", [season]).rename(columns={"gsis_id": "player_id"})
    x = lines.pair(lines.load(season, refresh=True).query("week == @week['week']"))
    x = lines.match(x, data.games([season]), roster.assign(team=data.fix_team(roster.team)))
    out = build(week, x[lines.usable(x)], json.loads(backtest.RECORD.read_text("utf8")),
                json.loads(f.read_text("utf8")) if f.exists() else None, pd.Timestamp.now(tz="UTC").tz_localize(None))
    f.write_text(json.dumps(out, ensure_ascii=False, allow_nan=False), "utf8")
    print(f"{sum(map(len, out['games'].values()))} lines in {len(out['games'])} games")


if __name__ == "__main__":
    main()
