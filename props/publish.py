"""Write the website's prop and pick files for the week it already shows:  python -m props.publish --site <site>/public/data/football/nfl

Reads that folder's week.json, so the numbers here are the ones on the game page. Run it after `python -m webdata`.
props.json: every line beside our number. bets.json: $100 on each pick the rules make, locked at kickoff and graded afterwards.
"""
import argparse
import http.client
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from matchup import data, teams

from . import backtest, lines

FRESH = pd.Timedelta(days=4)  # odds-data collects four days a week, at most three days apart; anything older has stopped updating
RECORD = ["lines", "right", "lean_profit", "picks", "won", "profit", "profit_range", "luck", "check"]
STAKE = 100
THROUGH = 15  # the check covers a stat once it has reached this week
NEWS = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"  # has the inactive lists 90 minutes before kickoff; nflverse gets them a day later
ROLE = .2  # share of the snaps from which a player's absence changes his teammates' work


def utc(kickoff):
    """The schedule's kickoffs are US Eastern; every other time here is UTC without a zone."""
    return pd.Timestamp(kickoff).tz_localize("America/New_York").tz_convert("UTC").tz_localize(None)


def row(r, ours, past, **who):
    """One line beside our number. `rule`: the side this stat's rule would bet, proven or not. `pick`: the same, only for a stat with an edge."""
    gap = (ours - r.base) / past["scale"]
    best = backtest.pick(pd.DataFrame([dict(chance=r.chance, gap=gap, over=r.over, under=r.under)]), past["weights"]).iloc[0]
    rule = str(best.side) if best.expected > past["least"] else None
    return dict(who, stat=r.stat, line=r.line, over=int(r.over), under=int(r.under), ours=round(float(ours), 3 if r.stat == "winner" else 2), gap=round(float(gap), 2),
                updated=r.updated.tz_localize("UTC").isoformat(), rule=rule, pick=rule if past["edge"] else None)


def ruled_out():
    """Players listed as out right now."""
    ids = data.read("players", ["gsis_id", "espn_id"]).dropna()
    ids = dict(zip(ids.espn_id.astype(str).str.replace(r"\.0$", "", regex=True), ids.gsis_id))
    with urllib.request.urlopen(NEWS, timeout=60) as r:
        teams_ = json.load(r)["injuries"]
    links = [i["athlete"]["links"][0]["href"] for t in teams_ for i in t["injuries"] if i["status"] == "Out" and i["athlete"].get("links")]
    if not links:
        raise ValueError("empty injury list")
    return {ids.get(m[1]) for m in (re.search(r"/id/(\d+)", u) for u in links) if m} - {None}


def hold(week, props, out):
    """No bet where the news is ahead of our numbers: on a player ruled out, on his team if our numbers still give him a role, or on that game's own lines."""
    for g in week["games"]:
        late = {g[s]["code"] for s in ("away", "home") for group in g[s]["players"].values() for p in group if p["id"] in out and (p.get("snap") or 0) >= ROLE}
        for r in props["games"].get(g["id"], []) if g["status"] == "upcoming" else []:
            if r.get("id") in out or r.get("team") in late or (late and "id" not in r):
                r["rule"] = r["pick"] = None


def rows(game, x, stats, now):
    """One game's own lines, then its players' lines, widest gap first."""
    x = x[x.game_id.eq(game["id"]) & x.stat.isin(list(stats)) & (now - x.updated <= FRESH)]  # a line without a time is dropped too
    home, away = (game[s].get("own_points") for s in ("home", "away"))
    whole = [] if home is None or away is None else [
        row(r, lines.game_numbers(home, away, teams.win_prob(home - away))[r.stat], stats[r.stat]) for r in x[x.stat.isin(lines.GAME)].itertuples()]
    out = []
    for side in ("away", "home"):
        for p in (q for group in game[side]["players"].values() for q in group):
            for r in x[x.player_id == p["id"]].itertuples():
                ours = lines.total(p, r.stat)
                if ours is not None:
                    out.append(row(r, ours, stats[r.stat], id=p["id"], name=p["name"], team=game[side]["code"]))
    return whole + sorted(out, key=lambda r: -abs(r["gap"]))


def build(week, x, record, old, now):
    """A game that has started keeps the lines published before it did: later files can hold lines taken during play."""
    # a stat that won the test stays a plain comparison until it has also won on weeks the test never saw
    proven = {s: dict(r, edge=r["edge"] and bool(record["checked"]) and record["checked"][-1] >= THROUGH) for s, r in record["stats"].items()}
    kept = old["games"] if old and (old["season"], old["week"]) == (week["season"], week["week"]) else {}
    games = {}
    for g in week["games"]:
        start = utc(g["kickoff"])
        if start <= now:  # a kickoff can be moved up after the fact, so the lines must be from before the one that counts
            got = [r for r in kept.get(g["id"], []) if pd.Timestamp(r["updated"]).tz_localize(None) < start]
        else:
            got = rows(g, x, proven, now) if g["made"] else []
        if got:
            games[g["id"]] = got
    return dict(season=week["season"], week=week["week"], made=now.tz_localize("UTC").isoformat(), judged=record["judged"], checked=record["checked"], tried=record["tried"],
                record={s: dict({k: r.get(k) for k in RECORD}, passed=record["stats"][s]["edge"], edge=r["edge"]) for s, r in proven.items()}, games=games)


def place(week, props, old, now, blind=False):
    """The bets so far. Started games keep theirs; the ones still to come are replaced with today's, or left as they are when `blind`: without injury news."""
    start = {g["id"]: g["kickoff"] for g in week["games"]}
    kept = []
    for b in old["bets"] if old and old["season"] == week["season"] else []:
        k = b["kickoff"] if utc(b["kickoff"]) <= now else start.get(b["game"], b["kickoff"])  # once locked, a game moved to later does not reopen it
        if pd.Timestamp(b["updated"]).tz_localize(None) < utc(k) and (blind or utc(k) <= now):
            kept.append(dict(b, kickoff=k))
    locked = {b["game"] for b in kept}
    new = [] if blind else [dict(game=g, week=week["week"], kickoff=start[g], id=r.get("id"), name=r.get("name"), team=r.get("team"), stat=r["stat"], side=r["rule"], line=r["line"],
                over=r["over"], under=r["under"], ours=r["ours"], updated=r["updated"], edge=r["pick"] is not None)
           for g, rs in props["games"].items() if g not in locked and utc(start[g]) > now for r in rs if r["rule"]]
    return kept + new


def results(season):
    """What each player and game came to. Until a game's snap counts are in (`counted`), nobody is known to have sat."""
    s = data.player_stats([season])
    s["tackles"] = s.def_tackles_solo + s.def_tackles_with_assist.fillna(0) + s.def_tackle_assists  # as in matchup.features
    snaps = data.read_seasons("snap_counts", [season])  # data.snaps leaves out special teams, where kickers play
    snaps["player_id"] = snaps.pfr_player_id.map(data.id_map().dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id)
    on = snaps[snaps.player_id.notna() & (snaps[["offense_snaps", "defense_snaps", "st_snaps"]].sum(axis=1) > 0)]
    g = data.games([season]).dropna(subset=["home_score", "away_score"])
    whole = {r.game_id: lines.game_numbers(r.home_score, r.away_score, (np.sign(r.home_score - r.away_score) + 1) / 2) for r in g.itertuples()}
    s = s[s.game_id.isin(whole)]
    return dict(games=whole, stats=s.drop_duplicates(["game_id", "player_id"]).set_index(["game_id", "player_id"]).fillna(0).to_dict("index"),
                counted=set(snaps.game_id) & set(s.game_id), played=set(zip(on.game_id, on.player_id)))


def outcome(b, r):
    """The stat's result, "out" for a player who sat, or None while it is not known."""
    if b["stat"] in lines.GAME:
        return r["games"].get(b["game"], {}).get(b["stat"])
    k = (b["game"], b["id"])
    if k in r["stats"]:
        return lines.total(r["stats"][k], b["stat"])
    return None if b["game"] not in r["counted"] else 0 if k in r["played"] else "out"


def grade(bets, r):
    """Every bet again from the results, so a corrected stat corrects the bet."""
    out = []
    for b in bets:
        came = outcome(b, r)
        d = pd.DataFrame([dict(result=came, line=b["line"], over=b["over"], under=b["under"])])
        profit = None if came is None else 0. if came == "out" else round(STAKE * backtest.settle(d, np.array([b["side"]]))[0], 2)
        out.append(dict(b, result=None if came is None else came if came == "out" else float(came), profit=profit))
    return out


def tally(bets):
    """How a set of bets stands, without the refunds for players who sat. `back` is profit per dollar bet. `luck` waits for enough bets."""
    bets = [b for b in bets if b["result"] != "out"]
    done = [b for b in bets if b["profit"] is not None]
    p = np.array([b["profit"] for b in done])
    t = dict(open=len(bets) - len(done), bets=len(done), won=int((p > 0).sum()), lost=int((p < 0).sum()), profit=round(float(p.sum()), 2),
             back=round(float(p.mean()) / STAKE, 4) if done else None, luck=None)
    if len(done) >= backtest.FEW:
        t["luck"] = backtest.tidy(backtest.summary(pd.Series(p), [b["game"] for b in done])["luck"])
    return t


def ledger(season, bets):
    stats = sorted({b["stat"] for b in bets})
    return dict(season=season, stake=STAKE, edge=tally([b for b in bets if b["edge"]]), all=tally(bets),
                stats={s: tally([b for b in bets if b["stat"] == s]) for s in stats}, bets=bets)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--site", type=Path, required=True)
    site = a.parse_args().site
    week, record = json.loads((site / "week.json").read_text("utf8")), json.loads(backtest.RECORD.read_text("utf8"))
    season, now = week["season"], pd.Timestamp.now(tz="UTC").tz_localize(None)
    old = {n: json.loads((site / f"{n}.json").read_text("utf8")) if (site / f"{n}.json").exists() else None for n in ("props", "bets")}
    games, roster = data.games([season]), data.read_seasons("roster_weekly", [season]).rename(columns={"gsis_id": "player_id"})
    raw = lines.load(season, refresh=True)
    raw = raw[raw.week.eq(week["week"]).fillna(False).astype(bool)]
    x = lines.match(lines.pair(raw), games, roster.assign(team=data.fix_team(roster.team)))
    # the schedule was downloaded moments ago by webdata, and gives its lines no time of their own
    x = pd.concat([x[lines.usable(x)], lines.game_lines(games[games.week.eq(week["week"])]).assign(updated=now)], ignore_index=True)
    props = build(week, x, record, old["props"], now)
    blind = False
    try:
        hold(week, props, ruled_out())
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as e:  # without the news no new bet is safe to make; the lines still show
        blind = True
        print(f"::warning::no injury news, so no new bets: {e!r}")
        for r in (r for g in week["games"] if utc(g["kickoff"]) > now for r in props["games"].get(g["id"], [])):
            r["rule"] = r["pick"] = None
    bets = ledger(season, grade(place(week, props, old["bets"], now, blind), results(season)))
    for name, d in (("props", props), ("bets", bets)):
        (site / f"{name}.json").write_text(json.dumps(d, ensure_ascii=False, allow_nan=False), "utf8")
    print(f"{sum(map(len, props['games'].values()))} lines in {len(props['games'])} games; {bets['all']['bets']} bets graded, {bets['all']['open']} open")


if __name__ == "__main__":
    main()
