"""Save the ratings ratings.py works out, one file per season, checked before they replace the old ones.

Nothing here rates a player. Columns are explained in data/ratings/README.md.
"""
import os
import urllib.error

import numpy as np
import pandas as pd

from . import data, ratings

OUT = data.HERE.parent / "data" / "ratings"
FIRST = 2013  # first season with snap counts
COLUMNS = ["season", "week", "player_id", "name", "team", "position", "rating", "change", "madden", "madden_source", "made"]


def build(last):
    """The data and ratings steps of pipeline.build, without the projections."""
    seasons = range(data.FIRST_SEASON, last + 1)
    tg = data.team_games(data.games(seasons))
    perf = ratings.performances(tg, data.player_stats(seasons), data.snaps(seasons), data.pbp_team(seasons))
    rosters, real = data.rosters(seasons), data.madden(seasons)
    _, weekly = ratings.build(perf, ratings.priors(rosters, real))
    return weekly, rosters, real


def launch(seasons, real):
    """Launch rating and whether it is real. `real` is what data.madden keeps; the rest of each file is estimated."""
    files = [data.DATA / f"madden_{y}.parquet" for y in seasons]
    every = pd.concat([pd.read_parquet(f, columns=["player_id", "season", "overallrating"]) for f in files if f.exists()])
    every = every.dropna().rename(columns={"overallrating": "madden"}).assign(madden_source="estimated")
    return pd.concat([real.assign(madden_source="real"), every]).drop_duplicates(["season", "player_id"])


def rows(weekly, rosters, madden, names, made):
    """The prototype's weekly ratings with who the player is. `change` is filled by keep_started."""
    w = weekly[weekly.season >= FIRST].dropna(subset=["rating"]).rename(columns={"pos": "position"}).astype({"season": int, "week": int})
    r = rosters[["season", "week", "player_id", "team"]].astype({"season": int, "week": int})
    # the team on that week's roster, or the latest earlier one; empty before a player's first roster
    w = pd.merge_asof(w.sort_values("week"), r.sort_values("week"), on="week", by=["season", "player_id"])
    w = w.merge(madden, on=["season", "player_id"], how="left")
    w = w.assign(name=w.player_id.map(names), change=np.nan, made=made)
    return w[COLUMNS].sort_values(["week", "position", "player_id"], ignore_index=True)


def keep_started(new, old, started):
    """Weeks in `started` keep the rows saved in `old`; `change` is worked out for the other rows."""
    kept = new.iloc[:0] if old is None else old[old.week.isin(started)]
    fresh = new[~new.week.isin(kept.week)]
    out = pd.concat([kept, fresh], ignore_index=True) if len(kept) else fresh.reset_index(drop=True)
    weeks = sorted(out.week.unique())
    last_week = out.week.map(dict(zip(weeks[1:], weeks)))
    was = out.set_index(["week", "player_id"]).rating.reindex(pd.MultiIndex.from_arrays([last_week, out.player_id]))
    out.loc[~out.week.isin(kept.week), "change"] = (out.rating - was.to_numpy()).round(1)
    return out.sort_values(["week", "position", "player_id"], ignore_index=True)


def check(t, need_week=None):
    """What is wrong with one season's table; empty when it may be saved."""
    if t.empty:
        return ["no ratings"]
    bad = []
    if t.duplicated(["season", "week", "player_id"]).any():
        bad.append("a player appears twice in one week")
    if not t.rating.between(0, 99).all():
        bad.append("a rating is outside 0 to 99")
    weeks = sorted(t.week.unique())
    now = t[t.week == weeks[-1]]
    if missing := set(ratings.GROUPS) - set(now.position):
        bad.append(f"week {weeks[-1]} has no {', '.join(sorted(missing))}")
    if now.team.nunique() != 32:
        bad.append(f"week {weeks[-1]} has {now.team.nunique()} teams, not 32")
    if len(weeks) > 1:
        kept = t[t.week == weeks[-2]].player_id.isin(now.player_id).mean()
        if kept < .95:
            bad.append(f"week {weeks[-1]} keeps only {kept:.0%} of week {weeks[-2]}'s players")
    if need_week is not None and weeks[-1] < need_week:
        bad.append(f"newest week is {weeks[-1]}, the schedule is at {need_week}")
    return bad


def missing_stats(games, season):
    """Finished games whose stats nflverse has not published yet."""
    played = set(games[(games.season == season) & games.result.notna()].game_id)
    files = ["stats_player_week", "snap_counts", "play_by_play"] + (["advstats_week_def"] if season >= 2018 else [])
    late = set()
    for name in files:
        f = data.DATA / f"{name}_{season}.parquet"
        late |= played - (set(pd.read_parquet(f, columns=["game_id"]).game_id) if f.exists() else set())
    return sorted(late)


def save(new, games, folder, rebuild, now):
    """Write the current season, plus any season with no file yet; every season with `rebuild`. All pass or none is written."""
    last = int(new.season.max())
    tables = {}
    for season in range(FIRST, last + 1):
        f = folder / f"{season}.parquet"
        if season != last and f.exists() and not rebuild:
            continue
        g = games[games.season == season]
        old = pd.read_parquet(f) if f.exists() and not rebuild else None
        t = keep_started(new[new.season == season], old, set(g[g.kickoff <= now].week))
        unplayed = g[g.result.isna()].week
        need = None if season != last else (unplayed.min() if len(unplayed) else g.week.max())
        if bad := check(t, need):
            raise SystemExit(f"{season}: {'; '.join(bad)}. Nothing saved.")
        tables[season] = t
    folder.mkdir(parents=True, exist_ok=True)
    for season, t in tables.items():
        t.to_parquet(folder / f"{season}.parquet.tmp", index=False)
    for season in tables:
        os.replace(folder / f"{season}.parquet.tmp", folder / f"{season}.parquet")
    return sorted(tables)


def run(rebuild=False):
    data.DATA.mkdir(parents=True, exist_ok=True)
    data._get(f"{data.NFLVERSE}/schedules/games.parquet", data.DATA / "games.parquet", True)
    s = data.read("games", ["season", "result"])
    last = int(s[s.result.notna()].season.max())
    try:
        data.download(last, refresh_current=True)
    except urllib.error.HTTPError as e:  # nflverse has no file for a new season until its first stats are out
        if e.code != 404 or f"_{last}." not in e.url:
            raise
        print(f"Stats are not out yet: {e.url.rsplit('/', 1)[-1]} is missing. Nothing saved.")
        return
    games = data.games(range(FIRST, last + 1))
    if late := missing_stats(games, last):
        print(f"Stats are not out yet for {', '.join(late)}. Nothing saved.")
        return
    weekly, rosters, real = build(last)
    names = data.id_map().set_index("gsis_id").display_name
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)  # kickoffs are US Eastern
    new = rows(weekly, rosters, launch(range(FIRST, last + 1), real), names, now.date().isoformat())
    print("Saved", ", ".join(map(str, save(new, games, OUT, rebuild, now))))
