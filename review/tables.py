"""The two sides of every review: what was projected before a game, and what happened. Cached in data/review_cache (git-ignored).

    python -m review.tables --season 2026     # rebuilds every projection since 2016 by walking forward, then reads the results

A rebuilt projection uses models trained only on earlier seasons and inputs from before that kickoff, but it was made afterwards, so it is
always marked `rebuilt`. Only a file in data/matchup_projections saved before kickoff counts as `saved`.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from matchup import data, players, teams

from . import facts

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "review_cache"
SAVED = ROOT / "data" / "matchup_projections"
FIRST = 2016
WHO = ["game_id", "season", "week", "kickoff", "team", "opp", "player_id", "pos", "status", "report_status", "report_primary_injury", "rank", "played",
       "snap", "exp_snap", "qb1", "hurt", "rating", "career_games"]


def rebuild(last):
    """Heavy: about 20 minutes and 3 GB."""
    from matchup import pipeline
    w = pipeline.build(last)
    p = pd.DataFrame({f"p_{s}": players.project(w.panel, s, FIRST) for s in players.STATS}).astype("float32")
    keep = [c for c in WHO + list(players.STATS) if c in w.panel]
    CACHE.mkdir(parents=True, exist_ok=True)
    d = w.panel[keep].join(p)
    d[d.season >= FIRST].to_parquet(CACHE / "players.parquet")
    w.teams[w.teams.season >= FIRST].to_parquet(CACHE / "teams.parquet")


def with_saved_snaps(pl):
    """Who was expected to play, as the file saved before kickoff had it. A player it does not show was not expected."""
    saved = saved_games()
    snap = {(i, q["id"]): q["snap"] for i, g in saved.items() for side in ("home", "away") for group in g[side]["players"].values() for q in group if "id" in q}
    k = pl.game_id.isin(saved)
    pl.loc[k, "exp_snap"] = [snap.get(x, 0.) for x in zip(pl.game_id[k], pl.player_id[k])]
    qb = k & pl.pos.eq("QB")
    pl.loc[qb, "qb1"] = pl.exp_snap[qb].gt(0).astype(float)
    return pl


def read_facts(seasons, refresh=()):
    """Facts by season, worked out once. `refresh` names seasons whose files changed."""
    out = []
    todo = [y for y in seasons if y in refresh or not (CACHE / f"lineup_{y}.parquet").exists()]
    pl = pd.read_parquet(CACHE / "players.parquet", columns=[c for c in WHO if c not in ("status", "rank")]) if todo else None
    pl = with_saved_snaps(pl) if todo else None
    for y in seasons:
        names = [CACHE / f"{n}_{y}.parquet" for n in ("games", "script", "lineup")]
        if y in todo:
            for f, d in zip(names, facts.season(y, pl)):
                d.to_parquet(f)
        out.append([pd.read_parquet(f) for f in names])
    return [pd.concat(x, ignore_index=True) for x in zip(*out)]


def saved_games():
    """Projections written before kickoff, by game id."""
    out = {}
    for f in sorted(SAVED.glob("*.json")):
        week = json.loads(f.read_text("utf8"))
        for g in week["games"]:
            made = pd.Timestamp(g.get("made", week["made"])).tz_convert("America/New_York").tz_localize(None)
            if not g["started"] and made < pd.Timestamp(g["kickoff"]):
                out[g["id"]] = {**g, "made": g.get("made", week["made"])}
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--season", type=int, required=True)
    a = a.parse_args()
    data.download(a.season, refresh_current=True)
    rebuild(a.season)
    read_facts(range(FIRST, a.season + 1), refresh=[a.season])


if __name__ == "__main__":
    main()
