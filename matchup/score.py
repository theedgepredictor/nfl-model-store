"""Score saved projections once the games are played:  python -m matchup.score data/matchup_projections/*.json"""
import json
import sys

import pandas as pd

from . import data
from .project import SHOW


def score(saved, games, stats):
    """Games that had already started when the file was saved are left out. A player who sat out counts as zero."""
    done = games.set_index("game_id")
    done = done[done.home_score.notna()]
    done = done[done.index.isin(stats.game_id)]  # scores come out before player stats
    stats = stats.assign(tackles=stats[["def_tackles_solo", "def_tackles_with_assist", "def_tackle_assists"]].sum(axis=1))
    team = stats.groupby(["game_id", "team"])[["targets", "carries"]].transform("sum")
    stats = stats.assign(tgt_share=stats.targets / team.targets, car_share=stats.carries / team.carries).set_index(["season", "week", "player_id"]).select_dtypes("number").fillna(0)
    g, p = [], []
    for week in saved:
        for x in week["games"]:
            if x["started"] or x["id"] not in done.index:
                continue
            r = done.loc[x["id"]]
            real = r.home_score - r.away_score
            for who, m in (("ours", x["home"]["own_points"] - x["away"]["own_points"]), ("line", x["spread_home"])):
                if m is not None:
                    g.append(dict(what=who, winner_right=(m > 0) == (real > 0), margin_miss=abs(m - real)))
            for q in (q for side in ("home", "away") for group in x[side]["players"].values() for q in group if "id" in q):
                key = (week["season"], week["week"], q["id"])
                for s in (s for s in SHOW.get(q["pos"], []) if s in q):  # files saved before a stat was added do not have it
                    p.append(dict(pos=q["pos"], stat=s, miss=q[s] - stats[s].get(key, 0)))
    g, p = pd.DataFrame(g, columns=["what", "winner_right", "margin_miss"]), pd.DataFrame(p, columns=["pos", "stat", "miss"])
    return (g.groupby("what").agg(games=("margin_miss", "size"), winner_right=("winner_right", "mean"), margin_miss=("margin_miss", "mean")),
            p.groupby(["pos", "stat"]).miss.agg(players="size", rmse=lambda e: (e ** 2).mean() ** .5, too_high_by="mean"))


if __name__ == "__main__":
    saved = [json.load(open(f, encoding="utf8")) for f in sys.argv[1:]]
    seasons = sorted({w["season"] for w in saved})
    data.download(max(seasons), refresh_current=True)
    for d in score(saved, data.games(seasons), data.player_stats(seasons)):
        print(d.round(3).to_string(), "\n")
