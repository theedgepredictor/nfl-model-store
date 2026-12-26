"""Winner picks with and without the ratings, saved before kickoff, so the comparison can't be tuned after the fact.

    python -m playvalue.live save  --season 2026      # this week's games that have not started
    python -m playvalue.live score --season 2026      # the last pick saved before each kickoff, against the results

Picks are only ever added to data/playvalue_picks/<season>.jsonl. A game that has started is never saved.
"""
import argparse
import json

import pandas as pd

from matchup import data, pipeline
from matchup import teams as T

from . import backtest, forecast, plays, quarterback
from .plays import FIRST, OUT

PICKS = data.DATA.parent / "playvalue_picks"
VERSION = 1  # raise when anything that changes a pick changes


def clock():
    return pd.Timestamp.now(tz="America/New_York").tz_localize(None)  # the schedule's kickoffs are US Eastern


def not_started(g, now):
    """The earliest week with a game still to come, and only its games that have not kicked off."""
    g = g[(g.kickoff > now) & g.home_score.isna()]
    return g[g.week == g.week.min()]


def forecasts(season):
    """One row per team and game: expected points from both models, each fitted on earlier seasons."""
    w = pipeline.build(season, inactives=True, line=False)
    f = backtest.join(w.teams)
    # use the starter the model itself expects, so both sides agree on who plays
    q = quarterback.gap(quarterback.passer_games(FIRST + 1, season), f[["season", "week", "team"]].assign(qb=f.qb_id), **quarterback.SETTINGS)
    f["pv_qb_change"] = q.qb_change
    f = f.drop(columns="opp_pv_qb_change").merge(f[["game_id", "team", "pv_qb_change"]].rename(columns={"team": "opp", "pv_qb_change": "opp_pv_qb_change"}), on=["game_id", "opp"])
    now = T.columns(T.DROPPED)
    f["without"] = T.walk(f, "points", now, first=season)
    f["with"] = T.walk(f, "points", now + T.both(*backtest.PV, "pv_qb_change"), first=season)
    ina = w.panel[w.panel.status == "INA"].groupby("game_id").team.nunique()
    return f[f.season == season], ina


def rows(g, f, ina):
    names, out = data.id_map().set_index("gsis_id").display_name, []
    for r in g.itertuples():
        h, a = (f[(f.game_id == r.game_id) & (f.team == t)].iloc[0] for t in (r.home_team, r.away_team))
        d = dict(game=r.game_id, kickoff=r.kickoff.isoformat(), version=VERSION, home=r.home_team, away=r.away_team,
                 inactives_known=bool(ina.get(r.game_id, 0) == 2), spread_home=None if pd.isna(r.spread_line) else float(r.spread_line))
        for side, x, listed in (("home", h, r.home_qb_id), ("away", a, r.away_qb_id)):
            d[f"{side}_qb"], d[f"{side}_qb_listed"] = names.get(x.qb_id), bool(x.qb_id == listed)
            d[f"{side}_qb_change"] = round(float(x.pv_qb_change), 2)
        for k in ("without", "with"):
            m = float(h[k] - a[k])
            assert m == m, f"{r.game_id}: no forecast"
            d[f"margin_{k}"], d[f"home_win_{k}"] = round(m, 3), round(float(T.win_prob(m)), 4)
        out.append(d)
    return out


def write(new, path, now):
    """Add the picks whose game has not started at the moment of writing, stamped with that moment."""
    new = [{**x, "saved": now.isoformat(timespec="seconds")} for x in new if pd.Timestamp(x["kickoff"]) > now + pd.Timedelta("5s")]
    path.parent.mkdir(exist_ok=True)
    with open(path, "a", encoding="utf8", newline="\n") as h:
        h.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in new)
    return new


def last_before_kickoff(lines, g):
    """The newest pick for each finished game, saved before the kickoff the schedule lists now: games move."""
    d = pd.DataFrame(lines, columns=None if lines else ["game", "saved"]).drop(columns="kickoff", errors="ignore")
    d = d.merge(g[["game_id", "kickoff", "home_score", "away_score"]], left_on="game", right_on="game_id").dropna(subset=["home_score"])
    d["saved"] = pd.to_datetime(d.saved)
    return d[d.saved < d.kickoff].sort_values("saved").drop_duplicates("game", keep="last")


def tally(d):
    """For each model: games decided, winners right, chance score and average margin miss. Ties count only in the margin miss."""
    y = d.home_score - d.away_score
    t = y != 0
    return {k: (int(t.sum()), int(((d[f"margin_{k}"] > 0) == (y > 0))[t].sum()), ((d[f"home_win_{k}"] - (y > 0)) ** 2)[t].mean(), (d[f"margin_{k}"] - y).abs().mean())
            for k in ("without", "with")}


def save(season):
    data.download(season, refresh_current=True)
    g = not_started(data.games([season]), clock())
    if g.empty:
        raise SystemExit("no games to come")
    plays.build(season, first=season)
    forecast.main(season)
    f, ina = forecasts(season)
    new = write(rows(g, f, ina), PICKS / f"{season}.jsonl", clock())
    if not new:
        raise SystemExit("every game started before its pick was ready; nothing saved")
    print(pd.DataFrame(new)[["game", "kickoff", "saved", "home_qb", "away_qb", "margin_without", "margin_with", "spread_home", "inactives_known"]].to_string(index=False))


def score(season):
    path = PICKS / f"{season}.jsonl"
    if not path.exists():
        raise SystemExit("no picks saved yet")
    data.download(season, refresh_current=True)
    d = last_before_kickoff([json.loads(x) for x in path.read_text("utf8").splitlines()], data.games([season]))
    if d.empty:
        raise SystemExit("no picked game has finished yet")
    for k, (n, right, chance, miss) in tally(d).items():
        print(f"{k:8}{n:4} decided games  winners {right}  chance score {chance:.4f}  margin miss {miss:.2f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["save", "score"])
    a.add_argument("--season", type=int, required=True)
    a = a.parse_args()
    dict(save=save, score=score)[a.what](a.season)
