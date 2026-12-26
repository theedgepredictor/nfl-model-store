"""Which KPIs each fitted model leans on:  python -m matchup.importance --season 2026

Fits every model the way a projection for that season does (earlier seasons only) and writes docs/model_importances.csv and .md.
Boosted trees: share of the squared error (or Poisson loss) removed by splits on the KPI. Ridge: share of the summed absolute
weights, with every KPI on the same scale. Both say what the model uses, not what causes the result.
"""
import argparse
from pathlib import Path

import pandas as pd

from . import data, features, pipeline, players, teams

DOCS = data.HERE.parent / "docs"
POS = {"QB": "quarterback", "RB": "running backs", "WR": "receivers", "TE": "tight ends", "OL": "offensive line", "ED": "edge rushers",
       "DI": "interior line", "LB": "linebackers", "CB": "cornerbacks", "S": "safeties"}
FORM = {"pass_epa": "points added per pass", "rush_epa": "points added per run", "off_success": "success rate", "points": "points",
        "plays": "plays per game", "dropbacks": "dropbacks per game", "proe": "passing more than expected"}
STAT = {"attempts": "pass attempts", "carries": "rushes", "sacks_suffered": "sacks taken", "passing_interceptions": "interceptions thrown",
        "receiving_air_yards": "air yards", "def_sacks": "sacks", "def_qb_hits": "quarterback hits", "def_pass_defended": "passes defended",
        "def_interceptions": "interceptions", "def_tackles_for_loss": "tackles for loss", "fg_att": "field goals tried", "fg_made": "field goals made",
        "pat_made": "extra points made", "passing_tds": "passing touchdowns", "rushing_tds": "rushing touchdowns", "receiving_tds": "receiving touchdowns",
        "tgt_share": "share of team targets", "car_share": "share of team rushes"}
LABEL = {
    "posc": "Position", "exp_snap": "Expected snap share", "snap_p": "Player's past snap share", "last_snap": "Snap share last game",
    "last_snap2": "Snap share two games ago", "last_played": "Played last game", "played_rate": "How often he plays", "career_games": "Career games",
    "same_team": "Same team as last game", "new_season": "First game of a season", "days_off": "Days since last game", "hurt": "Injury report status",
    "practice": "Practice status", "rank": "Depth chart place", "rating": "Player rating", "z": "Preseason rating", "skill": "Player skill (behind the rating)",
    "years_exp": "Years in the league", "vac_snap": "Snaps left by hurt teammates", "vac_tgt": "Targets left by hurt teammates",
    "vac_car": "Rushes left by hurt teammates", "pos_snap": "Healthy teammates' snaps at the position", "pos_rank": "Snap order at the position",
    "week": "Week of the season", "place": "Place at his position this week", "home": "Home field", "neutral": "Neutral field", "div_game": "Division game",
    "playoff": "Playoff game", "indoor": "Indoors", "windy": "Wind over 10 mph", "cold": "Cold below 40 F", "rain": "Rain", "snow": "Snow",
    "pts": "Team's expected points", "opp_pts": "Opponent's expected points", "opp_lead": "Expected margin", "allow": "What the opponent allows the position",
    "imp_playoff": "Playoff chances at stake", "imp_first": "First seed at stake", "playoff_odds": "Playoff odds", "coach_pass_lean": "Coach's pass lean",
    "coach_tempo": "Coach's pace", "coach_go": "Coach's fourth-down nerve", "coach_games": "Coach's games in charge", "elo": "Elo",
    "qb_gap": "Quarterback against the ones behind the form", "qb_skill": "Quarterback skill", "rookie_qb": "Inexperienced quarterback",
    "out_off": "Offense snaps missing", "out_def": "Defense snaps missing", "t_attempts": "Team's projected passes", "t_carries": "Team's projected rushes",
    "o_attempts": "Opponent's projected passes", "o_carries": "Opponent's projected rushes", "mkt_points": "Betting line: team points",
    "mkt_opp_points": "Betting line: opponent points",
    **{f"{b}_{k}": f"{n} {t}" for b, n in (("tgt", "Target share"), ("car", "Rush share"))
       for k, t in (("norm", "among those playing"), ("last", "last game"), ("exp", "times team volume"), ("place", "his place usually gets"))},
    **{f"unit_{p}": f"{n} strength".capitalize() for p, n in POS.items()}, **{f"hurt_{p}": f"{n} lost to injury".capitalize() for p, n in POS.items()},
    **{f"{s}_{k}": f"{t}: {n}" for s, t in (("off", "Offense form"), ("def", "Defense form")) for k, n in FORM.items()},
}


def label(col):
    """Plain name of a model column. A player's recent and longer-run averages of one KPI share a name."""
    if col in LABEL:
        return LABEL[col]
    if col.startswith("opp_"):
        return f"Opponent: {label(col[4:])}"
    base = col.removesuffix("_f").removesuffix("_s")
    return LABEL.get(base) or f"Player's past {STAT.get(base, base.replace('_', ' '))}"


def shares(model, target, cols, size):
    s = pd.Series(size, [label(c) for c in cols]).groupby(level=0).sum()
    return pd.DataFrame({"model": model, "projects": target, "kpi": s.index, "share": (s / s.sum()).round(4).to_numpy()})


def team_models(f, year, start=2014, halflife=6):
    """The settings are those of `teams.walk`."""
    out = []
    for stat in teams.STATS:
        for name, line in (("team, no betting line", False), ("team, with betting line", True)):
            if line and stat == "points":
                continue  # with a line, points are the line itself
            c = teams.columns(teams.DROPPED, line)
            tr = f.season.between(start, year - 1) & f[stat].notna() & f[c].notna().all(axis=1)
            m = teams._ridge(1500).fit(f.loc[tr, c], f.loc[tr, stat], ridge__sample_weight=.5 ** ((year - f.season[tr]) / halflife))
            out.append(shares(name, stat, c, abs(m[-1].coef_)))
    return pd.concat(out)


def snap_model(b, year):
    from lightgbm import LGBMRegressor
    tr = b[(b.season < year) & (b.season >= max(2013, year - 6)) & b.snap.notna()]
    m = LGBMRegressor(**features.lgb_params(importance_type="gain")).fit(tr[features.SNAP_X], tr.snap)
    return shares("snaps", "expected snap share", features.SNAP_X, m.feature_importances_)


def player_model(b, stat, year, start=2015):
    """The training rows are those of `players.project`."""
    d = b[players.usable(b, stat)].drop(columns=["allow_f", "allow_s"], errors="ignore").join(players.allowed(b, stat))
    m, c = players.fit(d, stat, d.season.between(max(start, year - 7), year - 1) & d.snap.notna(), importance_type="gain")
    return shares("player", stat, c, m.feature_importances_)


def markdown(t, year, top=8):
    out = [f"# What each model leans on, {year}", "", "Made by `python -m matchup.importance`; do not edit. Every KPI is in [model_importances.csv](model_importances.csv), "
           "and [models.md](models.md) says how to read this.", ""]
    for model, d in t.groupby("model", sort=False):
        out += [f"## {model[0].upper() + model[1:]}", "", f"| Projects | Top {top} KPIs, share of the model |", "| --- | --- |"]
        for stat, x in d.groupby("projects", sort=False):
            best = x.sort_values("share", ascending=False).head(top)
            out.append(f"| {stat.replace('def_', 'defender ').replace('_', ' ')} | " + ", ".join(f"{k} {s:.0%}" for k, s in zip(best.kpi, best.share)) + " |")
        out.append("")
    return "\n".join(out)


def run(f, panel, year):
    t = pd.concat([team_models(f, year), snap_model(panel, year)] + [player_model(panel, s, year) for s in players.STATS])
    t = t.sort_values(["model", "projects", "share"], ascending=[True, True, False], kind="stable")
    DOCS.mkdir(exist_ok=True)
    t.to_csv(DOCS / "model_importances.csv", index=False, lineterminator="\n")
    (DOCS / "model_importances.md").write_text(markdown(t, year), "utf8", newline="\n")
    return t


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--season", type=int, required=True)
    year = a.parse_args().season
    w = pipeline.build(year)
    run(w.teams, w.panel, year)
