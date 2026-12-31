"""The nflverse and Madden tables behind the history, form, injury and reserve parts of the files."""
import os
import urllib.error
from dataclasses import dataclass, field

import pandas as pd

from matchup import data, project

from . import lineup

EXTRA = {"pfr_rush": "pfr_advstats/advstats_week_rush_{y}", "ngs_rush": "nextgen_stats/ngs_rushing", "ngs_rec": "nextgen_stats/ngs_receiving"}
RESERVE = ["RES", "EXE", "SUS"]  # the same statuses the projections leave out


@dataclass
class Tables:
    games: pd.DataFrame     # the season's schedule, with scores once played
    stats: pd.DataFrame     # one row per player and game
    snaps: pd.DataFrame     # one row per player on the field in a game
    roster: pd.DataFrame    # this week's roster, reserve lists included
    injuries: pd.DataFrame  # this week's report
    club: pd.DataFrame      # names and colors by team code
    names: pd.Series        # display name by player id
    rating: pd.Series       # our rating by player id
    units: dict             # {team: {position: place in the league}}
    efficiency: pd.DataFrame  # the model's team form, by team
    madden: pd.DataFrame | None = None
    form: dict = field(default_factory=dict)  # the other sources of form, each with `id` and `game_id`
    depth: pd.DataFrame = field(default_factory=pd.DataFrame)
    practice: pd.DataFrame = field(default_factory=pd.DataFrame)
    practice_observed_at: pd.Timestamp | None = None


def download(season, refresh=False):
    """The sources only the site needs. One that is not published yet is skipped, and its numbers stay empty."""
    for name in EXTRA.values():
        name = name.format(y=season)
        try:
            data._get(f"{data.NFLVERSE}/{name}.parquet", data.DATA / f"{name.split('/')[1]}.parquet", refresh)
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise


def _optional(name):
    return data.read(name) if (data.DATA / f"{name}.parquet").exists() else None


def _roster(season, week):
    r = data.read_seasons("roster_weekly", [season])
    r = r[(r.week == week) & r.gsis_id.notna()].rename(columns={"gsis_id": "player_id"})
    return r.assign(team=data.fix_team(r.team), pos=data.pos_of(r.player_id, r.position).fillna(r.position))


def load(season, week, weekly=None, team_rows=None):
    """`weekly` and `team_rows` are the ratings and team table of a finished model run."""
    games = data.games([season])
    ids = data.id_map()
    pfr = ids.dropna(subset=["pfr_id"]).drop_duplicates("pfr_id", keep=False).set_index("pfr_id").gsis_id
    form = {}
    for key, name in (("pfr_rush", f"advstats_week_rush_{season}"), ("pfr_def", f"advstats_week_def_{season}")):
        d = _optional(name)
        if d is not None:
            if key == "pfr_def" and "team" in d:
                d = d.assign(team=data.fix_team(d.team))
            form[key] = d.assign(id=d.pfr_player_id.map(pfr)).dropna(subset=["id"])
    codes = pd.concat([games[["week", "game_id", c]].rename(columns={c: "team"}) for c in ("home_team", "away_team")])
    for key in ("ngs_rush", "ngs_rec"):
        d = _optional(EXTRA[key].split("/")[1])
        if d is not None:
            d = d[(d.season == season) & d.season_type.isin(["REG", "POST"]) & (d.week > 0)].rename(columns={"player_gsis_id": "id", "team_abbr": "team"})
            form[key] = d.assign(team=data.fix_team(d.team)).merge(codes, on=["week", "team"])
    t = data.read(f"stats_team_week_{season}")
    form["team_stats"] = t.assign(id=data.fix_team(t.team))
    stats = data.player_stats([season])
    form["stats"] = stats.rename(columns={"player_id": "id"})
    i = data.injuries([season])
    practice_file = data.DATA / f"injuries_{season}.parquet"
    with practice_file.open("rb") as snapshot:
        practice = pd.read_parquet(snapshot, columns=["week", "team", "gsis_id", "practice_status"])
        observed = os.fstat(snapshot.fileno()).st_mtime
    practice_observed_at = pd.Timestamp(observed, unit="s", tz="UTC")
    practice = practice[(practice.week == week) & practice.gsis_id.notna()].rename(columns={"gsis_id": "player_id"})
    practice["team"] = data.fix_team(practice.team)
    now = latest = None
    if weekly is not None:
        now = weekly[(weekly.season == season) & (weekly.week <= week)].sort_values("week").drop_duplicates("player_id", keep="last").set_index("player_id").rating
        rows = team_rows[(team_rows.season == season) & (team_rows.week <= week)]
        latest = rows.sort_values("week").drop_duplicates("team", keep="last").set_index("team")
    return Tables(
        games=games, stats=stats, snaps=data.snaps([season]), roster=_roster(season, week), injuries=i[(i.week == week) & i.report_status.notna()],
        club=data.read("teams_colors_logos").drop_duplicates("team_abbr").set_index("team_abbr"), names=ids.set_index("gsis_id").display_name,
        rating=pd.Series(dtype=float) if now is None else now, units={} if now is None else project._unit_ranks(team_rows, season, week).astype(int).to_dict("index"),
        efficiency=pd.DataFrame() if latest is None else latest, madden=_optional(f"madden_{season}"), form=form,
        depth=lineup.depth_source(_optional(f"depth_charts_{season}")), practice=practice, practice_observed_at=practice_observed_at)
