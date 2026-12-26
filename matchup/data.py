"""Download nflverse files (CC BY 4.0, https://github.com/nflverse) and shape them into tidy tables.

Everything downstream is keyed on (game_id, team) or (game_id, player_id).
"""
import datetime as dt
import io
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
DATA = Path(os.environ.get("MATCHUP_DATA", HERE.parent / "data" / "matchup_cache"))
NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
MADDEN = "https://raw.githubusercontent.com/theedgepredictor/nfl-madden-data/main/data/madden/dataset"
FIRST_SEASON = 2012  # snap counts start in 2013; 2012 stats warm things up
TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "SL": "LA", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}

POS_GROUP = {
    "QB": "QB", "RB": "RB", "HB": "RB", "FB": "RB", "WR": "WR", "TE": "TE",
    "T": "OL", "G": "OL", "C": "OL", "OL": "OL", "OT": "OL", "OG": "OL", "LT": "OL", "RT": "OL", "LG": "OL", "RG": "OL",
    "DE": "ED", "EDGE": "ED", "DT": "DI", "NT": "DI", "DL": "DI",
    "LB": "LB", "OLB": "LB", "ILB": "LB", "MLB": "LB",
    "CB": "CB", "DB": "CB", "S": "S", "FS": "S", "SS": "S", "SAF": "S",
    "K": "K", "PK": "K", "P": "P", "LS": "LS",
}

PFF_GROUP = {"QB": "QB", "HB": "RB", "FB": "RB", "WR": "WR", "TE": "TE", "T": "OL", "G": "OL", "C": "OL",
             "ED": "ED", "DI": "DI", "LB": "LB", "CB": "CB", "S": "S"}

PBP_COLS = ["game_id", "season", "week", "posteam", "defteam", "play_type", "qb_dropback", "rush_attempt", "epa", "success",
            "pass_oe", "xpass", "wp", "down", "ydstogo", "yardline_100", "game_seconds_remaining", "score_differential",
            "yards_gained", "sack", "qb_kneel", "qb_spike", "drive", "fixed_drive", "penalty", "touchdown", "qb_scramble",
            "third_down_converted", "third_down_failed", "drive_inside20", "fixed_drive_result"]


# ---------------------------------------------------------------- download
def _files(seasons):
    out = [("schedules", "games"), ("players", "players"), ("teams", "teams_colors_logos")]
    for y in seasons:
        out += [("stats_player", f"stats_player_week_{y}"), ("stats_team", f"stats_team_week_{y}"),
                ("injuries", f"injuries_{y}"), ("depth_charts", f"depth_charts_{y}"),
                ("weekly_rosters", f"roster_weekly_{y}"), ("pbp", f"play_by_play_{y}"),
                ("snap_counts", f"snap_counts_{y}")]
        if y >= 2018:
            out += [("pfr_advstats", f"advstats_week_def_{y}")]
    return [(f"{NFLVERSE}/{tag}/{name}.parquet", f"{name}.parquet") for tag, name in out]


def _get(url, path, refresh):
    if path.exists() and not refresh:
        return
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=120) as r:
        tmp.write_bytes(r.read())
    tmp.replace(path)


def download(last_season, refresh_current=False):
    """Fetch every file once; with refresh_current, fetch the schedule and the newest season again."""
    DATA.mkdir(parents=True, exist_ok=True)
    jobs = _files(range(FIRST_SEASON, last_season + 1))
    fresh = {"games.parquet", "players.parquet"}
    for old in DATA.glob("madden_*.parquet") if refresh_current else []:
        old.unlink()  # past seasons get corrected too; madden() downloads what is missing
    with ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda j: _get(j[0], DATA / j[1], refresh_current and (j[1] in fresh or str(last_season) in j[1])), jobs))


def read(name, columns=None):
    return pd.read_parquet(DATA / f"{name}.parquet", columns=columns)


def read_seasons(prefix, seasons, columns=None):
    frames = [read(f"{prefix}_{y}", columns) for y in seasons if (DATA / f"{prefix}_{y}.parquet").exists()]
    return pd.concat(frames, ignore_index=True)


def fix_team(s):
    return s.replace(TEAM_FIX)


# ---------------------------------------------------------------- tables
def games(seasons):
    g = read("games")
    g = g[g.season.isin(list(seasons))].copy()
    for c in ("home_team", "away_team"):
        g[c] = fix_team(g[c])
    g["kickoff"] = pd.to_datetime(g.gameday + " " + g.gametime.fillna("13:00"))  # US Eastern
    g["neutral"] = (g.location == "Neutral").astype(int)
    g["playoff"] = (g.game_type != "REG").astype(int)
    return g.sort_values(["kickoff", "game_id"]).reset_index(drop=True)


def team_games(g):
    """Two rows per game, one from each team's side."""
    sides = []
    for me, opp, sign in (("home", "away", 1), ("away", "home", -1)):
        d = pd.DataFrame({
            "game_id": g.game_id, "season": g.season, "week": g.week, "kickoff": g.kickoff, "playoff": g.playoff,
            "team": g[f"{me}_team"], "opp": g[f"{opp}_team"], "home": int(me == "home") * (1 - g.neutral),
            "is_home_side": int(me == "home"), "neutral": g.neutral, "div_game": g.div_game,
            "points": g[f"{me}_score"], "opp_points": g[f"{opp}_score"],
            "rest": g[f"{me}_rest"], "opp_rest": g[f"{opp}_rest"], "coach": g[f"{me}_coach"],
            "actual_qb": g[f"{me}_qb_id"], "stadium_id": g.stadium_id, "roof": g.roof, "surface": g.surface,
            "spread": g.spread_line * sign, "total_line": g.total_line,  # spread > 0: this team is favored
        })
        sides.append(d)
    t = pd.concat(sides, ignore_index=True).sort_values(["kickoff", "game_id", "is_home_side"]).reset_index(drop=True)
    t["mkt_points"] = (t.total_line + t.spread) / 2
    t["margin"] = t.points - t.opp_points
    return t


def pbp_team(seasons):
    """Per team and game: efficiency, tempo and the coach's choices (pass lean, fourth downs)."""
    f = DATA / "pbp_team_v2.parquet"  # a new name whenever the columns change, so an old copy is never read
    newest = max((DATA / f"play_by_play_{y}.parquet").stat().st_mtime for y in seasons)
    if f.exists() and f.stat().st_mtime > newest:
        old = pd.read_parquet(f)
        if set(seasons) <= set(old.game_id.str[:4].astype(int)):
            return old
    with ThreadPoolExecutor(4) as ex:
        parts = list(ex.map(_pbp_season, seasons))
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(f)
    return out


def _pbp_season(y):
    p = read(f"play_by_play_{y}", PBP_COLS)
    p["posteam"], p["defteam"] = fix_team(p.posteam), fix_team(p.defteam)
    k = ["game_id", "posteam"]
    sc = p[p.play_type.isin(["pass", "run"]) & p.epa.notna()].copy()
    db = sc[sc.qb_dropback == 1]
    ru = sc[sc.qb_dropback == 0]
    out = pd.DataFrame({
        "plays": sc.groupby(k).size(), "off_success": sc.groupby(k).success.mean(),
        "dropbacks": db.groupby(k).size(), "pass_epa": db.groupby(k).epa.mean(), "rush_epa": ru.groupby(k).epa.mean(),
        "proe": sc.groupby(k).pass_oe.mean() / 100,
    })
    # tempo: game seconds used per play while the score is close
    c = p[p.wp.between(.2, .8) & p.play_type.isin(["pass", "run"])].sort_values(["game_id", "game_seconds_remaining"], ascending=[True, False])
    gap = c.game_seconds_remaining - c.groupby(["game_id", "posteam", "fixed_drive"]).game_seconds_remaining.shift(-1)
    c = c.assign(gap=gap.where(gap.between(1, 60)))
    out["sec_per_play"] = c.groupby(k).gap.mean()
    # fourth downs a coach could reasonably go for: short, past own 40, game still open
    f4 = p[(p.down == 4) & (p.ydstogo <= 4) & (p.yardline_100 <= 60) & p.wp.between(.05, .95)
           & p.play_type.isin(["pass", "run", "punt", "field_goal"])]
    out["go_n"] = f4.groupby(k).size()
    out["go_y"] = f4[f4.play_type.isin(["pass", "run"])].groupby(k).size()
    out[["go_n", "go_y"]] = out[["go_n", "go_y"]].fillna(0)
    out["pass_rate"] = (out.dropbacks / out.plays).fillna(0)
    third = p[(p.third_down_converted == 1) | (p.third_down_failed == 1)]
    out["third_down_rate"] = third.groupby(k).third_down_converted.mean()
    # a red zone trip is a drive with a snap inside the 20; it scores when the offense ends it with a touchdown
    trip = p[p.drive_inside20 == 1].groupby(k + ["fixed_drive"]).fixed_drive_result.first().eq("Touchdown").groupby(level=k)
    out["red_zone_trips"], out["red_zone_tds"] = trip.size(), trip.sum()
    out[["red_zone_trips", "red_zone_tds"]] = out[["red_zone_trips", "red_zone_tds"]].fillna(0)
    return out.reset_index().rename(columns={"posteam": "team"})


def player_stats(seasons):
    s = read_seasons("stats_player_week", seasons)
    s["team"], s["opponent_team"] = fix_team(s.team), fix_team(s.opponent_team)
    return s[s.player_id.notna()]


def id_map():
    p = read("players", ["gsis_id", "pfr_id", "display_name", "position", "draft_pick", "rookie_season", "birth_date", "pff_position"])
    p = p[p.gsis_id.notna()].drop_duplicates("gsis_id")
    p["pos"] = p.pff_position.map(PFF_GROUP).fillna(p.position.map(POS_GROUP))  # tells pass rushers from linebackers
    return p


def pos_of(player_id, listed=None):
    """One position group per player, from the player table, else from how the file lists them."""
    pos = player_id.map(id_map().set_index("gsis_id").pos)
    return pos if listed is None else pos.fillna(listed.map(POS_GROUP))


def snaps(seasons):
    s = read_seasons("snap_counts", seasons)
    m = id_map().dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    s["player_id"] = s.pfr_player_id.map(m)
    s["team"] = fix_team(s.team)
    s = s[s.player_id.notna()]
    return s.drop_duplicates(["game_id", "player_id"])[
        ["game_id", "player_id", "team", "offense_snaps", "offense_pct", "defense_snaps", "defense_pct"]]


def injuries(seasons):
    i = read_seasons("injuries", seasons)
    i["team"] = fix_team(i.team)
    i = i[i.gsis_id.notna()].rename(columns={"gsis_id": "player_id"})
    return i.drop_duplicates(["season", "week", "team", "player_id"], keep="last")[
        ["season", "week", "team", "player_id", "report_status", "report_primary_injury", "practice_status"]]


def rosters(seasons):
    r = read_seasons("roster_weekly", seasons, ["season", "week", "team", "gsis_id", "full_name", "position",
                                                 "depth_chart_position", "status", "years_exp", "birth_date", "draft_number"])
    r["team"] = fix_team(r.team)
    for c in ("draft_number", "years_exp"):  # text in some seasons
        r[c] = pd.to_numeric(r[c], errors="coerce")
    r = r[r.gsis_id.notna()].rename(columns={"gsis_id": "player_id"})
    r["pos"] = pos_of(r.player_id, r.position)
    order = r.status.map({"ACT": 0, "INA": 1, "RES": 2}).fillna(3)
    r = r.assign(_o=order).sort_values("_o").drop_duplicates(["season", "week", "player_id"]).drop(columns="_o")
    return r[r.pos.notna()].reset_index(drop=True)


def depth(tg):
    """Depth chart rank before each game: weekly files to 2024, dated snapshots from 2025."""
    out = []
    for y in sorted(tg.season.unique()):
        d = read(f"depth_charts_{y}")
        t = tg[tg.season == y]
        if "dt" not in d:
            d = d.rename(columns={"club_code": "team", "gsis_id": "player_id"})
            d["rank"] = pd.to_numeric(d.depth_team, errors="coerce")
            d["team"] = fix_team(d.team)
            d = d[d.formation.isin(["Offense", "Defense"])]
            m = t[["game_id", "week", "team"]].merge(d[["week", "team", "player_id", "rank"]], on=["week", "team"])
        else:
            d = d.rename(columns={"gsis_id": "player_id", "pos_rank": "rank"})
            d["team"] = fix_team(d.team)
            d = d[~d.pos_abb.isin(["KR", "PR", "H", "P", "LS"])]
            d["dt"] = pd.to_datetime(d.dt).dt.tz_localize(None)
            snap = d[["team", "dt"]].drop_duplicates().sort_values("dt")
            a = t[["game_id", "team", "kickoff"]].sort_values("kickoff").copy()
            a["cut"] = a.kickoff.astype(snap.dt.dtype)  # Eastern read as UTC: always a few hours before kickoff
            a = pd.merge_asof(a, snap, left_on="cut", right_on="dt", by="team")
            m = a.merge(d[["team", "dt", "player_id", "rank"]], on=["team", "dt"])
        out.append(m[["game_id", "team", "player_id", "rank"]])
    o = pd.concat(out, ignore_index=True)
    o = o[o.player_id.notna()].sort_values("rank")
    return o.drop_duplicates(["game_id", "player_id"]).reset_index(drop=True)


def madden(seasons):
    """Launch ratings by season and player. The only place that reads Madden, so it is easy to repoint."""
    frames = []
    for y in seasons:
        f = DATA / f"madden_{y}.parquet"
        if not f.exists():
            try:
                _get(f"{MADDEN}/{y}.parquet", f, False)
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    raise
                continue  # season not published yet: ratings carry over instead
        d = pd.read_parquet(f)
        # Estimates count as missing. Files that do not mark them have fractions there, and Madden itself rates in whole numbers
        d = d[d.rating_source == "madden" if "rating_source" in d else d.overallrating % 1 == 0]
        frames.append(d[["player_id", "season", "overallrating"]].dropna(subset=["player_id"]).drop_duplicates("player_id"))
    return pd.concat(frames, ignore_index=True).rename(columns={"overallrating": "madden"})


# ---------------------------------------------------------------- weather
METEO = "hourly=temperature_2m,wind_speed_10m,precipitation&temperature_unit=fahrenheit&wind_speed_unit=mph&timezone=America%2FNew_York"


def _meteo(host, lat, lon, start, end):
    u = f"https://{host}?latitude={lat}&longitude={lon}&start_date={start}&end_date={end}&{METEO}"
    for wait in (15, 45, None):  # the free service refuses bursts; the caller handles a last refusal
        try:
            r = urllib.request.urlopen(u, timeout=120)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or wait is None:
                raise
            time.sleep(wait)
    with r:
        h = pd.read_json(io.StringIO(r.read().decode()), typ="series")["hourly"]
    return pd.DataFrame({"hour": pd.to_datetime(h["time"]), "temp": h["temperature_2m"],
                         "wind": h["wind_speed_10m"], "precip": h["precipitation"]})
