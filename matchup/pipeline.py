"""Run every step in order and keep the results together."""
from dataclasses import dataclass

import pandas as pd

from . import context, data, features, passing, players, ratings, receiving, rushing, teams


@dataclass
class World:
    games: pd.DataFrame      # one row per game
    team_games: pd.DataFrame  # one row per team and game
    before: pd.DataFrame     # each player's skill going into each game played
    weekly: pd.DataFrame     # each rostered player's 0-99 rating by week
    panel: pd.DataFrame      # each rostered player for each game, with everything known before it
    teams: pd.DataFrame      # each team for each game, with everything known before it
    news: pd.DataFrame | None = None  # news tone by team and game, when it has been downloaded


def add_next_week(weekly, tg):
    """Ratings run up to the last result. Carry them to every later week on the schedule."""
    last = weekly.season.max()
    top = weekly[weekly.season == last].week.max()
    end = weekly[(weekly.season == last) & (weekly.week == top)]
    later = sorted(set(tg[(tg.season == last)].week) - set(weekly[weekly.season == last].week))
    return pd.concat([weekly] + [end.assign(week=w) for w in later if w > top], ignore_index=True)


def _pregame_games(games, season, week, now):
    """The selected slate's unstarted games inside the official inactive-list window."""
    upcoming = games.kickoff.gt(now) & games.kickoff.le(now + pd.Timedelta(minutes=90))
    scoreless = games.home_score.isna() & games.away_score.isna()
    return set(games.loc[upcoming & scoreless & games.season.eq(season) & games.week.eq(week), "game_id"])


def build(last_season, inactives=False, line=True, log=print, *, pregame_week=None):
    if inactives and pregame_week is not None:
        raise ValueError("Choose either historical inactives or a pregame week.")
    seasons = range(data.FIRST_SEASON, last_season + 1)
    data.download(last_season)
    every = data.games(range(2005, last_season + 1))  # Elo needs a run-up
    elo = context.elo(every)
    g = every[every.season >= data.FIRST_SEASON].reset_index(drop=True)
    tg = data.team_games(g)
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    pregame = _pregame_games(g, last_season, pregame_week, now) if pregame_week is not None else ()
    pbp, stats, snaps = data.pbp_team(seasons), data.player_stats(seasons), data.snaps(seasons)
    log("ratings")
    perf = ratings.performances(tg, stats, snaps, pbp)
    pri = ratings.priors(data.rosters(seasons), data.madden(seasons))
    before, weekly = ratings.build(perf, pri)
    log("expected snaps")
    b = features.expected_snaps(features.panel(tg, stats, snaps, add_next_week(weekly, tg), pri, inactives, pregame_games=pregame))
    b = features.pick_starters(b, tg, everywhere=inactives, pregame_games=pregame)
    log("team picture")
    st = data.read_seasons("stats_team_week", seasons)
    st["team"] = data.fix_team(st.team)
    st = st.merge(pbp[["game_id", "team"] + [c for c in teams.STATS if c in pbp]], on=["game_id", "team"], how="left")
    news = context.news(tg)
    u = features.units(b)
    u = u.merge(features.quarterback_gap(u, b, tg), on=["game_id", "team"], how="left")
    f = teams.frame(g, tg, st, u, features.team_form(tg, pbp), context.importance(g, elo), context.travel(tg),
                    context.weather(g), context.coaching(tg, pbp), elo, news)
    f = teams.own_form(f, tg)
    f, b = project_teams(f, b, line)
    log("roles")
    b["ypc"] = passing.pulled_rate(b, "rushing_yards", "carries", 250)
    b = rushing.add(receiving.add(passing.add(b), data.id_map()), rushing.roles(seasons))
    return World(g, tg, before, weekly, b, f, news)


def project_teams(f, b, use_line=True, first=2015):
    """Points and team stats two ways (`own_`: without the betting line, `p_`: with it where there is one), then hand them to the players."""
    new = {}
    for s in teams.STATS:
        o = teams.project(f, s, first=first)
        new[f"own_{s}"] = o
        new[f"p_{s}"] = teams.project(f, s, True, first).fillna(o)
    # nothing tested here beats the line for points, so the line is used as it stands
    new["p_points"] = f.mkt_points.fillna(new["own_points"])
    f = pd.concat([f, pd.DataFrame(new)], axis=1)
    opp = f[["game_id", "team", "own_points", "p_points"]].rename(columns={"team": "opp", "own_points": "opp_own_points", "p_points": "opp_p_points"})
    f = f.merge(opp, on=["game_id", "opp"])
    k = "p" if use_line else "own"
    f[f"{k}_tackles"] = players.team_tackles(f, b, k)
    b = players.join_team(b[b.season >= first], f, *((f.p_points, f.opp_p_points) if use_line else (f.own_points, f.opp_own_points)),
                          {s: f[f"{k}_{s}"] for s in set(players.TEAM_TOTAL.values())})
    return f, b
