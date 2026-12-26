"""Candidate inputs to the pregame points model."""
from functools import lru_cache

import numpy as np
import pandas as pd

from matchup import data, features
from . import tables

KEY = ["game_id", "team"]
PLAY = ["game_id", "play_id", "posteam", "defteam", "play_type", "epa", "wp", "down", "score_differential",
        "qtr", "home_team", "total_home_score", "total_away_score", "penalty", "penalty_team", "penalty_type",
        "fumble", "fumble_forced", "fumble_lost", "fumbled_1_team", "interception", "special_teams_play",
        "fumble_out_of_bounds", "pass_defense_1_player_id", "fixed_drive", "drive_start_transition",
        "yardline_100", "return_yards", "game_seconds_remaining"]
PAIRS = {"script": "script", "lead": "trail", "trail": "lead", "open_game": "open_game",
         "late_down": "late_down", "fumbles": "forced", "lost": "lost", "picks": "picks",
         "defended": "defended", "short_field": "short_field", "fourth_quarter": "fourth_quarter"}
GAME_COLS = {*KEY, "season", *PAIRS, *(c + "_def" for c in PAIRS), "kicks", "careless", "flags",
             "half", "regulation", "recovery_luck", "pace_when_ahead", "ahead_plays", "plays"}
PROCEDURE = (r"false start|delay of game|off[ -]?side|neutral zone|encroachment|illegal (?:formation|shift|motion)"
             r"|too many (?:men|players)|12 (?:men|players)")


def _season(y):
    p = data.read(f"play_by_play_{y}", PLAY).sort_values(["game_id", "play_id"])
    for c in ("posteam", "defteam", "home_team", "penalty_team", "fumbled_1_team"):
        p[c] = data.fix_team(p[c])
    d = p[p.play_type.isin(["pass", "run"]) & p.epa.notna()]
    k = [d.game_id, d.posteam]
    first = d.groupby(k).cumcount() < 15
    avg = d.epa.groupby(k).mean()

    def value(mask):
        return d.epa.where(mask).groupby(k).mean()

    picks = p.interception.eq(1)
    lost = picks | p.fumble_lost.eq(1)
    kick = p.special_teams_play.eq(1) | p.play_type.isin(["kickoff", "punt", "field_goal", "extra_point"])
    side = [p.game_id, p.posteam]
    defended = picks | (p.play_type.eq("pass") & p.pass_defense_1_player_id.notna())
    live = p.fumble.eq(1) & ~p.fumble_out_of_bounds.eq(1)
    # on a muffed punt the team that dropped it is not the one listed with the ball
    recovery = (.5 - p.fumble_lost).where(live, 0) * np.where(p.fumbled_1_team.fillna(p.posteam) == p.posteam, 1, -1)
    by_drive = k + [d.fixed_drive]
    drive = d.groupby(by_drive)
    # Skip clock stops between a change of possession and the first snap.
    events = kick | lost | p.play_type.isin(["pass", "run"])
    returned = kick & p.return_yards.gt(0)
    after = (lost | returned)[events].groupby(p.game_id).shift(fill_value=False)
    start = after.loc[d.index] | d.drive_start_transition.isin(["INT", "INTERCEPTION", "FUMBLE", "DOWNS"])
    short = drive.yardline_100.transform("first").lt(40) & start.groupby(by_drive).transform("first")
    seconds = -drive.game_seconds_remaining.diff()
    ahead = d.score_differential >= 8
    close = d.qtr.eq(4) & d.score_differential.abs().le(8)
    a = pd.DataFrame({
        "opp": d.defteam.groupby(k).first(),
        "script": value(first) - value(~first),
        "lead": value(d.score_differential >= 8) - avg,
        "trail": value(d.score_differential <= -8) - avg,
        "open_game": value(d.wp.between(.05, .95)),
        "late_down": value(d.down.isin([3, 4])) - value(d.down.isin([1, 2])),
        "fumbles": d.fumble.eq(1).groupby(k).mean(),
        "forced": d.fumble_forced.eq(1).groupby(k).mean(),
        "lost": p.epa.where(lost, 0).groupby(side).sum(),
        "kicks": p.epa.where(kick, 0).groupby(side).sum(),
        "picks": picks.groupby(side).sum(),
        "defended": defended.groupby(side).sum(),
        "recovery_luck": recovery.groupby(side).sum(),
        "short_field": d.epa.where(short, 0).groupby(k).sum(),
        "pace_when_ahead": seconds.where(ahead).groupby(k).mean() - seconds.where(~ahead).groupby(k).mean(),
        "ahead_plays": d.score_differential.gt(0).groupby(k).sum(),
        "plays": d.groupby(k).size(),
        "fourth_quarter": value(close) - value(d.qtr < 4),
    }).dropna(subset=["opp"]).rename_axis(KEY).reset_index()
    b = a.drop(columns="opp").rename(columns={"team": "opp"}).set_index(["game_id", "opp"])
    other = b.reindex(pd.MultiIndex.from_frame(a[["game_id", "opp"]])).reset_index(drop=True)
    # The defense is ahead when the offense it faces is behind.
    for c, opposite in PAIRS.items():
        a[f"{c}_def"] = other[opposite] if c in ("fumbles", "picks", "defended") else -other[opposite]
    a["kicks"] -= other.kicks
    a["recovery_luck"] -= other.recovery_luck
    procedural = p.penalty.eq(1) & p.penalty_type.str.contains(PROCEDURE, case=False, na=False)
    flags = p[procedural].groupby(["game_id", "penalty_team"]).size().rename_axis(KEY)
    a["careless"] = flags.reindex(pd.MultiIndex.from_frame(a[KEY]), fill_value=0).to_numpy()
    a["flags"] = a.game_id.map(p.penalty.eq(1).groupby(p.game_id).sum())
    sign = np.where(a.team == a.game_id.map(p.groupby("game_id").home_team.first()), 1, -1)
    diff = p.total_home_score - p.total_away_score
    for q, col in [(2, "half"), (4, "regulation")]:
        a[col] = sign * a.game_id.map(diff[p.qtr <= q].groupby(p.game_id).last())
    return a.drop(columns=["opp", "forced"]).assign(season=y)


@lru_cache(maxsize=1)
def _games():
    path = tables.CACHE / "idea_games.parquet"
    years = range(data.FIRST_SEASON, 2027)
    old = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    if not GAME_COLS.issubset(old):
        old = pd.DataFrame(columns=["season"])
    stamp = path.stat().st_mtime if path.exists() else 0
    cached = set(old.season)
    todo = [y for y in years if y not in cached or
            (data.DATA / f"play_by_play_{y}.parquet").stat().st_mtime > stamp]
    if todo:
        parts = [_season(y) for y in todo]
        if not old.empty:
            parts.append(old[~old.season.isin(todo)])
        old = pd.concat(parts, ignore_index=True)
        old.to_parquet(path, index=False)
    # Include the next game even before it has any plays.
    g = data.games(years)
    schedule = data.team_games(g)[KEY + ["kickoff"]].join(g.set_index("game_id").referee, on="game_id")
    return schedule.merge(old, on=KEY, how="left")


def _past(d, cols, by="team", half=8, prior=4, exposure=None):
    """A zero prior weighs as much as a fixed number of recent games."""
    d = d.sort_values("kickoff").reset_index(drop=True)
    prev = d.groupby(by)[cols].shift()

    def sums(x):
        return x.groupby(d[by], sort=False).ewm(halflife=half).sum().droplevel(0)

    counts = prev.notna().astype(float)
    if exposure:
        counts = counts.mul(d.groupby(by)[exposure].shift().fillna(0), axis=0)
    avg = sums(prev.fillna(0)) / (prior + sums(counts))
    return d[KEY].join(avg)


def _pair(f, col):
    return f[KEY].merge(_past(_games(), [col, col + "_def"]), on=KEY, how="left")


def script_edge(f):
    return _pair(f, "script")


def lead_keep(f):
    return _pair(f, "lead")


def trail_fight(f):
    return _pair(f, "trail")


def pace_when_ahead(f):
    return f[KEY].merge(_past(_games(), ["pace_when_ahead"]), on=KEY, how="left")


def comfort(f):
    # Give the prior four games of about 60 plays each.
    d = _games().rename(columns={"ahead_plays": "comfort"})
    return f[KEY].merge(_past(d, ["comfort"], prior=240, exposure="plays"), on=KEY, how="left")


def _projection(f):
    return f.own_points - f.opp_own_points


def second_half(f):
    d = f[KEY + ["season", "kickoff"]].assign(projection=_projection(f))
    d = d.merge(_games()[KEY + ["half", "regulation"]], on=KEY, how="left")
    x = d[["half", "projection"]].astype(float)
    y = d.regulation - d.half
    d["second_half"] = np.nan
    for season in sorted(d.season.unique())[1:]:
        train = (d.season < season) & x.notna().all(axis=1) & y.notna()
        if train.any():
            # Each game has both signs, so the intercept is zero.
            coef = np.linalg.lstsq(x[train], y[train].astype(float), rcond=None)[0]
            now = d.season == season
            d.loc[now, "second_half"] = y[now] - x[now] @ coef
    return _past(d, ["second_half"])


def settled_free_form(f):
    return _pair(f, "open_game")


def coach_vs_model(f):
    d = f[KEY + ["coach", "kickoff"]].assign(coach_vs_model=f.margin - _projection(f))
    return _past(d, ["coach_vs_model"], by="coach", half=48, prior=30)


def _staff(f):
    cols = KEY + ["season", "week", "kickoff", "coach", "points", "actual_qb"]
    earlier = data.games(range(data.FIRST_SEASON, tables.FIRST))
    return pd.concat([data.team_games(earlier)[cols], f[cols]], ignore_index=True).sort_values("kickoff")


def coach_qb_time(f):
    # Count actual starts in the past, but look them up with today's expected starter.
    d = f[KEY + ["kickoff", "coach", "qb_id"]].sort_values("kickoff")
    history = _staff(f)
    starts = history.loc[history.points.notna(), ["kickoff", "coach", "actual_qb"]].dropna()
    starts = starts.rename(columns={"actual_qb": "qb_id"})
    pair = ["coach", "qb_id"]
    starts["coach_qb_time"] = np.log1p(starts.groupby(pair).cumcount() + 1)
    out = pd.merge_asof(d.dropna(subset=pair), starts, on="kickoff", by=pair, allow_exact_matches=False)
    return d[KEY].merge(out[KEY + ["coach_qb_time"]], on=KEY, how="left").fillna(0)


def coach_time(f):
    d = _staff(f)
    change = d.coach.ne(d.groupby("team").coach.shift()).fillna(True)
    played = d.points.notna().astype(int)
    count = played.groupby([d.team, change.groupby(d.team).cumsum()]).cumsum() - played
    return f[KEY].merge(d[KEY].assign(coach_time=np.log1p(count)), on=KEY, how="left")


def coach_first_year_weeks(f):
    d = _staff(f)
    first = d.groupby(["team", "coach"]).season.cummin()
    weight = (d.season == first) * .5 ** ((d.week - 1) / 4)
    return f[KEY].merge(d[KEY].assign(coach_first_year_weeks=weight), on=KEY, how="left")


def fourth_quarter(f):
    return _pair(f, "fourth_quarter")


def careless(f):
    return f[KEY].merge(_past(_games(), ["careless"]), on=KEY, how="left")


def fumble_care(f):
    return _pair(f, "fumbles")


def _players(f, cols, positions):
    p = pd.read_parquet(tables.CACHE / "players.parquet", columns=KEY + ["player_id", "pos"] + cols,
                        filters=[("pos", "in", positions)])
    games = f[KEY + ["season", "week", "kickoff"]].sort_values("kickoff")
    games["game"] = games.groupby("team").cumcount()
    return games.merge(p, on=KEY).drop_duplicates(KEY + ["player_id"])


def _after_absence(p, missed):
    # Count team games, including gaps where the player was off the roster.
    by = [p.team, p.player_id]
    last = p.game.where(~missed).groupby(by).ffill().groupby(by).shift()
    return p.game - last >= 3


def first_back(f):
    p = _players(f, ["snap", "hurt", "status", "exp_snap"], features.OFF + features.DEF)
    out = p.hurt.ge(2) | p.status.isin(["RES", "IR", "PUP", "NFI"])
    p["usual"] = p.snap.where(p.snap > 0)
    regular = features._ew(p, ["usual"], "player_id", 6, "").usual >= .5
    back = regular & ~out & _after_absence(p, out & p.snap.fillna(0).eq(0))
    p["unit"] = np.where(p.pos.isin(features.OFF), "first_back", "first_back_def")
    p["back"] = p.exp_snap.where(back, 0)
    g = p.groupby(KEY + ["unit"])
    share = (g.back.sum() / g.exp_snap.sum().replace(0, np.nan)).unstack("unit")
    return f[KEY].join(share.reindex(columns=["first_back", "first_back_def"]), on=KEY).fillna(0)


def qb_first_back(f):
    p = _players(f, ["snap"], ["QB"])
    p["qb_first_back"] = _after_absence(p, p.snap.fillna(0).eq(0)).astype(float)
    qb = p.rename(columns={"player_id": "qb_id"}).set_index(KEY + ["qb_id"])
    return f[KEY + ["qb_id"]].join(qb.qb_first_back, on=KEY + ["qb_id"]).drop(columns="qb_id").fillna(0)


def snaps_back(f):
    p = _players(f, ["snap"], features.OFF + features.DEF)
    p["unit"] = np.where(p.pos.isin(features.OFF), "back_off", "back_def")
    by = ["team", "season", "unit"]
    past = p.groupby(by + ["player_id"]).snap.sum().reset_index()
    past["season"] += 1
    total = past.groupby(by).snap.sum()
    back = p.drop(columns="snap").merge(past, on=by + ["player_id"], how="left")
    back["total"] = total.reindex(pd.MultiIndex.from_frame(back[by])).to_numpy()
    g = back.groupby(KEY + ["unit"])
    share = (g.snap.sum() / (g.total.first() + 11)).unstack("unit")
    out = f[KEY].join(share.reindex(columns=["back_off", "back_def"]), on=KEY)
    out[["back_off", "back_def"]] = out[["back_off", "back_def"]].mul(.5 ** ((f.week - 1) / 6), axis=0)
    return out


def form_kept(f):
    """Last season's level counts for more when the players who built it are still here. Uses the level each team starts the season with."""
    d = f[KEY + ["season", "week", "kickoff", "off_points", "def_points"]].merge(snaps_back(f), on=KEY)
    start = d.sort_values("kickoff").groupby(["team", "season"])[["off_points", "def_points"]].transform("first")
    fade = .5 ** ((d.week - 1) / 6)  # already inside the shares
    return d[KEY].assign(form_kept=(d.back_off - .6 * fade) * start.off_points, form_kept_def=(d.back_def - .6 * fade) * start.def_points)


def form_new_coach(f):
    """The same for the head coach: how much of last season's level belongs to a staff that has left."""
    d = f[KEY + ["season", "week", "kickoff", "coach", "off_points", "def_points"]].sort_values("kickoff")
    g = d.groupby(["team", "season"])
    start = g[["off_points", "def_points"]].transform("first")
    before = g.coach.last().groupby("team").shift().rename("before").reset_index()
    d["before"] = d.merge(before, on=["team", "season"], how="left").before.to_numpy()
    new = (d.before.notna() & d.before.ne(d.coach)) * .5 ** ((d.week - 1) / 6)
    return d[KEY].assign(form_new_coach=new * start.off_points, form_new_coach_def=new * start.def_points)


def back_and_coach(f):
    return snaps_back(f).merge(coach_vs_model(f), on=KEY)


def line_together(f):
    p = _players(f, ["snap", "exp_snap"], ["OL"])
    top = p[p.groupby(KEY).exp_snap.rank(ascending=False, method="first") <= 5]
    by = ["team", "game"]
    snaps = p.set_index(by + ["player_id"]).snap
    total = p.groupby(by).snap.sum()
    same, all_snaps = 0, 0
    for lag in range(1, 5):
        prev = top.assign(game=top.game - lag)
        weight = .5 ** ((lag - 1) / 4)
        same += weight * prev.join(snaps.rename("old"), on=by + ["player_id"]).groupby(KEY).old.sum()
        all_snaps += weight * prev.join(total.rename("all_snaps"), on=by).groupby(KEY).all_snaps.first().fillna(0)
    return f[KEY].join((same / (all_snaps + 2.5)).rename("line_together"), on=KEY)


def churn(f):
    p = _players(f, ["exp_snap"], features.OFF + features.DEF)
    by = [p.team, p.player_id]
    joined = p.game.groupby(by).diff().ne(1)
    since = p.game - p.game.where(joined).groupby(by).ffill()
    p["new"] = p.exp_snap.where(since <= 4, 0)
    g = p.groupby(KEY)
    # The opening roster in the cache has no known arrival dates.
    share = (g.new.sum() / g.exp_snap.sum().replace(0, np.nan)).where(g.game.first() > 4)
    return f[KEY].join(share.rename("churn"), on=KEY)


def _two_years(d, col, prior):
    out = d[KEY].copy()
    out[col] = np.nan
    for year in d.season.unique():
        past = d[d.season.between(year - 2, year - 1)].sort_values("kickoff")
        w = .5 ** (past.groupby("team").cumcount(ascending=False) / 32)
        num = (past[col] * w).groupby(past.team).sum()
        den = w.where(past[col].notna()).groupby(past.team).sum()
        now = d.season == year
        out.loc[now, col] = d.team[now].map(num / (den + prior))
    return out


def injury_record(f):
    p = _players(f, ["snap", "hurt"], features.OFF + features.DEF)
    p["usual"] = p.snap.where(p.snap > 0)
    usual = features._ew(p, ["usual"], "player_id", 6, "").usual
    regular = usual.where((usual >= .5) & p.snap.notna())
    by = [p.game_id, p.team]
    missed = (regular - p.snap).clip(lower=0).where(p.hurt > 0, 0)
    share = missed.groupby(by).sum() / regular.groupby(by).sum().replace(0, np.nan)
    d = f[KEY + ["season", "kickoff"]].join(share.rename("injury_record"), on=KEY)
    return _two_years(d, "injury_record", 4)


def franchise_vs_model(f):
    d = f[KEY + ["season", "kickoff"]].assign(franchise_vs_model=f.margin - _projection(f))
    return _two_years(d, "franchise_vs_model", 16)


def turnover_luck(f):
    return _pair(f, "lost")


def pick_luck(f):
    d = _games().copy()
    past = d.groupby("season")[["picks", "defended"]].sum().cumsum().shift()
    rate = d.season.map(past.picks / past.defended.replace(0, np.nan))
    for side in ("", "_def"):
        d["pick_luck" + side] = d["picks" + side] - rate * d["defended" + side]
    return f[KEY].merge(_past(d, ["pick_luck", "pick_luck_def"]), on=KEY, how="left")


def recovery_luck(f):
    return f[KEY].merge(_past(_games(), ["recovery_luck"]), on=KEY, how="left")


def short_field(f):
    return _pair(f, "short_field")


def late_down_luck(f):
    return _pair(f, "late_down")


def kick_strength(f):
    return f[KEY].merge(_past(_games(), ["kicks"]), on=KEY, how="left")


def recent_vs_model(f):
    d = f[KEY + ["kickoff"]].assign(miss=f.margin - _projection(f)).sort_values("kickoff")
    g = d.groupby("team").miss
    last = pd.concat([g.shift(i) for i in range(1, 5)], axis=1)
    weights = .5 ** (np.arange(4) / 4)
    return d[KEY].assign(recent_vs_model=(last.fillna(0) @ weights) / (last.notna() @ weights + 2))


def referee_flags(f):
    d = _games().drop_duplicates("game_id").rename(columns={"flags": "referee_flags"})
    avg = _past(d.dropna(subset=["referee"]), ["referee_flags"], by="referee", half=32, prior=8)
    return f[KEY].join(avg.set_index("game_id").referee_flags, on="game_id")


def _noise(f, seed):
    d = f[KEY + ["kickoff"]].sort_values(["kickoff"] + KEY)
    return d[KEY].assign(**{f"noise_{seed}": np.random.default_rng(seed).standard_normal(len(d))})


def noise_1(f):
    return _noise(f, 1)


def noise_2(f):
    return _noise(f, 2)


def noise_3(f):
    return _noise(f, 3)


SCRIPT = "Game script"
STAFF = "Coaching staff"
ORG = "Organization"
LUCK = "Luck that should fade"


def _idea(build, name, group, why, *cols):
    return dict(name=name, group=group, why=why, columns=list(cols) or [build.__name__], build=build)


IDEAS = {
    "script_edge": _idea(script_edge, "Opening plays", SCRIPT,
                         "A well prepared team may do better on the first 15 plays than on the rest.", "script", "script_def"),
    "lead_keep": _idea(lead_keep, "Holding a lead", SCRIPT,
                       "Some teams may give up less ground when protecting a lead of eight points or more.", "lead", "lead_def"),
    "trail_fight": _idea(trail_fight, "Playing from behind", SCRIPT,
                         "Some teams may find better ways to score when down by eight or more.", "trail", "trail_def"),
    "pace_when_ahead": _idea(pace_when_ahead, "Pace with a lead", SCRIPT,
                             "Teams that slow down when up by eight or more may leave fewer plays for both sides."),
    "comfort": _idea(comfort, "Share of plays with a lead", SCRIPT,
                     "Playing with a lead can make the running game and defense look stronger."),
    "second_half": _idea(second_half, "Second half adjustments", SCRIPT,
                         "Good adjustments may beat what the halftime score and pregame forecast suggest."),
    "settled_free_form": _idea(settled_free_form, "Plays while the game is open", SCRIPT,
                               "Plays with both teams still in contention may tell us more about their strength.", "open_game", "open_game_def"),
    "coach_vs_model": _idea(coach_vs_model, "Coach against the forecast", STAFF,
                            "The model may consistently miss part of what a head coach adds."),
    "coach_qb_time": _idea(coach_qb_time, "Coach and quarterback experience", STAFF,
                           "A quarterback familiar with the coach may run the offense more smoothly."),
    "coach_time": _idea(coach_time, "Time in charge", STAFF,
                        "A team may improve as it learns its coach's system."),
    "coach_first_year_weeks": _idea(coach_first_year_weeks, "Early weeks under a new coach", STAFF,
                                    "The cost of learning a new system may fade every week."),
    "fourth_quarter": _idea(fourth_quarter, "Close fourth quarters", STAFF,
                            "Some teams may play better late in a close game than they did earlier.",
                            "fourth_quarter", "fourth_quarter_def"),
    "careless": _idea(careless, "Procedural penalties", STAFF,
                      "Repeated mistakes before the snap may cost a team drives."),
    "fumble_care": _idea(fumble_care, "Fumbles and forced fumbles", STAFF,
                         "Losing control of the ball may repeat more often than losing possession.", "fumbles", "fumbles_def"),
    "snaps_back": _idea(snaps_back, "Returning players", ORG,
                        "Players who shared the field last season may work better together early on.", "back_off", "back_def"),
    "first_back": _idea(first_back, "Regulars back after an absence", ORG,
                        "Regulars may need a game to get up to speed after missing two or more games.",
                        "first_back", "first_back_def"),
    "qb_first_back": _idea(qb_first_back, "Quarterback back after an absence", ORG,
                           "A quarterback who missed several games may be out of sync with his receivers."),
    "form_kept": _idea(form_kept, "Last season's level, by who came back", ORG,
                       "Last season's form should count for less when the players who built it have left.", "form_kept", "form_kept_def"),
    "form_new_coach": _idea(form_new_coach, "Last season's level under a new coach", ORG,
                            "Last season's form should count for less when the staff that built it has left.", "form_new_coach", "form_new_coach_def"),
    "back_and_coach": _idea(back_and_coach, "Returning players and coach together", ORG,
                            "The betting line already reflects both of these and our number does not.", "back_off", "back_def", "coach_vs_model"),
    "line_together": _idea(line_together, "Offensive line continuity", ORG,
                           "Linemen who have played together lately may miss fewer blocks."),
    "churn": _idea(churn, "New arrivals", ORG,
                   "New players may need time to learn their roles."),
    "injury_record": _idea(injury_record, "Time lost to injury", ORG,
                           "Teams that often lose regulars to injury may have to rely on backups again."),
    "franchise_vs_model": _idea(franchise_vs_model, "Team against the forecast", ORG,
                                "A team may have strengths that the model misses across seasons."),
    "turnover_luck": _idea(turnover_luck, "Points from turnovers", LUCK,
                           "A few costly turnovers can distort how strong a team looks.", "lost", "lost_def"),
    "pick_luck": _idea(pick_luck, "Interceptions on defended passes", LUCK,
                       "An unusual share of defended passes may have turned into interceptions.", "pick_luck", "pick_luck_def"),
    "recovery_luck": _idea(recovery_luck, "Fumble recoveries", LUCK,
                           "A team that fell on most of the loose balls may be less lucky next time."),
    "short_field": _idea(short_field, "Points from short fields", LUCK,
                         "Turnovers and long returns can give an offense easy chances to score.", "short_field", "short_field_def"),
    "late_down_luck": _idea(late_down_luck, "Third and fourth downs", LUCK,
                            "Unusual success on late downs may fade toward early down performance.", "late_down", "late_down_def"),
    "kick_strength": _idea(kick_strength, "Kicks and returns", LUCK,
                           "Big returns and missed kicks may have tipped recent scores.", "kicks"),
    "recent_vs_model": _idea(recent_vs_model, "Last four games against the forecast", LUCK,
                             "A short run of surprising results may flatter a team or sell it short."),
    "referee_flags": _idea(referee_flags, "Referee penalty rate", LUCK,
                           "Officials who call more penalties may change how much both teams score."),
    **{fn.__name__: _idea(fn, f"Random draw {i}", "Noise", "Random numbers show how much luck can help.")
       for i, fn in enumerate([noise_1, noise_2, noise_3], 1)},
}
