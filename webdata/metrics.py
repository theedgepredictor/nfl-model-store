"""What each number in the files is called, and whether it is a projection, recent form or context."""
import pandas as pd

from matchup import teams
from matchup.features import DEF
from matchup.project import SHOW

LAST = 6  # games of form
WINDOW = f"last {LAST} games played"
LOWER = {"passing_interceptions", "sacks_suffered", "turnovers", "penalty_yards"}
NAMES = {"passing_tds": "Passing touchdowns", "rushing_tds": "Rushing touchdowns", "receiving_tds": "Receiving touchdowns", "carries": "Rushes",
         "passing_interceptions": "Interceptions thrown", "sacks_suffered": "Sacks taken", "receptions": "Catches", "fg_made": "Field goals made", "pat_made": "Extra points made",
         "def_sacks": "Sacks", "def_tackles_for_loss": "Tackles for loss", "def_pass_defended": "Passes defended", "def_interceptions": "Interceptions"}
UNITS = {k: "yards" for k in ("passing_yards", "rushing_yards", "receiving_yards", "total_yards", "penalty_yards")}

# key, name, unit, better, positions, source, table, top, bottom: a rate is sum(top) / sum(bottom); without a bottom it is a total
FORM = [
    ("epa_per_dropback", "Points added per dropback (EPA)", "points", "higher", ["QB"], "nflverse", "stats", "passing_epa", "attempts + sacks_suffered"),
    ("completion_over_expected", "Completion rate over expected", "percentage points", "higher", ["QB"], "nflverse", "stats", "passing_cpoe * attempts", "attempts"),
    ("depth_of_throw", "Depth of throw", "yards", "higher", ["QB"], "nflverse", "stats", "passing_air_yards", "attempts"),
    ("yards_after_contact", "Yards after contact per rush", "yards", "higher", ["RB"], "Pro Football Reference", "pfr_rush", "rushing_yards_after_contact", "carries"),
    ("rush_yards_over_expected", "Yards over expected per rush", "yards", "higher", ["RB"], "Next Gen Stats", "ngs_rush", "rush_yards_over_expected", "rush_attempts"),
    ("depth_of_target", "Depth of target", "yards", "higher", ["WR", "TE"], "nflverse", "stats", "receiving_air_yards", "targets"),
    ("yards_after_catch", "Yards after the catch per catch", "yards", "higher", ["WR", "TE"], "nflverse", "stats", "receiving_yards_after_catch", "receptions"),
    ("separation", "Separation", "yards", "higher", ["WR", "TE"], "Next Gen Stats", "ngs_rec", "avg_separation * targets", "targets"),
    ("pressures", "Pressures per game", "", "higher", DEF, "Pro Football Reference", "pfr_def", "def_pressures", "games"),
    ("missed_tackle_rate", "Missed tackle rate", "%", "lower", DEF, "Pro Football Reference", "pfr_def", "100 * def_missed_tackles", "def_missed_tackles + def_tackles_combined"),
    ("coverage_yards_per_target", "Yards allowed per target", "yards", "lower", DEF, "Pro Football Reference", "pfr_def", "def_yards_allowed", "def_targets"),
    ("coverage_catch_rate", "Catch rate allowed", "%", "lower", DEF, "Pro Football Reference", "pfr_def", "100 * def_completions_allowed", "def_targets"),
    ("fg_made_under_40", "Made, under 40 yards", "", "higher", ["K"], "nflverse", "stats", "fg_made_0_19 + fg_made_20_29 + fg_made_30_39", None),
    ("fg_missed_under_40", "Missed, under 40 yards", "", "lower", ["K"], "nflverse", "stats", "fg_missed_0_19 + fg_missed_20_29 + fg_missed_30_39", None),
    ("fg_made_40_49", "Made, 40 to 49 yards", "", "higher", ["K"], "nflverse", "stats", "fg_made_40_49", None),
    ("fg_missed_40_49", "Missed, 40 to 49 yards", "", "lower", ["K"], "nflverse", "stats", "fg_missed_40_49", None),
    ("fg_made_50_plus", "Made, 50 yards or more", "", "higher", ["K"], "nflverse", "stats", "fg_made_50_59 + fg_made_60_", None),
    ("fg_missed_50_plus", "Missed, 50 yards or more", "", "lower", ["K"], "nflverse", "stats", "fg_missed_50_59 + fg_missed_60_", None),
    ("line_sack_rate", "Sacked per dropback", "%", "lower", ["TEAM"], "nflverse", "team_stats", "100 * sacks_suffered", "attempts + sacks_suffered"),
    ("line_yards_per_rush", "Yards per rush", "yards", "higher", ["TEAM"], "nflverse", "team_stats", "rushing_yards", "carries"),
]
# The model's own team form. It weighs every past game, newest most, and allows for the opponent
EFFICIENCY = {"off_pass_epa": ("adjusted_pass_offense", "Opponent-adjusted passing offense", "higher"), "off_rush_epa": ("adjusted_rush_offense", "Opponent-adjusted rushing offense", "higher"),
              "def_pass_epa": ("adjusted_pass_defense", "Opponent-adjusted passing defense", "lower"), "def_rush_epa": ("adjusted_rush_defense", "Opponent-adjusted rushing defense", "lower")}
CONTEXT = {"spread_home": ("Betting line, home side", "points"), "total": ("Betting line, total", "points"), "indoor": ("Indoors", ""), "temp": ("Temperature", "°F"), "wind": ("Wind", "mph"),
           "rain": ("Rain", ""), "snow": ("Snow", ""), "miles": ("Miles traveled", "miles"), "rest": ("Days of rest", "days"), "playoff_odds": ("Playoff chance", ""),
           "imp_playoff": ("What the game is worth to the playoff chance", ""), "imp_first": ("What the game is worth to the first seed", ""),
           "pass_lean": ("Coach's pass lean, against average", "percentage points"), "go": ("Goes for it on fourth down, against average", "%"), "tempo": ("Seconds per play, against average", "seconds"),
           "streak": ("Recent margin against the line", "points"), "news_tone": ("News tone", "")}
BASE = ("id", "name", "pos", "rating", "path", "snap", "status")  # player fields that are not projected stats
SPREAD = ("range", "any", "swing")  # how sure a projection is, keyed by stat: not numbers to list on their own


def _metric(key, name, unit, kind, source, better, positions, **more):
    return dict(key=key, name=name, unit=unit, kind=kind, source=source, better=better, positions=list(positions), **more)


def listing(week):
    """Every metric in the files. Projected ones come from the week itself, so a new one is listed without a change here.

    `positions` is empty for numbers that sit outside the stat blocks of a team or player.
    """
    where = {k: ["TEAM"] for k in teams.STATS[1:]}
    for pos, keys in SHOW.items():
        for k in keys:
            where.setdefault(k, []).append(pos)
    for side in (g[s] for g in week["games"] for s in ("home", "away")):
        for pos, keys in [("TEAM", side["stats"])] + [(p, k) for p, rows in side["players"].items() for k in rows]:
            for k in keys:
                if k not in BASE + SPREAD and pos not in where.setdefault(k, []):
                    where[k].append(pos)
    out = [_metric("own_points", "Points", "points", "projected", "model", "higher", []), _metric("own_win", "Win chance", "", "projected", "model", "higher", []),
           _metric("snap", "Expected share of snaps", "", "projected", "model", "higher", [])]
    out += [_metric(k, NAMES.get(k, k.removeprefix("def_").replace("_", " ").capitalize()), UNITS.get(k, ""), "projected", "model", "lower" if k in LOWER else "higher", p) for k, p in where.items()]
    out += [_metric("rating", "Our rating", "", "form", "model", "higher", [])]
    out += [_metric(k, name, "points per play", "form", "model", better, ["TEAM"], window="all games, newest most") for k, name, better in EFFICIENCY.values()]
    out += [_metric(k, name, unit, "form", source, better, pos, window=WINDOW) for k, name, unit, better, pos, source, *_ in FORM]
    context = dict.fromkeys(["spread_home", "total"] + [k for g in week["games"] for d in (g["weather"], g["home"]["situation"], g["away"]["situation"]) for k in d])
    return out + [_metric(k, *CONTEXT.get(k, (k.replace("_", " ").capitalize(), "")), "context", "nflverse" if k in ("spread_home", "total", "rest") else "model", "higher", []) for k in context]


def recent(played, tables, team=False):
    """Form by player (or team) id: {id: {metric: value}}. A number whose source has nothing is left empty."""
    out = {i: {} for i in played.id.unique()}
    for key, _, _, _, pos, _, table, top, bottom in FORM:
        if (pos == ["TEAM"]) != team:
            continue
        s, value = tables.get(table), {}
        if s is not None:
            p = played[played.game_id.isin(s.game_id)].groupby("id").tail(LAST)  # a source can run days behind, so count the games it has
            m = p[["id", "game_id"]].merge(s.drop_duplicates(["id", "game_id"]), on=["id", "game_id"], how="left").assign(games=1.0)
            try:
                a = m.eval(top).astype(float)
                b = m.eval(bottom).astype(float).where(a.notna() | (bottom == "games")) if bottom else None
                if b is not None and bottom != "games":
                    a = a.where(b.notna())  # a rate needs both halves of the same game
            except NameError:  # the file came without that column
                a = None
            if a is not None:
                a = a.groupby(m.id).sum(min_count=1)
                value = (a if b is None else a / b.groupby(m.id).sum().where(lambda x: x > 0)).round(3)
                value = value[value.abs() < float("inf")].dropna().to_dict()
        for i in out:
            out[i][key] = value.get(i)
    return out


POSITIONS = {**{f[0]: f[4] for f in FORM}, **{name: ["TEAM"] for name, *_ in EFFICIENCY.values()}}
