"""What happened in each played game, read from play by play, snap counts and injury reports. Nothing here is used to project."""
import numpy as np
import pandas as pd

from matchup import data

COLS = ["game_id", "week", "posteam", "defteam", "home_team", "away_team", "desc", "qtr", "epa", "play_type", "down", "qb_dropback", "special_teams_play",
        "interception", "fumble_lost", "fumble", "touchdown", "td_team", "field_goal_result", "score_differential", "xpass", "pass_oe",
        "home_score", "away_score", "total_home_score", "total_away_score", "return_touchdown", "game_seconds_remaining", "penalty",
        "wpa", "yards_gained", "passer_player_name", "receiver_player_name", "rusher_player_name", "lateral_receiver_player_name", "fumbled_1_team", "pass_touchdown", "rush_touchdown", "sack"]
# Where the points came from. Every play with a value lands in exactly one of these.
PARTS = {"turnovers": "turnovers", "kicks": "kicks and returns", "penalties": "penalties", "late_downs": "third and fourth downs",
         "early_pass": "passing on first and second down", "early_run": "running on first and second down", "rest": "small leftovers"}


def plays(season):
    p = data.read(f"play_by_play_{season}", COLS)
    for c in ("posteam", "defteam", "home_team", "away_team", "td_team", "fumbled_1_team"):
        p[c] = data.fix_team(p[c])
    # who lost the ball: on a muffed punt or a fumbled return that is not the team listed with the ball
    p["loser"] = np.where(p.fumble_lost == 1, p.fumbled_1_team.fillna(p.posteam), np.where(p.interception == 1, p.posteam, None))
    p["season"] = season
    return p


def part_of(p):
    lost = (p.interception == 1) | (p.fumble_lost == 1)
    return np.select([lost, p.play_type.isin(["kickoff", "punt", "field_goal", "extra_point"]) | (p.special_teams_play == 1), p.play_type.eq("no_play"),
                      p.down.isin([3, 4]), p.qb_dropback.eq(1), p.play_type.eq("run")],
                     ["turnovers", "kicks", "penalties", "late_downs", "early_pass", "early_run"], "rest")


def points_from(p):
    """Net points for the home side by part, one row per game. The parts add up to the final margin exactly."""
    d = p[p.epa.notna() & p.posteam.notna()]
    net = d.epa * np.where(d.posteam == d.home_team, 1, -1)
    out = net.groupby([d.game_id, part_of(d)]).sum().unstack(fill_value=0).reindex(columns=list(PARTS), fill_value=0)
    margin = p.groupby("game_id").home_score.first() - p.groupby("game_id").away_score.first()
    out["rest"] += margin - out.sum(axis=1)  # play values miss the real margin by about two points a game
    return out


def shape(p):
    """How each game went: length, freak scores, turnovers and how the score ran."""
    g = p.groupby("game_id")
    ran = p[p.play_type.isin(["pass", "run"]) & p.epa.notna()]
    td = p[(p.touchdown == 1) & p.td_team.notna()]
    freak = td[(td.td_team != td.posteam) | (td.special_teams_play == 1)]
    diff = p.total_home_score - p.total_away_score
    before_ot = p[p.qtr <= 4].groupby("game_id")[["total_home_score", "total_away_score"]].max().sum(axis=1)
    out = pd.DataFrame({
        "plays": ran.groupby("game_id").size(), "overtime": g.qtr.max() > 4,
        "freak_tds": freak.groupby("game_id").size(),
        "ot_points": g.home_score.first() + g.away_score.first() - before_ot,
        "half": diff[p.qtr <= 2].groupby(p.game_id).last(), "after3": diff[p.qtr <= 3].groupby(p.game_id).last(),
        "home_lost": (p.loser == p.home_team).groupby(p.game_id).sum(), "away_lost": (p.loser == p.away_team).groupby(p.game_id).sum(),
    })
    out[["freak_tds", "home_lost", "away_lost"]] = out[["freak_tds", "home_lost", "away_lost"]].fillna(0).astype(int)
    out.loc[~out.overtime, "ot_points"] = 0
    return out


def big_play(p):
    """The play that moved the win chance most, in words, with the team it helped."""
    d = p[p.wpa.notna() & p.play_type.isin(["pass", "run", "field_goal", "punt", "kickoff"])]
    d = d.loc[d.wpa.abs().groupby(d.game_id).idxmax()].set_index("game_id")
    def words(r):
        q = "overtime" if r.qtr > 4 else f"quarter {int(r.qtr)}"
        an = "an" if str(int(r.yards_gained or 0)).startswith("8") or r.yards_gained in (11, 18) else "a"
        yards = f"{int(r.yards_gained)}-yard " if r.yards_gained > 0 else ""
        td = "touchdown " if r.pass_touchdown == 1 or r.rush_touchdown == 1 else ""
        back = " returned for a touchdown" if r.return_touchdown == 1 else ""
        if r.interception == 1:
            return f"an interception thrown by {r.passer_player_name}{back} in {q}"
        if r.fumble_lost == 1:
            return f"a lost fumble by {r.loser}{back} in {q}"
        if r.play_type == "field_goal":
            return f"a {'made' if r.field_goal_result == 'made' else 'missed'} {r.posteam} field goal in {q}"
        if r.play_type in ("punt", "kickoff"):
            return f"a {r.play_type}{back} in {q}"
        if r.sack == 1:
            return f"a sack of {r.passer_player_name} in {q}"
        if r.play_type == "run":
            return f"{an} {yards}{td}run by {r.rusher_player_name if isinstance(r.rusher_player_name, str) else r.posteam} in {q}"
        if not isinstance(r.receiver_player_name, str) or r.yards_gained <= 0:
            return f"a failed {r.posteam} pass in {q}"
        on = f", who passed it back to {r.lateral_receiver_player_name}," if isinstance(r.lateral_receiver_player_name, str) else ""
        return f"{an} {yards}{td}pass from {r.passer_player_name} to {r.receiver_player_name}{on} in {q}"
    return pd.DataFrame({"big": d.apply(words, axis=1), "big_for": np.where(d.wpa > 0, d.posteam, d.defteam), "big_wpa": d.wpa.abs()})


def script(p):
    """Per team and game: plays, how often a normal team would have passed in those spots, and how far this one strayed from that."""
    d = p[p.play_type.isin(["pass", "run"]) & p.epa.notna()]
    k = [d.game_id, d.posteam]
    w = d.game_seconds_remaining.gt(0)
    out = pd.DataFrame({"plays": d.groupby(k).size(), "dropbacks": d.qb_dropback.groupby(k).sum(), "xpass": d.xpass.groupby(k).mean(),
                        "lead": d.score_differential.where(w).groupby(k).mean()})
    return out.rename_axis(["game_id", "team"]).reset_index()


def hurt_plays(p, season):
    """Players the play by play says were injured on a play, with the quarter. The text names team and shirt number."""
    d = p[p.desc.str.contains("injured", na=False)]
    m = d.desc.str.extractall(r"([A-Z]{2,3})-(\d{1,2})-[^ ]+(?: [A-Z][^ ]*)? was injured").reset_index(level=1, drop=True)
    m.columns = ["team", "shirt"]
    m = m.join(d[["game_id", "week", "qtr"]])
    m["team"], m["shirt"] = data.fix_team(m.team), m.shirt.astype(float)
    r = data.read_seasons("roster_weekly", [season], ["week", "team", "jersey_number", "gsis_id"]).dropna()
    r["team"], r["shirt"] = data.fix_team(r.team), pd.to_numeric(r.jersey_number, errors="coerce")
    r = r.drop_duplicates(["week", "team", "shirt"], keep=False)
    return m.merge(r, on=["week", "team", "shirt"]).rename(columns={"gsis_id": "player_id"}).drop_duplicates(["game_id", "player_id"], keep="last")[["game_id", "player_id", "qtr"]]


def has_snaps(d):
    """Snap counts come out later than scores, and kickers are filled in without them. Until then nobody can be called absent."""
    return d.snap.gt(0).groupby(d.game_id).transform("sum") >= 20


def on_special_teams(d, season):
    """Mark as played anyone the counts show on special teams. The projections only keep offense and defense snaps."""
    s = data.read_seasons("snap_counts", [season], ["game_id", "pfr_player_id", "st_snaps"])
    ids = data.id_map().dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id").gsis_id
    on = set(zip(s.game_id[s.st_snaps > 0], s.pfr_player_id[s.st_snaps > 0].map(ids)))
    return d.assign(played=d.played.where([x not in on for x in zip(d.game_id, d.player_id)], 1.))


def lineup(players, hurt):
    """Expected regulars who did not play as expected, and why the data says so.

    `kind`: left (hurt on a play and lost at least a third of his snaps), left_likely (same, but only his absence soon after says so), scratch (never played, not even on special teams).
    """
    players = players.sort_values("kickoff", kind="stable")
    d = players[(players.exp_snap >= .5) & (players.hurt < 3) & (players.pos.ne("QB") | players.qb1.eq(1))].copy()
    d = d.merge(hurt, on=["game_id", "player_id"], how="left")
    nxt = players.groupby("player_id")
    later = pd.DataFrame({"game_id": players.game_id, "player_id": players.player_id, "next_hurt": nxt.hurt.shift(-1), "next_gap": nxt.week.shift(-1) - players.week,
                          "next_season": nxt.season.shift(-1) == players.season})
    d = d.merge(later, on=["game_id", "player_id"], how="left")
    short = d.snap <= d.exp_snap * .67
    # no later row this season means a reserve list, unless it was the team's last game
    nexthurt = (d.next_hurt.ge(2) & d.next_gap.le(2) & d.next_season) | (d.next_gap.gt(2) & d.next_season)
    d["kind"] = np.select([d.snap.eq(0) & d.played.ne(1), short & d.qtr.notna(), short & nexthurt], ["scratch", "left", "left_likely"], "")
    d["lost"] = (d.exp_snap - d.snap).clip(lower=0)
    return d[d.kind != ""][["game_id", "team", "player_id", "pos", "kind", "qtr", "lost", "exp_snap", "snap", "report_status", "report_primary_injury", "rating"]]


def season(y, players):
    """All of the above for one season. `players` is the projection table; only played games are read."""
    p = plays(y)
    d = players[(players.season == y)].copy()
    d["snap"] = d.snap.fillna(0)
    d = on_special_teams(d[has_snaps(d)], y)
    away = lineup(d, hurt_plays(p, y))
    return points_from(p).join(shape(p)).join(big_play(p)).assign(season=y).reset_index(), script(p).assign(season=y), away.assign(season=y)
