"""Offline tests on made-up data, then the same files built from downloaded nflverse data when it is there. Run: python -m pytest webdata/tests"""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from matchup import data
from matchup.context import TEAMS
from matchup.project import SHOW
from webdata import files, lineup, metrics, tables

BEFORE, AFTER = pd.Timestamp("2025-09-28 12:00"), pd.Timestamp("2025-09-28 14:00")  # week 4 kicks off at 13:00
SIDES = [(TEAMS[i], TEAMS[i + 1]) for i in range(0, 30, 2)]  # the last two teams have a bye in week 4
HOME, AWAY = SIDES[0]


def schedule():
    rows = []
    for week in (1, 2, 3, 4):
        for h, a in SIDES + ([(TEAMS[30], TEAMS[31])] if week < 4 else []):
            rows.append(dict(game_id=f"2025_{week:02d}_{a}_{h}", season=2025, week=week, kickoff=pd.Timestamp("2025-09-07 13:00") + pd.Timedelta(days=7 * (week - 1)), playoff=0,
                             home_team=h, away_team=a, home_score=20.0 if week < 4 else np.nan, away_score={1: 17.0, 2: 20.0, 3: 24.0}.get(week, np.nan),
                             home_qb_id=f"{h}-QB", away_qb_id=f"{a}-QB", home_coach=f"Coach {h}", away_coach=f"Coach {a}"))
    return pd.DataFrame(rows)


def made_up(games):
    """Every team has a passer, a receiver, a lineman, a linebacker and a kicker, and one player on injured reserve. HOME's receiver missed week 2."""
    stats, snaps = [], []
    for g in games[games.home_score.notna()].itertuples():
        for t in (g.home_team, g.away_team):
            for pos in ("QB", "WR", "OL", "LB", "K"):
                if (t, pos, g.week) == (HOME, "WR", 2):
                    continue
                key = dict(player_id=f"{t}-{pos}", game_id=g.game_id, team=t)
                snaps.append(key)
                if pos != "OL":
                    stats.append({**key, "week": g.week, "targets": 4.0 * g.week if pos == "WR" else 0, "attempts": 30.0 if pos == "QB" else 0, "sacks_suffered": 2.0 if pos == "QB" else 0,
                                  "passing_epa": 8.0, "def_tackles_solo": 3.0, "def_tackles_with_assist": 1.0, "def_tackle_assists": 2.0})
    used = {k for v in SHOW.values() for k in v} - {"tackles", "tgt_share", "car_share"}  # nflverse has none of these
    stats = pd.DataFrame(stats)
    stats = stats.assign(**{c: 0.0 for c in used - set(stats)})
    roster = pd.DataFrame([dict(player_id=f"{t}-{p}", team=t, pos=p.split("2")[0], full_name=p, status="RES" if p == "RB" else "ACT", status_description_abbr="R01" if p == "RB" else "A01")
                           for t in TEAMS for p in ("QB", "WR", "OL", "LB", "K", "RB", "WR2")])
    return tables.Tables(
        games=games, stats=stats, snaps=pd.DataFrame(snaps), roster=roster, injuries=pd.DataFrame([dict(player_id=f"{HOME}-WR2", team=HOME, report_status="Questionable", report_primary_injury="Ankle")]),
        club=pd.DataFrame(dict(team_name="Name", team_nick="Nick", team_color="#000000", team_color2="#ffffff"), index=TEAMS), names=pd.Series({f"{HOME}-WR": "Real Name"}),
        rating=pd.Series({f"{t}-RB": 90.0 for t in TEAMS}), units={t: {"QB": 5} for t in TEAMS}, efficiency=pd.DataFrame(dict(off_pass_epa=.12), index=TEAMS),
        madden=pd.DataFrame([dict(player_id=f"{HOME}-WR", overallrating=88.0, speed=91.0, press=20.0, rating_source="estimated", estimated_skills="speed,archetype")]),
        form={"stats": stats.rename(columns={"player_id": "id"})})


def predictions(games, points=24.0, made="2025-09-28T14:00:00+00:00"):  # 10:00 Eastern
    def side(t):
        man = lambda pos: dict(id=f"{t}-{pos}", name=pos, pos=pos, rating=None if pos == "K" else 80.0, path=[], snap=.9, status="", **{s: 1.0 for s in SHOW.get(pos, [])})
        return dict(code=t, coach=f"Coach {t}", own_points=points, points=21.0, own_win=.5, win=.5, stats=dict(attempts=30.0), why={"injuries": .1}, units={"QB": 3},
                    situation=dict(rest=7), out=[], in_doubt=[], players={p: [man(p)] for p in ("QB", "WR", "OL", "LB", "K")})
    return [dict(id=g.game_id, made=made, kickoff=g.kickoff.isoformat(), started=False, weather=dict(indoor=0), spread_home=3.0, total=44.0, faces=[1], home=side(g.home_team), away=side(g.away_team))
            for g in games[games.week == 4].itertuples()]


class Site:
    def __init__(self, folder):
        self.store, self.out, self.games = folder / "saved.json", folder / "site", schedule()
        self.tables = made_up(self.games)

    def run(self, now=BEFORE, fresh=None, inactives=False, **kw):
        files.publish(predictions(self.games, **kw) if fresh is None else fresh, self.tables, 2025, 4, self.store, self.out, now=now, inactives=inactives)
        return self

    def read(self, name):
        return json.loads((self.out / name).read_text("utf8"))

    def team(self, code=HOME):
        return self.read(f"teams/{code}.json")

    def player(self, pos, code=HOME):
        return next(p for p in self.team(code)["players"] if p["pos"] == pos)

    def everything(self):
        return {p: p.read_text("utf8") for p in [self.store, *self.out.rglob("*")] if p.is_file()}


@pytest.fixture
def site(tmp_path):
    return Site(tmp_path)


def test_a_run_after_kickoff_leaves_the_prediction_and_its_time_alone(site):
    first = site.run().read("week.json")["games"][0]
    later = site.run(now=AFTER, points=99.0, made="2025-09-28T18:00:00+00:00").read("week.json")["games"][0]
    assert first["status"] == "upcoming" and later["status"] == "in_progress" and later["score"] is None
    assert later["made"] == first["made"] == "2025-09-28T14:00:00+00:00"
    assert later["home"] == first["home"] and later["away"] == first["away"] and later["home"]["own_points"] == 24


def test_a_run_before_kickoff_updates_the_prediction(site):
    assert site.run().run(points=27.0).read("week.json")["games"][0]["home"]["own_points"] == 27


def test_a_game_moved_earlier_still_keeps_its_prediction(site):
    site.games.loc[site.games.week == 4, "kickoff"] += pd.Timedelta(hours=7)
    site.run()
    site.games.loc[site.games.week == 4, "kickoff"] -= pd.Timedelta(hours=7)
    g = site.run(now=AFTER, points=99.0, made="2025-09-28T18:00:00+00:00").read("week.json")["games"][0]
    assert g["home"]["own_points"] == 24 and g["kickoff"] == "2025-09-28T13:00:00"


def test_a_game_moved_before_its_prediction_is_never_scored(site):
    site.run(made="2025-09-28T15:00:00+00:00")  # 11:00 Eastern, kickoff 13:00
    site.games.loc[site.games.week == 4, "kickoff"] -= pd.Timedelta(hours=3)
    g = site.run(now=AFTER).read("week.json")["games"][0]
    assert g["made"] is None
    assert json.loads(site.store.read_text("utf8"))["games"][0]["started"] is True


def test_an_inactive_player_and_another_teams_report(site):
    site.tables.roster.loc[site.tables.roster.player_id == f"{HOME}-WR2", "status"] = "INA"
    assert site.run(inactives=True).team()["injuries"][0]["status"] == "Inactive"
    site.tables.injuries["team"] = AWAY  # a report from the team he left
    assert site.run().team()["injuries"] == []


def test_no_prediction_before_kickoff_says_so(site):
    g = site.run(now=AFTER, made="2025-09-28T17:00:01+00:00").read("week.json")["games"][0]  # one second after 13:00 Eastern
    assert g["made"] is None and g["faces"] == [] and g["home"]["code"] == HOME
    assert [g["home"][k] for k in ("own_points", "points", "own_win", "win", "stats", "why", "players")] == [None] * 4 + [{}] * 3
    p = site.player("WR")
    assert p["projection"] == {} and p["snap"] is None and p["season"]["games"] == 2


def test_a_final_has_its_score_and_joins_the_results(site):
    site.run()
    site.games.loc[site.games.week == 4, ["home_score", "away_score"]] = [31.0, 10.0]
    g = site.run(now=AFTER, points=99.0).read("week.json")["games"][0]
    assert g["status"] == "final" and g["score"] == {"home": 31, "away": 10} and g["home"]["own_points"] == 24
    assert site.team()["record"] == {"w": 2, "l": 1, "t": 1}


def test_all_32_teams_with_ties_and_a_bye(site):
    site.run()
    assert sorted(p.stem for p in (site.out / "teams").iterdir()) == sorted(TEAMS)
    t, bye = site.team(), site.team(TEAMS[31])
    assert t["record"] == {"w": 1, "l": 1, "t": 1} and [r["result"] for r in t["results"]] == ["W", "T", "L"]
    assert t["next"] == dict(game_id=f"2025_04_{AWAY}_{HOME}", week=4, opp=AWAY, home=True, kickoff="2025-09-28T13:00:00")
    assert bye["next"] is None and bye["players"] == [] and bye["coach"] == f"Coach {TEAMS[31]}" and bye["units"] == {"QB": 5}
    assert bye["results"][0] == dict(week=1, opp=TEAMS[30], home=False, points_for=17, points_against=20, result="L", playoff=False)


def test_injuries_and_reserve(site):
    t = site.run().team()
    assert t["reserve"] == [dict(id=f"{HOME}-RB", name="RB", pos="RB", status="Injured reserve", rating=90)]
    assert t["injuries"] == [dict(id=f"{HOME}-WR2", name="WR2", pos="WR", status="Questionable", rating=None, why="Ankle")]


def test_a_player_put_on_reserve_after_kickoff_leaves_the_expected_players(site):
    site.run()
    site.tables.roster.loc[site.tables.roster.player_id == f"{HOME}-WR", "status"] = "RES"
    t = site.run(now=AFTER).team()
    assert f"{HOME}-WR" in [p["id"] for p in t["reserve"]] and f"{HOME}-WR" not in [p["id"] for p in t["players"]]
    assert site.read("week.json")["games"][0]["home"]["players"]["WR"][0]["id"] == f"{HOME}-WR"  # the saved prediction stays as it was


def test_a_missed_game_is_not_counted_as_zero(site):
    p = site.run().player("WR")
    assert p["season"] == {"games": 2, "averages": {"targets": 8.0, "receptions": 0, "receiving_yards": 0, "receiving_tds": 0,
                                                   "tgt_share": 1, "receiving_air_yards": 0, "receiving_first_downs": 0}}  # (4 + 12) / 2
    assert [(g["week"], g["opp"], g["stats"]["targets"]) for g in p["last3"]] == [(1, AWAY, 4), (3, AWAY, 12)]


def test_fields_follow_the_position(site):
    site.run()
    line, kicker, defender = site.player("OL"), site.player("K"), site.player("LB")
    assert line["projection"] == line["season"]["averages"] == line["form"] == {} and line["season"]["games"] == 3
    assert set(kicker["projection"]) == {"fg_made", "pat_made", "fg_att"} and kicker["rating"] is None
    assert defender["season"]["averages"]["tackles"] == 6 and "epa_per_dropback" not in defender["form"]
    assert site.player("QB")["form"]["epa_per_dropback"] == .25  # 8 points on 32 dropbacks
    assert site.player("QB")["form"]["completion_over_expected"] is None  # this source came without that column
    assert site.player("WR")["form"]["separation"] is None  # and this one did not come at all


def test_madden_rating_says_when_it_is_estimated(site):
    m = site.run().player("WR")["madden"]
    assert m["rating"] == 88 and m["estimated"] and m["skills"]["Speed"] == 91 and m["estimated_skills"] == ["Speed"]
    assert site.player("QB")["madden"] is None


def test_the_quarterback_is_the_listed_one_or_marked_predicted(site):
    site.games["away_qb_id"] = "someone-else"
    site.run()
    assert site.player("QB")["starter"] == "listed" and site.player("QB", AWAY)["starter"] == "predicted" and site.player("WR")["starter"] is None


def test_every_metric_is_listed_with_a_kind(site):
    fresh = predictions(site.games)
    for g in fresh:
        g["home"]["players"]["WR"][0]["target_share"] = .3
    listed = {m["key"]: m for m in site.run(fresh=fresh).read("metrics.json")}
    assert listed["target_share"]["kind"] == "projected" and listed["target_share"]["positions"] == ["WR"]  # a new projection needs no change here
    assert all(listed[f[0]]["kind"] == "form" for f in metrics.FORM) and listed["indoor"]["kind"] == "context"
    assert listed["passing_interceptions"]["better"] == "lower" and listed["def_interceptions"]["better"] == "higher"
    assert {m["kind"] for m in listed.values()} == {"projected", "form", "context"}
    assert not {"points", "win"} & set(listed)  # they mix in the betting line, so no page lists them


def test_how_sure_a_projection_is_stays_in_the_files_but_is_not_a_metric(site):
    fresh = predictions(site.games)
    spread = dict(range={"targets": [1.0, 9.0]}, any={"receiving_tds": .4}, swing={"big": .1})
    for g in fresh:
        g["home"]["players"]["WR"][0].update(spread)
    site.run(fresh=fresh)
    assert not set(spread) & {m["key"] for m in site.read("metrics.json")}
    assert spread.items() <= site.player("WR")["projection"].items()


def _two_passers(fresh, t):
    fresh[0]["home"]["players"]["QB"] *= 2


def _no_passer(fresh, t):
    fresh[0]["home"]["players"]["QB"] = []


def _no_score(fresh, t):
    fresh[0]["home"]["own_points"] = None


def _form_as_projection(fresh, t):
    fresh[0]["home"]["players"]["WR"][0]["separation"] = 3.0


@pytest.mark.parametrize("damage, why", [(_two_passers, "2 quarterbacks"), (_no_passer, "0 quarterbacks"), (_no_score, "no projected score"), (_form_as_projection, "listed twice")])
def test_a_failed_check_leaves_the_old_files(site, damage, why):
    old = site.run().everything()
    fresh = predictions(site.games, points=99.0)
    damage(fresh, site.tables)
    with pytest.raises(files.CheckFailed, match=why):
        site.run(fresh=fresh)
    assert site.everything() == old


def test_form_marked_as_projected_is_refused(site):
    site.run()
    week, teams_, listed = site.read("week.json"), {t: site.team(t) for t in TEAMS}, site.read("metrics.json")
    files.check(week, teams_, listed)
    wrong = copy.deepcopy(listed)
    next(m for m in wrong if m["key"] == "separation")["kind"] = "projected"
    with pytest.raises(files.CheckFailed, match="separation is listed as projected"):
        files.check(week, teams_, wrong)
    with pytest.raises(files.CheckFailed, match="targets is listed as None"):
        files.check(week, teams_, [m for m in listed if m["key"] != "targets"])
    teams_[HOME]["reserve"].append({"id": f"{HOME}-WR"})
    with pytest.raises(files.CheckFailed, match="expected and on reserve"):
        files.check(week, teams_, listed)


def test_source_depth_practice_and_real_backups(site):
    t = site.tables
    t.roster["espn_id"] = t.roster.player_id
    t.roster["jersey_number"] = 10
    t.roster.loc[t.roster.player_id.eq(f"{HOME}-WR2"), "jersey_number"] = 17
    t.roster = pd.concat([t.roster, t.roster[t.roster.player_id.eq(f"{AWAY}-LB")].assign(team=HOME)])
    t.practice_observed_at = pd.Timestamp("2025-09-28T15:30:00Z")
    t.practice = pd.DataFrame([
        (HOME, f"{HOME}-WR2", "Limited Participation in Practice"),
        (HOME, f"{HOME}-WR", "Full Participation in Practice"),
        (HOME, f"{AWAY}-LB", "Did Not Participate In Practice"),
        (AWAY, f"{HOME}-WR", "Did Not Participate In Practice"),
    ], columns=["team", "player_id", "practice_status"])
    observed = "2025-09-28T15:00:00Z"
    t.depth = lineup.depth_source(pd.DataFrame([
        (observed, HOME, f"{HOME}-WR", f"{HOME}-WR", "3WR 1TE", "WR", 1, 1),
        (observed, HOME, None, f"{HOME}-WR2", "3WR 1TE", "WR", 1, 2),
        (observed, HOME, f"{HOME}-LB", f"{AWAY}-LB", "Base 3-4 D", "LILB", 6, 1),
        (observed, HOME, f"{HOME}-LB", f"{HOME}-LB", "Base 3-4 D", "WLB", 4, 1),
        (observed, HOME, f"{HOME}-K", f"{HOME}-K", "Special Teams", "PK", 1, 1),
        ("2025-09-28T16:50:00Z", HOME, f"{HOME}-WR2", f"{HOME}-WR2", "3WR 1TE", "WR", 1, 1),
        ("2025-09-28T17:00:00Z", HOME, f"{HOME}-LB", f"{HOME}-LB", "Base 4-3 D", "MLB", 6, 1),
    ], columns="dt team gsis_id espn_id pos_grp pos_abb pos_slot pos_rank".split()))
    early = site.run().team()
    assert early["depth"] == {
        "offense": {"WR1": [f"{HOME}-WR", f"{HOME}-WR2"]},
        "defense": {"WLB": [f"{HOME}-LB"]},
        "special": {"K": [f"{HOME}-K"]},
        "front": "3-4",
    }
    assert early["practice"] == {f"{HOME}-WR2": "LP", f"{HOME}-WR": "FP"}
    assert early["lineup_sources"]["depth"]["observed_at"] == "2025-09-28T15:00:00+00:00"
    backup, = early["lineup_players"]
    assert backup["id"] == f"{HOME}-WR2" and backup["num"] == 17
    assert backup["projection"] == {} and backup["rating"] is None and backup["snap"] is None
    assert backup["id"] not in {p["id"] for p in early["players"]}
    assert "practice" not in site.team(AWAY)
    frozen = site.read("week.json")["games"][0]["home"]
    assert site.run(now=AFTER).team()["practice"] == early["practice"]
    t.practice_observed_at = pd.Timestamp("2025-09-28T17:15:00Z")
    after = site.run(now=AFTER, points=99, made="2025-09-28T18:00:00+00:00").team()
    assert after["depth"] == {"offense": {"WR1": [f"{HOME}-WR2"]}, "defense": {}, "special": {}}
    assert "practice" not in after
    assert site.read("week.json")["games"][0]["home"] == frozen


def test_unresolved_source_starter_does_not_promote_backup(site):
    site.tables.depth = lineup.depth_source(pd.DataFrame([
        ("2025-09-28T15:00:00Z", HOME, None, "unknown", "3WR 1TE", "WR", 1, 1),
        ("2025-09-28T15:00:00Z", HOME, f"{HOME}-WR2", f"{HOME}-WR2", "3WR 1TE", "WR", 1, 2),
    ], columns="dt team gsis_id espn_id pos_grp pos_abb pos_slot pos_rank".split()))
    team = site.run().team()
    assert "depth" not in team
    assert f"{HOME}-WR2" in {p["id"] for p in team["lineup_players"]}


def test_pfr_actuals_are_team_matched_pregame_and_never_projected(site):
    player = f"{HOME}-LB"
    g1, g2, g3, g4 = [f"2025_{w:02d}_{AWAY}_{HOME}" for w in range(1, 5)]
    t = site.tables
    t.games.loc[t.games.game_id.eq(g4), ["home_score", "away_score"]] = [21, 14]
    t.snaps.loc[len(t.snaps)] = [player, g4, HOME]
    t.form["pfr_def"] = pd.DataFrame([
        (player, g1, HOME, 0, 0, 4),
        (player, g2, AWAY, 16, 100, 25),
        (player, g3, HOME, 2, 10, 0),
        (player, g3, HOME, 3, 15, 0),
        (player, g4, HOME, 9, 90, 7),
    ], columns=["id", "game_id", "team", "def_targets", "def_yards_allowed", "def_pressures"])
    card = site.run(now=AFTER).player("LB")
    assert card["box_source"] == "Pro Football Reference"
    assert card["box"]["tgt_allowed"] == dict(a=0, l3=0, p=None, range=None, games=1, last3_games=1)
    assert card["box"]["pressures"]["a"] == 4
    assert not {"tgt_allowed", "yds_allowed", "pressures"} & card["projection"].keys()


# ---------------------------------------------------------------- week 16 of 2026, on the downloaded files
@pytest.fixture(scope="module")
def real(tmp_path_factory):
    if not (data.DATA / "roster_weekly_2026.parquet").exists():
        pytest.skip("needs the nflverse download: python -m webdata --season 2026 --week 16 --out <folder>")
    saved = files._load((data.HERE.parent / "data" / "matchup_projections" / "2026_16.json").read_text("utf8"))["games"]
    s = Site(tmp_path_factory.mktemp("real"))
    s.saved = [g for g in saved if files.before_kickoff(g)]  # the other one was saved late, in an older format without ids
    t = tables.load(2026, 16)
    t.games.loc[t.games.week == 16, ["home_score", "away_score"]] = np.nan
    files.publish(s.saved, t, 2026, 16, s.store, s.out, now=pd.Timestamp("2026-12-25 09:00"))
    return s


def test_real_reserve_list_is_the_roster_file(real):
    r = data.read("roster_weekly_2026")
    r = r[(r.week == 16) & r.status.isin(["RES", "EXE", "SUS"])]
    want = r.groupby("team").gsis_id.apply(set)
    for code in TEAMS:
        t = real.team(code)
        assert {p["id"] for p in t["reserve"]} == want.get(code, set()), code
        assert not {p["id"] for p in t["players"]} & want.get(code, set())


def test_real_starters_are_the_listed_ones(real):
    g = data.read("games")
    g = g[g.game_id.isin([x["id"] for x in real.saved])]
    assert len(g) >= 15
    for x in g.itertuples():
        for code, qb in ((x.home_team, x.home_qb_id), (x.away_team, x.away_qb_id)):
            q = [p for p in real.team(code)["players"] if p["pos"] == "QB"]
            t = real.team(code)
            out = {p["id"] for p in t["reserve"]} | {p["id"] for p in t["injuries"] if p["status"] in ("Out", "Doubtful", "Inactive")}
            assert len(q) == 1, code
            assert (q[0]["id"], q[0]["starter"]) == (qb, "listed") or ((pd.isna(qb) or qb in out) and q[0]["starter"] == "predicted"), code


def test_real_averages_equal_nflverse(real):
    s, n = data.read("stats_player_week_2026"), data.read("snap_counts_2026")
    totals = s.groupby(["game_id", "team"])[["targets", "carries"]].sum()
    s = s.join(totals.add_suffix("_team"), on=["game_id", "team"])
    # Derive each share from the player count and team game total.
    s["tgt_share"] = s.targets.div(s.targets_team).fillna(0)
    s["car_share"] = s.carries.div(s.carries_team).fillna(0)
    pfr = data.read("players", ["gsis_id", "pfr_id"]).set_index("gsis_id").pfr_id
    games, seen, missed = data.read("games").set_index("game_id"), set(), set()
    for code in TEAMS:
        for p in real.team(code)["players"]:
            if p["pos"] == "OL" or (p["pos"] in seen and p["pos"] in missed):
                continue
            rows = s[(s.player_id == p["id"]) & (s.week <= 16)].set_index("game_id")
            on_field = set(rows.index) | set(n[(n.pfr_player_id == pfr[p["id"]]) & (n.week <= 16)].game_id)
            if not on_field:
                continue
            order = sorted(on_field, key=lambda g: games.week[g])
            assert p["season"]["games"] == len(on_field) and [g["week"] for g in p["last3"]] == [games.week[g] for g in order[-3:]]
            assert set(p["season"]["averages"]) == set(SHOW[p["pos"]]) and all(set(g["stats"]) == set(SHOW[p["pos"]]) for g in p["last3"]), p["name"]
            for k, mean in p["season"]["averages"].items():
                x = rows.def_tackles_solo + rows.def_tackles_with_assist + rows.def_tackle_assists if k == "tackles" else rows[k]
                assert mean == pytest.approx(x.sum() / len(on_field), abs=.0006), (p["name"], k)
                assert [g["stats"][k] for g in p["last3"]] == pytest.approx([x.get(g, 0) for g in order[-3:]], abs=.006), (p["name"], k)
            seen.add(p["pos"])
            club = games[(games.season == 2026) & (games.week < 16) & ((games.home_team == code) | (games.away_team == code))]
            if len(on_field) < len(club):
                missed.add(p["pos"])
    assert seen == set(SHOW) and missed


def test_roster_espn_ids_require_unique_team_and_player_links():
    from webdata.lineup import espn_ids

    roster = pd.DataFrame([
        ("BAL", "unique", 11.0),
        ("BAL", "dupe_espn", 12.0),
        ("BAL", "dupe_espn", 14.0),
        ("CIN", "other", 12.0),
        ("BAL", "traded", 13.0),
        ("CIN", "traded", 13.0),
        ("CIN", "missing", None),
    ], columns=["team", "player_id", "espn_id"])
    assert espn_ids(roster) == {"BAL": {"unique": "11"}}
