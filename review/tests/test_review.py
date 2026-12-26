import json

import numpy as np
import pandas as pd
import pytest

from review import facts, lines, sort, tables


def game_row(**kw):
    base = dict(team="AAA", opp="BBB", margin=3., proj=3., spread=3., total=45., proj_total=45., margin_reach=16., total_low=28., total_high=62., indoor=0, wind=5., rain=0, snow=0,
                ot_points=0., qb_lost=0., freak_tds=0, freak_usual=.3, plays=125, proj_plays=125., per_play=.36, **{f"pts_{k}": 0. for k in ("qb_left", "wrong_starter", "left_off", "left_def", "out_off", "out_def")})
    base.update({p: 0. for p in facts.PARTS} | {f"exp_{p}": 0. for p in facts.PARTS})
    return pd.Series({**base, **kw})


def test_a_miss_inside_the_range_is_only_ever_variance():
    r = game_row(margin=-12., turnovers=-14., pts_qb_left=-9.)
    causes, pick, _ = sort.judge(r, None)
    assert pick == "variance" and {c["cause"] for c in causes} >= {"turnovers", "qb_left"}


def test_outside_the_range():
    assert sort.judge(game_row(margin=-27., turnovers=-15.), None)[1] == "turnovers"
    assert sort.judge(game_row(margin=-27., turnovers=15.), None)[1] == "outplayed"  # turnovers helped the other way
    assert sort.judge(game_row(margin=-27., pts_qb_left=-8.), None)[1:] == ("qb_left", "medium")
    assert sort.judge(game_row(margin=-27., spread=-6.), None)[1] == "line_knew"
    assert sort.judge(game_row(margin=-27., spread=None), None)[1:] == ("outplayed", "low")  # no reason found, and it says so


def test_total_parts_add_up_and_weather_is_never_a_sure_cause():
    r = game_row(total=17., wind=22., plays=110)
    assert sum(sort.total_parts(r).values()) == pytest.approx(17 - 45)
    assert sort.judge(r, None)[1:] == ("weather", "low")
    assert sort.judge(game_row(total=17., wind=22., indoor=1), None)[1] == "scoring"


def plays(**kw):
    base = dict(game_id="g", home_team="AAA", away_team="BBB", posteam="AAA", epa=1., play_type="pass", special_teams_play=0, interception=0, fumble_lost=0, down=1, qb_dropback=1,
                home_score=10, away_score=3)
    return {**base, **kw}


def test_parts_add_up_to_the_real_margin():
    p = pd.DataFrame([plays(), plays(posteam="BBB", interception=1, epa=-4.), plays(play_type="run", qb_dropback=0), plays(down=3, epa=2.), plays(play_type="no_play"), plays(play_type="punt", special_teams_play=1, epa=-.5)])
    out = facts.points_from(p).loc["g"]
    assert out.sum() == pytest.approx(7) and out.turnovers == 4 and out.late_downs == 2 and out.kicks == -.5


def test_split_adds_up():
    assert sum(lines.split(60, 8, 34, 12, 3, 28).values()) == pytest.approx(12 - 60)


def test_ranges_use_earlier_seasons_only():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"season": np.repeat([2020, 2021, 2022], 400), "pos": "K", "snap": 1., "p_fg_made": rng.uniform(1, 2, 1200), "fg_made": rng.poisson(1.5, 1200).astype(float)})
    for s in ("low", "high"):
        changed = d.copy()
        changed.loc[d.season == 2022, "fg_made"] = 9
        a, b = lines.ranges(d, 2021)[f"{s}_fg_made"], lines.ranges(changed, 2021)[f"{s}_fg_made"]
        assert a.notna().all() and a.equals(b)


def test_only_a_file_made_before_kickoff_counts_as_saved(tmp_path, monkeypatch):
    g = dict(kickoff="2026-09-13T13:00:00", started=False)
    week = dict(made="2026-09-13T18:00:00+00:00", games=[dict(g, id="late"), dict(g, id="early", made="2026-09-13T15:00:00+00:00"), dict(g, id="flagged", started=True, made="2026-09-13T15:00:00+00:00")])
    (tmp_path / "2026_1.json").write_text(json.dumps(week))
    monkeypatch.setattr(tables, "SAVED", tmp_path)
    assert list(tables.saved_games()) == ["early"]  # 18:00 UTC is 2 PM Eastern, after kickoff


def test_a_muffed_punt_is_charged_to_the_team_that_dropped_it(monkeypatch):
    p = pd.DataFrame([plays(play_type="punt", special_teams_play=1, fumble_lost=1, fumbled_1_team="BBB", td_team=None, defteam="BBB")])
    monkeypatch.setattr(facts.data, "read", lambda *a, **k: p.copy())
    assert facts.plays(2026).loser.tolist() == ["BBB"]


def test_nobody_is_absent_before_snap_counts_are_out():
    d = pd.DataFrame({"game_id": ["a"] * 25 + ["b"] * 25, "snap": [1.] * 25 + [1., 1.] + [None] * 23})
    assert facts.has_snaps(d).groupby(d.game_id).first().to_dict() == {"a": True, "b": False}


def test_a_result_on_the_edge_of_the_range_shown_is_inside_it():
    assert sort.inside(game_row(proj=-2.35, margin=14., margin_reach=16.33))


def test_special_teams_only_is_not_a_scratch():
    d = pd.DataFrame(dict(game_id="g", team="AAA", player_id=["a", "b"], pos="LB", season=2026, week=7, kickoff=pd.Timestamp("2026-10-25"), exp_snap=.7, snap=0., played=[1., 0.], hurt=0, qb1=0,
                          report_status=None, report_primary_injury=None, rating=70.))
    away = facts.lineup(d, pd.DataFrame(columns=["game_id", "player_id", "qtr"]))
    assert away[["player_id", "kind"]].values.tolist() == [["b", "scratch"]]


def test_a_saved_file_decides_who_was_expected(monkeypatch):
    side = {"players": {"OL": [dict(id="a", pos="OL", snap=.98)], "QB": [dict(id="q", pos="QB", snap=.95)]}}
    monkeypatch.setattr(tables, "saved_games", lambda: {"g": dict(home=side, away={"players": {}})})
    pl = pd.DataFrame(dict(game_id=["g", "g", "g", "g", "old"], player_id=["a", "b", "q", "r", "a"], pos=["OL", "OL", "QB", "QB", "OL"], exp_snap=[.2, .9, .1, .9, .4], qb1=[0., 0., 0., 1., 0.]))
    out = tables.with_saved_snaps(pl)
    assert out.exp_snap.tolist() == [.98, 0, .95, 0, .4] and out.qb1.tolist() == [0, 0, 1, 0, 0]


def test_a_special_teams_snap_counts_as_playing(monkeypatch):
    monkeypatch.setattr(facts.data, "read_seasons", lambda *a: pd.DataFrame(dict(game_id=["g", "g"], pfr_player_id=["A1", "B1"], st_snaps=[11, 0])))
    monkeypatch.setattr(facts.data, "id_map", lambda: pd.DataFrame(dict(pfr_id=["A1", "B1"], gsis_id=["a", "b"])))
    out = facts.on_special_teams(pd.DataFrame(dict(game_id="g", player_id=["a", "b"], played=[0., 0.])), 2026)
    assert out.played.tolist() == [1, 0]
