"""Offline tests on made-up data. Run: python -m pytest matchup/tests"""
import numpy as np
import pandas as pd
import pytest

from matchup import context, data, features, importance, players, ratings, teams
from matchup.project import SHOW


def schedule(season=2023, weeks=4):
    rows = []
    for w in range(1, weeks + 1):
        for i in range(16):
            order = np.roll(context.TEAMS, w * 5)
            rows.append(dict(game_id=f"{season}_{w:02d}_{i}", season=season, week=w, kickoff=pd.Timestamp(f"{season}-09-03") + pd.Timedelta(days=7 * w),
                             home_team=order[i], away_team=order[31 - i], neutral=0, playoff=0, result=float((i * 7 + w * 3) % 21 - 10)))
    return pd.DataFrame(rows)


def test_elo_ignores_later_results():
    g = schedule()
    a = context.elo(g)
    g.loc[g.week == 4, "result"] = 40.0
    b = context.elo(g)
    pd.testing.assert_frame_equal(a, b)  # week 4 results can only move week 5


def test_elo_is_zero_sum():
    e = context.elo(schedule())
    assert np.isclose(e[e.game_id.str.contains("_04_")][["elo_home", "elo_away"]].to_numpy().sum(), 32 * 1500)


def test_importance_ignores_this_week_and_later():
    g = schedule()
    e = context.elo(g)
    a = context.importance(g, e, sims=200).set_index(["game_id", "team"])
    g.loc[g.week >= 3, "result"] = -g.result
    b = context.importance(g, e, sims=200).set_index(["game_id", "team"])
    wk3 = [i for i in a.index if "_03_" in i[0]]
    pd.testing.assert_frame_equal(a.loc[wk3], b.loc[wk3])


def test_travel_distance_and_date_line():
    tg = pd.DataFrame([dict(game_id="a", season=2026, team="LA", home=1, stadium_id="LAX01"), dict(game_id="b", season=2026, team="LA", home=0, stadium_id="MEL00"),
                       dict(game_id="c", season=2026, team="LA", home=0, stadium_id="NYC01")])
    t = context.travel(tg).set_index("game_id")
    assert t.miles["a"] == 0 and 2400 < t.miles["c"] < 2500 and 7800 < t.miles["b"] < 8000
    assert t.tz_shift["c"] == 3 and abs(t.tz_shift["b"]) <= 12


def test_unknown_stadium_is_an_error():
    with pytest.raises(ValueError, match="XYZ00"):
        context.travel(pd.DataFrame([dict(game_id="a", season=2026, team="LA", home=1, stadium_id="XYZ00")]))


def test_history_never_sees_its_own_game():
    d = pd.DataFrame(dict(player_id=["p"] * 4, x=[10.0, np.nan, 30.0, 1000.0]))
    h = features._ew(d, ["x"], "player_id", 1, "_f").x_f
    assert np.isnan(h[0]) and h[1] == 10 and h[2] == 10  # the missed game is skipped, not a zero
    assert 10 < h[3] < 30


def _perf(n=40, weeks=10, seed=0):
    r = np.random.default_rng(seed)
    true = np.linspace(-1, 1, n)
    rows = [dict(game_id=f"{s}_{w}_{i % 8}", season=s, week=w, player_id=f"p{i}", team=f"T{i % 8}", opp=f"T{(i + 1) % 8}", pos="WR",
                 y=true[i] + r.normal(0, .8), w=30.0) for s in (2020, 2021) for w in range(1, weeks + 1) for i in range(n)]
    pri = pd.DataFrame([dict(season=s, player_id=f"p{i}", pos="WR", z=true[i] + r.normal(0, .8), madden=70 + 10 * true[i]) for s in (2020, 2021) for i in range(n)])
    return pd.DataFrame(rows), pri


PRM = dict(noise=np.log(.64 * 30), prior=np.log(.3), week=np.log(.001), summer=np.log(.05), opp=np.log(.03))


def test_rating_learns_and_does_not_peek():
    perf, pri = _perf()
    a, wk = ratings.run(perf, pri, "WR", PRM)
    late = a[a.game_id.str.startswith("2021")]
    assert np.corrcoef(late.skill, late.y)[0, 1] > np.corrcoef(late.start, late.y)[0, 1] * .95 > .2
    changed = perf.copy()
    changed.loc[(changed.season == 2021) & (changed.week == 10), "y"] += 50
    b, _ = ratings.run(changed, pri, "WR", PRM)
    pd.testing.assert_series_equal(a.skill, b.skill)
    assert wk.week.max() == 11  # there is a rating ready for the next, unplayed week


def test_a_big_game_moves_a_rating_more_with_more_snaps():
    perf, pri = _perf()
    out = {}
    for w in (3.0, 60.0):
        p = perf.copy()
        hit = (p.season == 2021) & (p.week == 9) & (p.player_id == "p5")
        p.loc[hit, ["y", "w"]] = 4.0, w
        _, wk = ratings.run(p, pri, "WR", PRM)
        s = wk[(wk.player_id == "p5") & (wk.season == 2021)].set_index("week").skill
        out[w] = s[10] - s[9]
    assert out[60.0] > out[3.0] > 0


def test_ball_shares_pass_to_whoever_is_left():
    b = pd.DataFrame(dict(game_id="g", team="A", kickoff=pd.Timestamp("2023-09-10"), player_id=["a", "b", "c"], hurt=[3.0, 0, 0], exp_snap=[0, .5, .5], snap_p_f=[.7, .5, .5],
                          tgt_share_f=[.3, .2, .1], tgt_share_s=[.3, .2, .1], car_share_f=0.0, car_share_s=0.0, tgt_share=np.nan, car_share=np.nan,
                          t_attempts=30.0, t_carries=25.0))
    r = players.ball_shares(b)
    assert r.tgt_norm_f[0] == 0 and np.isclose(r.tgt_norm_f[1], 2 / 3) and np.isclose(r.tgt_exp[1], 20)


def test_win_probability_is_symmetric():
    assert teams.win_prob(0) == .5 and np.isclose(teams.win_prob(7) + teams.win_prob(-7), 1) and teams.win_prob(7) > .65


def test_every_factor_column_is_named_once():
    c = teams.columns(market=True)
    assert len(c) == len(set(c))
    assert set(players.OWN) == set(players.STATS)


def test_weather_words():
    assert context.WET.search("Light Rain") and not context.WET.search("Sunny")
    assert context.DRY.search("Cloudy, no chance of rain")


def test_old_team_codes():
    assert list(data.fix_team(pd.Series(["OAK", "SD", "STL", "KC"]))) == ["LV", "LAC", "LA", "KC"]


def test_score_uses_only_unstarted_games_with_stats():
    from matchup.score import score
    side = lambda pts, who: dict(own_points=pts, players=dict(QB=[dict(id=who, pos="QB", **{s: 10.0 for s in SHOW["QB"]})]))
    game = lambda i, started=False: dict(id=i, started=started, spread_home=-3.0, home=side(24, "h"), away=side(20, "a"))
    week = dict(season=2026, week=1, games=[game("won"), game("began", True), game("no_stats")])
    games = pd.DataFrame(dict(game_id=["won", "began", "no_stats"], home_score=[30.0] * 3, away_score=[20.0] * 3))
    row = dict(season=2026, week=1, player_id="h", game_id="won", team="H", targets=0, def_tackles_solo=0, def_tackles_with_assist=0, def_tackle_assists=0, **{s: 7.0 for s in SHOW["QB"]})
    g, p = score([week], games, pd.DataFrame([row]))
    assert g.games.tolist() == [1, 1] and g.loc["ours", "margin_miss"] == 6 and g.loc["line", "margin_miss"] == 13
    assert g.winner_right.to_dict() == {"line": 0.0, "ours": 1.0}
    assert np.isclose(p.rmse.iloc[0], ((3 ** 2 + 10 ** 2) / 2) ** .5)  # the player without a row sat out and counts as zero


def test_score_reads_older_files_and_works_out_shares():
    from matchup.score import score
    who = lambda i, **k: dict(id=i, pos="WR", targets=5.0, receptions=3.0, receiving_yards=40.0, receiving_tds=.2, **k)
    side = lambda q: dict(own_points=20, players=dict(WR=[q]))
    week = dict(season=2026, week=1, games=[dict(id="g", started=False, spread_home=1.0, home=side(who("old")), away=side(who("new", tgt_share=.2)))])
    row = lambda i, t, n: dict(season=2026, week=1, player_id=i, game_id="g", team=t, targets=n, carries=0, def_tackles_solo=0, def_tackles_with_assist=0, def_tackle_assists=0,
                               receptions=3, receiving_yards=40, receiving_tds=0)
    _, p = score([week], pd.DataFrame(dict(game_id=["g"], home_score=[1.0], away_score=[0.0])), pd.DataFrame([row("old", "H", 5), row("new", "A", 3), row("x", "A", 7)]))
    assert p.players["WR", "targets"] == 2 and p.players["WR", "tgt_share"] == 1 and np.isclose(p.rmse["WR", "tgt_share"], .1)


def test_espn_rows_that_contradict_their_own_total_are_dropped():
    from matchup.backtest import ESPN_COLS, consistent
    e = pd.DataFrame(0.0, index=range(2), columns=list(ESPN_COLS)).assign(receptions=5.0, receiving_yards=[60.0, 120.0], projected_points=11.0)
    assert consistent(e).index.tolist() == [0]


def test_rerun_keeps_games_that_kicked_off():
    from matchup.project import keep_started
    old = dict(made="before", games=[dict(id="a", kickoff="2026-12-25T13:00:00", p=1), dict(id="b", kickoff="2026-12-25T16:30:00", p=1)])
    new = [dict(id=i, kickoff="", made="after", p=2) for i in "abc"]
    got = keep_started(new, old, pd.Timestamp("2026-12-25 14:00"))
    assert [(g["p"], g["made"]) for g in got] == [(1, "before"), (2, "after"), (2, "after")]


def test_madden_estimates_count_as_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    d = pd.DataFrame(dict(player_id=["a", "b"], season=2024, overallrating=[80.0, 61.5]))
    d.to_parquet(tmp_path / "madden_2024.parquet")
    d.assign(season=2025, overallrating=[80.0, 61.0], rating_source=["madden", "estimated"]).to_parquet(tmp_path / "madden_2025.parquet")
    assert data.madden([2024, 2025]).player_id.tolist() == ["a", "a"]


def test_place_shares_use_earlier_games_only():
    rows = [dict(game_id=f"g{w}", kickoff=w, team="A", pos="RB", player_id=p, exp_snap=e, hurt=0, snap=np.nan if w == 3 else e, played=float(w < 3),
                 tgt_share=.1, car_share=s) for w, shares in ((1, (.6, .2)), (2, (.8, .1)), (3, (np.nan, np.nan))) for p, e, s in zip("xy", (.7, .3), shares)]
    b = players.place_shares(pd.DataFrame(rows)).set_index(["game_id", "player_id"])
    assert b.car_place.loc["g1"].isna().all() and np.isclose(b.car_place["g2", "x"], .6)
    assert .6 < b.car_place["g3", "x"] < .8 and np.isclose(b.place["g3", "y"], 2)


def test_quarterback_gap_compares_today_with_earlier_starters():
    tg = pd.DataFrame(dict(game_id=["g1", "g2", "g3"], team="A", season=2024, kickoff=[1, 2, 3], points=[20, 20, np.nan], actual_qb=["x", "x", "y"]))
    b = pd.DataFrame([dict(game_id=g, player_id=p, pos="QB", skill=s) for g in ("g1", "g2", "g3") for p, s in (("x", 1.0), ("y", -1.0))])
    u = pd.DataFrame(dict(game_id=["g1", "g2", "g3"], team="A", qb_skill=[1.0, 1.0, -1.0]))
    gap = features.quarterback_gap(u, b, tg).qb_gap
    r = features.FORM["pass_epa"][0]
    assert np.allclose(gap, [1, 1 - r, -1 - (r + r * (1 - r))])


def test_our_own_number_uses_no_betting_line():
    assert not {"streak", "opp_streak", *teams.MARKET} & set(teams.columns())


def test_players_move_halfway_to_the_team_total():
    d = pd.DataFrame(dict(game_id=["old", "old", "new", "new"], team="A", t_carries=[20.0, 20.0, 30.0, 30.0], carries=[12.0, 6.0, np.nan, np.nan]))
    old = d.game_id.eq("old")
    p = players.toward_team(d, "carries", old, ~old, pd.Series([12.0, 6.0], d.index[~old]))
    assert np.allclose(p, [15, 7.5])  # usual part is 18 of 20, so 27 of 30: halfway from 18 to 27


def test_every_model_column_has_a_plain_name():
    cols = set(teams.columns((), market=True)) | set(features.SNAP_X) | {c for s in players.STATS for c in players.cols(s)}
    assert not sorted(c for c in cols if "_" in importance.label(c))
