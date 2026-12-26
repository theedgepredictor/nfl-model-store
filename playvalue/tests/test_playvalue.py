"""No downloads needed: made-up games and plays."""
import json

import numpy as np
import pandas as pd

from playvalue import plays, rate


def play(**k):
    d = dict(down=1, ydstogo=10, yardline_100=60, yards_gained=0, interception=0, fumble=0, fumble_lost=0, touchdown=0)
    return plays.score(pd.DataFrame([{**d, **k}])).iloc[0]


def test_scoring_follows_the_published_rules():
    assert play(yards_gained=4.5).success == 1 and play(yards_gained=2.25).success == .5
    assert play(down=2, yards_gained=6).success == 1 and play(down=3, yards_gained=9).success < 1
    assert play(yards_gained=10).big == 2 and play(yards_gained=40).big == 4  # three and five points with the one for success
    assert play(down=3, ydstogo=20, yards_gained=15).big == 0  # no first down, no bonus
    assert abs(play(down=3, yards_gained=8).success - .54) < 1e-9
    assert play(down=3, yards_gained=3, free_first=True).success == 1  # pass interference moves the chains
    assert play(yards_gained=-3).loss == 1 and play(yards_gained=-8).loss == 1
    assert play(interception=1, touchdown=1).touchdown == 0  # the defense scored it


def league(weeks=range(1, 9), seasons=(2000, 2001), seed=0):
    """Teams with known strengths, so the solver has a right answer."""
    rng, rows = np.random.default_rng(seed), []
    off, de = rng.normal(0, 10, 32), rng.normal(0, 10, 32)
    for s in seasons:
        for w in weeks:
            o = rng.permutation(32)
            for a, b in o.reshape(16, 2):
                for x, y in ((a, b), (b, a)):
                    v = off[x] + de[y] + (5 if x == a else -5)
                    rows.append(dict(season=s, week=w, game_id=f"{s}_{w}_{a}", posteam=rate.TEAMS[x], defteam=rate.TEAMS[y], home_team=rate.TEAMS[a], n=60, n_pass=35, n_run=25, v=60 * v, v_pass=35 * v, v_run=25 * v))
    return pd.DataFrame(rows), off - off.mean(), de - de.mean()


def test_solver_finds_the_true_strengths_and_home_field():
    g, off, de = league()
    o, d, rest = rate.solve(g, ["v"], lam=1e-3)
    assert np.allclose(o[:, 0] - o.mean(), off, atol=.6)
    assert np.allclose(d[:, 0] - d.mean(), de, atol=.6)
    assert abs(rest[1, 0] - 10) < .1  # home against away


def test_later_games_never_change_an_earlier_rating():
    g, *_ = league()
    k = g[["season", "week", "game_id"]].assign(team=g.posteam, st=g.v / 1000)
    weeks = g[["season", "week"]].drop_duplicates()
    late = (g.season == 2001) & (g.week >= 5)
    changed, changed_k = g.copy(), k.copy()
    changed.loc[late, ["v", "v_pass", "v_run"]] *= -7
    changed_k.loc[late, "st"] += 99
    a, b = rate.before(g, k, weeks), rate.before(changed, changed_k, weeks)
    early = (a.season < 2001) | (a.week <= 5)
    pd.testing.assert_frame_equal(a[early], b[early])
    assert not np.allclose(a[~early].pv_total, b[~early].pv_total)


def test_usual_kick_knows_nothing_of_later_weeks():
    rng = np.random.default_rng(1)
    k = pd.DataFrame(dict(play_type="field_goal", bin=rng.integers(5, 9, 400), week=np.repeat(range(1, 9), 50), epa=rng.normal(size=400)))
    later = k.assign(epa=k.epa.where(k.week <= 4, 50.))
    a, b = rate.usual(k, k), rate.usual(later, k)
    assert np.allclose(a[k.week <= 4], b[k.week <= 4]) and not np.allclose(a[k.week > 4], b[k.week > 4])


def test_no_home_edge_at_a_neutral_site():
    g = pd.DataFrame(dict(posteam=["KC", "SF", "KC"], defteam=["SF", "KC", "LV"], home_team=["", "", "KC"]))
    assert rate.sides(g)[2].tolist() == [0, 0, .5]


def test_a_new_starter_moves_the_team_and_later_games_do_not():
    from playvalue import quarterback
    q = pd.DataFrame([dict(season=2001, week=w, posteam=t, qb=b, sum=v * 35., size=35) for w in range(1, 11)
                      for t, b, v in (("KC", "good", 20), ("LV", "bad", -20))])
    ask = pd.DataFrame(dict(season=2001, week=8, team=["KC", "KC", "KC"], qb=["good", "bad", "nobody"]))
    a = quarterback.gap(q, ask, **quarterback.SETTINGS)
    assert abs(a.qb_change[0]) < 1e-9 and a.qb_change[1] < a.qb_change[2] < 0
    q.loc[q.week >= 8, "sum"] *= -5
    pd.testing.assert_frame_equal(a, quarterback.gap(q, ask, **quarterback.SETTINGS))


def test_only_picks_made_before_the_real_kickoff_count(tmp_path):
    from playvalue import live
    at = pd.Timestamp
    g = pd.DataFrame(dict(game_id=["a", "b", "c"], week=[16, 16, 17], home_score=np.nan, kickoff=[at("2026-12-25 16:30"), at("2026-12-25 20:15"), at("2026-12-31 20:15")]))
    assert live.not_started(g, at("2026-12-25 16:31")).game_id.tolist() == ["b"]

    path = tmp_path / "picks" / "2026.jsonl"
    pick = lambda game, kickoff, m: dict(game=game, kickoff=kickoff, margin_without=-m, margin_with=m, home_win_without=.4, home_win_with=.6)
    assert live.write([pick("b", "2026-12-25T20:15:00", 1)], path, at("2026-12-25 20:15:01")) == []  # it started while the forecast ran
    for hour, m in ((18, 1), (19, 2)):
        live.write([pick("b", "2026-12-25T20:15:00", m), pick("t", "2026-12-25T21:00:00", m)], path, at(f"2026-12-25 {hour}:30"))
    lines = [json.loads(x) for x in path.read_text("utf8").splitlines()]
    done = pd.DataFrame(dict(game_id=["b", "t"], kickoff=[at("2026-12-25 19:00"), at("2026-12-25 21:00")], home_score=[24., 20.], away_score=[17., 20.]))
    kept = live.last_before_kickoff(lines, done)  # b was moved up to 19:00, so its 19:30 pick is too late; t ended in a tie
    assert kept.set_index("game").margin_with.to_dict() == {"b": 1, "t": 2}
    n, right, chance, miss = live.tally(kept)["with"]
    assert (n, right, miss) == (1, 1, 4) and abs(chance - .16) < 1e-9
    assert live.last_before_kickoff([], done).empty


def test_a_game_without_both_forecasts_is_not_a_pick():
    from playvalue import backtest
    f = pd.DataFrame(dict(game_id=["a", "a", "b", "b"], season=2018, is_home_side=[1, 0, 1, 0], margin=[-3., 3, 7, -7], points=[20., 23, 27, 20]))
    assert backtest.winners(f, pd.Series([20., np.nan, 24, 20]))[:2] == [1, 100.]
