"""Offline tests on made-up lines: python -m pytest props/tests"""
import numpy as np
import pandas as pd

from props import backtest, lines, publish

NOW = pd.Timestamp("2026-12-26 20:00")


def raw(player="7", name="a.st brown", pid=None, line=60.5, over=-110, under=-110, book=15, event=1, stat="receiving_yards"):
    base = dict(bet_type=stat, event_id=event, book_id=book, action_network_player_id=player, period="event", join_name=name, player_id=pid,
                season=2026, week=16, last_updated=NOW - pd.Timedelta(hours=5), value=line)
    return [dict(base, side="over", odds=over), dict(base, side="under", odds=under)]


GAMES = pd.DataFrame([dict(season=2026, week=16, game_id="g1", home_team="DET", away_team="GB"), dict(season=2026, week=16, game_id="g2", home_team="KC", away_team="LV")])
ROSTER = pd.DataFrame([dict(season=2026, week=16, team=t, player_id=i, full_name=n) for t, i, n in
                       (("DET", "p1", "Amon-Ra St. Brown"), ("DET", "p2", "Jared Goff"), ("GB", "p3", "Jordan Love"), ("KC", "p4", "Jared Goff Jr."))])


def test_names():
    assert [lines.short(n) for n in ("Amon-Ra St. Brown", "Marvin Harrison Jr.", "Ja'Marr Chase", "Jaxon Smith-Njigba")] == ["a.st brown", "m.harrison", "j.chase", "j.smithnjigba"]


def test_missing_id_is_found_and_a_namesake_elsewhere_is_dropped():
    x = lines.pair(pd.DataFrame(raw() + raw("8", "j.love", "p3") + raw("9", "j.goff", "p2") + raw("10", "j.goff", "p4", stat="receptions")))
    m = lines.match(x, GAMES, ROSTER)
    assert set(m.player_id) == {"p1", "p2", "p3"} and set(m.game_id) == {"g1"}


def test_lines_taken_during_a_game_are_left_out():
    x = lines.pair(pd.DataFrame(raw() + raw("8", over=-900, under=500) + raw("9", line=20.5) + raw("9", line=61.5, book=68)))
    assert lines.usable(x).tolist() == [True, False, False]


def test_payout_and_settle():
    d = pd.DataFrame(dict(result=[70., 50., 60.], line=[60.] * 3, over=[150.] * 3, under=[-200.] * 3))
    assert backtest.settle(d, np.array(["over"] * 3)).tolist() == [1.5, -1, 0]
    assert backtest.settle(d, np.array(["under"] * 3)).tolist() == [-1, .5, 0]


def test_backtest_finds_a_planted_edge_and_no_other():
    rng, n = np.random.default_rng(3), 4000
    base = dict(season=np.repeat([2023, 2024, 2025, 2026], n // 4), week=1, line=50.5, over=-110., under=-110., chance=.5)
    game = [f"g{i // 5}" for i in range(n)]
    truth = rng.normal(50.5, 10, n)
    frames = [pd.DataFrame(dict(base, stat=s, game_id=game, ours=o, result=truth + rng.normal(0, 10, n))) for s, o in (("known", truth), ("noise", rng.normal(50.5, 10, n)))]
    d = pd.concat(frames, ignore_index=True)
    r = backtest.run(d, d)["stats"]
    assert r["known"]["edge"] and not r["noise"]["edge"]
    sharp = d.assign(line=np.where(d.stat == "known", d.ours, d.line))  # the books already knew, so the consensus win was never on offer
    assert not backtest.run(d, sharp)["stats"]["known"]["edge"]
    later = d[d.season == 2026]
    assert backtest.confirm(r, later, later) == {"known": True}  # noise had no edge to check
    assert backtest.confirm(r, later.assign(result=rng.normal(50.5, 10, len(later))), later) == {"known": False}


def site(made="x"):
    side = lambda code, rows: dict(code=code, players=dict(WR=rows))
    return dict(season=2026, week=16, games=[dict(id="g1", made=made, kickoff="2026-12-27T13:00:00", away=side("GB", []),
                home=side("DET", [dict(id="p1", name="Amon-Ra St. Brown", pos="WR", receiving_yards=80.)]))])


def record(edge, checked=(2026, 6, 16)):
    return dict(judged=[2025, 2026, 5], checked=checked, tried=6, stats=dict(receiving_yards=dict(scale=20., weights=[0., .5], least=.02, edge=edge)))


def test_publish_picks_only_with_an_edge_and_only_fresh_lines():
    x = lines.match(lines.pair(pd.DataFrame(raw() + raw("8", "j.love", "p3"))), GAMES, ROSTER)
    first = publish.build(site(), x, record(True), None, NOW)
    assert [(r["line"], r["ours"], r["pick"]) for r in first["games"]["g1"]] == [(60.5, 80., "over")]
    assert publish.build(site(), x, record(False), None, NOW)["games"]["g1"][0]["pick"] is None
    assert publish.build(site(), x, record(True, None), None, NOW)["games"]["g1"][0]["pick"] is None  # won the test, not checked yet
    assert publish.build(site(), x.assign(updated=NOW - pd.Timedelta(days=5)), record(True), None, NOW)["games"] == {}
    after = publish.build(site(), x.assign(line=10.), record(True), first, NOW + pd.Timedelta(days=1))
    assert after["games"] == first["games"]  # started: the lines from before stay
