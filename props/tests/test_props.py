"""Offline tests on made-up lines: python -m pytest props/tests"""
import io

import numpy as np
import pandas as pd
import pytest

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


def test_an_event_split_between_two_games_is_left_out():
    x = lines.pair(pd.DataFrame(raw("8", "j.love", "p3") + raw("9", "j.goff", "p4")))
    assert lines.match(x, GAMES, ROSTER).empty


def test_lines_taken_during_a_game_are_left_out():
    x = lines.pair(pd.DataFrame(raw() + raw("8", over=-900, under=500) + raw("9", line=20.5) + raw("9", line=61.5, book=68)))
    assert lines.usable(x).tolist() == [True, False, False]


def test_payout_and_settle():
    d = pd.DataFrame(dict(result=[70., 50., 60.], line=[60.] * 3, over=[150.] * 3, under=[-200.] * 3))
    assert backtest.settle(d, np.array(["over"] * 3)).tolist() == [1.5, -1, 0]
    assert backtest.settle(d, np.array(["under"] * 3)).tolist() == [-1, .5, 0]


def test_game_lines_read_home_as_over():
    g = pd.DataFrame([dict(season=2026, week=16, game_id="g1", spread_line=3.5, home_spread_odds=-110, away_spread_odds=-110, total_line=44.5, over_odds=-110,
                           under_odds=-110, home_moneyline=-200, away_moneyline=170)])
    t = pd.DataFrame([dict(game_id="g1", is_home_side=1, points=27, opp_points=20, own_points=21., opp_own_points=20.)])
    d = backtest.grade_games(t, lines.game_lines(g)).set_index("stat")
    assert d.result.tolist() == [7, 47, 1] and d.ours[["spread", "total"]].tolist() == [1, 41]
    assert backtest.settle(d, np.array(["over", "over", "under"])).round(2).tolist() == [.91, .91, -1]
    assert .5 < d.ours["winner"] < d.base["winner"] < .67


def test_backtest_finds_a_planted_edge_and_no_other():
    rng, n = np.random.default_rng(3), 4000
    base = dict(season=np.repeat([2023, 2024, 2025, 2026], n // 4), week=1, line=50.5, over=-110., under=-110., chance=.5)
    game = [f"g{i // 5}" for i in range(n)]
    truth = rng.normal(50.5, 10, n)
    frames = [pd.DataFrame(dict(base, stat=s, game_id=game, base=50.5, ours=o, result=truth + rng.normal(0, 10, n))) for s, o in (("known", truth), ("noise", rng.normal(50.5, 10, n)))]
    d = pd.concat(frames, ignore_index=True)
    r = backtest.run(d, d)["stats"]
    assert r["known"]["edge"] and not r["noise"]["edge"]
    sharp = d.assign(**dict.fromkeys(["line", "base"], np.where(d.stat == "known", d.ours, d.line)))  # the books already knew, so the consensus win was never on offer
    assert not backtest.run(d, sharp)["stats"]["known"]["edge"]
    later = d[d.season == 2026]
    assert backtest.confirm(r, later, later) == {"known": True}  # noise had no edge to check
    assert backtest.confirm(r, later, later[later.game_id == later.game_id.iloc[0]]) == {"known": False}  # too few picks at the books to say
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
    moved = site()
    moved["games"][0]["kickoff"] = "2026-12-26T09:00:00"  # 14:00 UTC, before the line was collected
    assert publish.build(moved, x, record(True), first, NOW)["games"] == {}


def test_bets_lock_at_kickoff_and_are_graded():
    x = lines.match(lines.pair(pd.DataFrame(raw(pid="p1"))), GAMES, ROSTER)
    props = publish.build(site(), x, record(False), None, NOW)
    bets = publish.place(site(), props, None, NOW)
    assert [(b["side"], b["edge"]) for b in bets] == [("over", False)]  # an unproven stat is bet on paper, never called an edge
    later = NOW + pd.Timedelta(days=1)
    none = dict(games={}, stats={}, counted=set(), played=set())
    open_ = publish.ledger(2026, publish.grade(bets, none))
    assert publish.place(site(), dict(games={}), open_, NOW) == []  # not started: today's picks replace it
    kept = publish.place(site(), dict(games={}), open_, later)
    assert len(kept) == 1 and open_["all"]["open"] == 1
    for r, profit in ((dict(none, stats={("g1", "p1"): dict(receiving_yards=61)}), 90.91), (dict(none, counted={"g1"}, played={("g1", "p1")}), -100), (dict(none, counted={"g1"}), 0)):
        assert publish.grade(kept, r)[0]["profit"] == profit
    assert publish.ledger(2026, publish.grade(kept, none))["edge"]["bets"] == 0


def test_game_lines_are_published_and_bet():
    g = pd.DataFrame([dict(season=2026, week=16, game_id="g1", spread_line=3.5, home_spread_odds=-110, away_spread_odds=-110, total_line=np.nan, over_odds=-110,
                           under_odds=-110, home_moneyline=-200, away_moneyline=170)])
    w = site()
    w["games"][0]["home"]["own_points"], w["games"][0]["away"]["own_points"] = 30., 17.
    r = dict(record(True), stats={s: dict(scale=10., weights=[0., 1.], least=.02, edge=True) for s in lines.GAME})
    p = publish.build(w, lines.game_lines(g).assign(updated=NOW, player_id=None), r, None, NOW)
    assert [(q["stat"], q["ours"], q["pick"]) for q in p["games"]["g1"]][0] == ("spread", 13., "over")
    assert [q["stat"] for q in p["games"]["g1"]] == ["spread", "winner"]
    b = publish.grade(publish.place(w, p, None, NOW), dict(games={"g1": lines.game_numbers(20, 17, 1.)}, stats={}, counted=set(), played=set()))
    assert b[0]["profit"] == -100


def test_a_locked_bet_stays_when_its_game_is_moved_later():
    x = lines.match(lines.pair(pd.DataFrame(raw(pid="p1"))), GAMES, ROSTER)
    old = publish.ledger(2026, publish.grade(publish.place(site(), publish.build(site(), x, record(False), None, NOW), None, NOW), dict(games={}, stats={}, counted=set(), played=set())))
    later, moved = NOW + pd.Timedelta(days=1), site()
    moved["games"][0]["kickoff"] = "2026-12-29T19:00:00"
    fresh = publish.build(moved, x.assign(line=70.5, base=70.5, updated=later), record(False), None, later)
    assert fresh["games"]["g1"][0]["rule"]
    for props in (fresh, dict(games={})):
        assert [b["line"] for b in publish.place(moved, props, old, later)] == [60.5]


def test_no_bet_where_the_news_is_ahead_of_our_numbers():
    x = lines.match(lines.pair(pd.DataFrame(raw(pid="p1") + raw("8", "j.love", "p3"))), GAMES, ROSTER)
    w = site()
    w["games"][0]["status"] = "upcoming"
    w["games"][0]["home"]["players"]["RB"] = [dict(id="p9", name="Lead Back", snap=.6), dict(id="p8", name="Deep Reserve", snap=.05)]
    def rule(out):
        p = publish.build(w, x, record(True), None, NOW)
        publish.hold(w, p, out)
        return p["games"]["g1"][0]["rule"]
    assert [rule(o) for o in (set(), {"p8"}, {"p9"}, {"p1"})] == ["over", "over", None, None]


def test_an_edge_needs_the_whole_check():
    x = lines.match(lines.pair(pd.DataFrame(raw(pid="p1"))), GAMES, ROSTER)
    assert [publish.build(site(), x, record(True, (2026, 6, w)), None, NOW)["games"]["g1"][0]["pick"] for w in (14, 15)] == [None, "over"]


def test_without_injury_news_placed_bets_stay_and_none_are_added(monkeypatch):
    x = lines.match(lines.pair(pd.DataFrame(raw(pid="p1"))), GAMES, ROSTER)
    old = publish.ledger(2026, publish.grade(publish.place(site(), publish.build(site(), x, record(False), None, NOW), None, NOW), dict(games={}, stats={}, counted=set(), played=set())))
    fresh = publish.build(site(), x.assign(line=70.5, base=70.5), record(False), None, NOW)
    assert [b["line"] for b in publish.place(site(), fresh, old, NOW, blind=True)] == [60.5]
    assert publish.place(site(), fresh, None, NOW, blind=True) == []
    monkeypatch.setattr(publish.data, "read", lambda *a: pd.DataFrame(dict(gsis_id=["p1"], espn_id=["1"])))
    monkeypatch.setattr(publish.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b'{"injuries": []}'))
    with pytest.raises(ValueError):
        publish.ruled_out()
