"""python -m pytest season/tests. The real-season check needs nflverse's schedule file and is skipped without it."""
import pandas as pd
import pytest

from matchup import data
from matchup.context import DIV, DIVISIONS, TEAMS

from season import simulate
from season.standings import CONFERENCES, Table


def schedule(played=lambda i: True):
    """A small made-up season: everyone meets division mates twice and the rest of its conference once."""
    rows = []
    for h in TEAMS:
        for a in TEAMS:
            if h != a and DIV[h][:3] == DIV[a][:3] and (DIV[h] == DIV[a] or h < a):
                rows.append((h, a, 7.0 if played(len(rows)) else None, 0.0))
    return rows


def test_counts_add_up_and_runs_repeat():
    games = schedule(lambda i: i % 3 == 0)
    rating = dict.fromkeys(TEAMS, 0.0)
    for season, n in ((2019, 6), (2024, 7)):
        a = simulate.run(games, season, rating, 1.5, sims=200, tau=1.5, seed=3, tie_rate=.01)
        assert a == simulate.run(games, season, rating, 1.5, sims=200, tau=1.5, seed=3, tie_rate=.01)
        chances, seeds = a[0], a[1]
        for c in CONFERENCES:
            mine = [t for t in TEAMS if DIV[t].startswith(c)]
            assert sum(chances["playoffs"][t] for t in mine) == pytest.approx(n)
            for k in range(n):
                assert sum(seeds[t][k] for t in mine) == pytest.approx(1)
        assert sum(chances["super_bowl"].values()) == pytest.approx(1)


def test_doubt_leaves_each_game_at_the_model_chance():
    """One game left to decide the division: its winner should be the division winner as often as the model says."""
    games = [(h, a, 1.0 if "BUF" in (h, a) else m, e) for h, a, m, e in schedule()]
    a, b = DIVISIONS["NFC West"].split()[:2]
    games = [g for g in games if {g[0], g[1]} != {a, b}] + [(a, b, None, 6.0)]
    for tau in (0, 4):
        w = simulate.run(games, 2024, dict.fromkeys(TEAMS, 0.0), 0, sims=4000, tau=tau)[2]
        already = sum((m > 0) == (h == a) for h, x, m, _ in games if m is not None and a in (h, x))
        assert w[a] - already == pytest.approx(simulate.home_chance(6.0), abs=.02)


def test_settled_never_contradicts_a_finished_season():
    half = schedule(lambda i: i % 2 == 0)
    early = simulate.settled(half, 2024)
    final = simulate.run(half, 2024, dict.fromkeys(TEAMS, 0.0), 0, sims=300)[0]
    for t, known in early.items():
        for k, v in known.items():
            assert final[k][t] == (1 if v == "clinched" else 0), (t, k, v)


@pytest.mark.skipif(not (data.DATA / "games.parquet").exists(), reason="no schedule file")
def test_real_seeds():
    """Seeding every season since 2002 must give the pairings that were really played in the first round and after the byes."""
    g = data.games(range(2002, 2026))
    drawn = []
    for season, s in g.groupby("season"):
        table = Table([(r.home_team, r.away_team, r.result) for r in s[s.playoff == 0].itertuples()], {t: i for i, t in enumerate(TEAMS)})
        n = simulate.spots(season)
        wc, div = s[s.game_type == "WC"], s[s.game_type == "DIV"]
        real = {(r.home_team, r.away_team) for r in wc.itertuples()}
        for c in CONFERENCES:
            seeds, _ = table.seeds(c, n)
            want = {(seeds[i], seeds[n - 1 - (i - (8 - n))]) for i in range(8 - n, 4)}
            assert want <= real, (season, c, seeds)
            # after the first round the top seed hosts the lowest one left, and the other two meet
            winners = {(r.home_team if r.result > 0 else r.away_team) for r in wc.itertuples()}
            left = [t for i, t in enumerate(seeds) if i < 8 - n or t in winners]
            want = {(left[0], left[3]), (left[1], left[2])}
            assert want == {(r.home_team, r.away_team) for r in div.itertuples() if DIV[r.home_team].startswith(c)}, (season, c, seeds)
        if table.coin_used:
            drawn.append(season)
    print("seasons that needed a random draw:", drawn)


def test_a_cancelled_game_and_a_tie_do_not_clinch_the_wrong_team():
    """2022: a team at 13-3 finishes above a division mate at 13-3-1."""
    mates = DIVISIONS["AFC East"].split()
    a, b = mates[:2]
    others = [t for t in TEAMS if t not in mates]
    games = [(a, t, 1.0, 0.0) for t in others[:13]] + [(a, t, -1.0, 0.0) for t in others[13:16]]
    games += [(b, t, 1.0, 0.0) for t in others[:13]] + [(b, t, -1.0, 0.0) for t in others[13:16]] + [(b, others[16], 0.0, 0.0)]
    assert simulate.settled(games, 2022)[a].get("division") != "out"
    assert simulate.settled(games, 2022)[b].get("division") != "clinched"


def test_drawn_seeds_follow_the_first_round_really_played():
    """Two identical division mates, so only the draw orders them: every run must use the order that was really played."""
    x, y = DIVISIONS["AFC East"].split()[:2]
    power = {t: -i for i, t in enumerate(TEAMS)}
    power[x] = power[y] = 1
    games = [(h, a, float((power[h] > power[a]) - (power[h] < power[a])), 0.0) for h, a, _, _ in schedule()]
    rating = dict.fromkeys(TEAMS, 0.0)
    for first, second in ((x, y), (y, x)):
        table = Table([g[:3] for g in games], {t: 2 if t == first else 1 if t == second else 0 for t in TEAMS})
        real = set().union(*(simulate.first_round(table.seeds(c, 7)[0]) for c in CONFERENCES))
        division = simulate.run(games, 2024, rating, 0, sims=50, wildcard=real)[0]["division"]
        assert division[first] == 1 and division[second] == 0


def test_a_team_beaten_in_the_playoffs_never_comes_back():
    games = schedule()
    rating = dict.fromkeys(TEAMS, 0.0)
    first = simulate.run(games, 2024, rating, 0, sims=50)[0]
    champ = max(first["super_bowl"], key=first["super_bowl"].get)
    other = next(t for t in TEAMS if DIV[t] != DIV[champ])
    after = simulate.run(games, 2024, rating, 0, sims=50, decided={frozenset((champ, other)): other})[0]
    assert after["super_bowl"][champ] == 0 and after["conference"][champ] == 0
