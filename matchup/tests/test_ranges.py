"""Offline test on made-up data. Fits beside matchup/tests/test_matchup.py."""
import json

import numpy as np
import pandas as pd

from matchup import players, ranges, teams


def made_up(n=4000, seed=0):
    r = np.random.default_rng(seed)
    b = pd.DataFrame({"pos": r.choice(["QB", "RB", "WR", "LB", "K"], n), "hurt": r.choice([0, 1], n, p=[.8, .2])})
    size = r.gamma(2, 1, n)
    for s, (pos, kind) in players.STATS.items():
        p = size * (20 if kind == "yards" else .5 if s in ranges.SMALL else 5)
        b[f"p_{s}"] = np.where(b.pos.isin(pos), p, np.nan)
        b[s] = np.where(r.random(n) < .1, 0, r.poisson(p) if kind == "count" else p * r.gamma(2, .5, n))
    t = pd.DataFrame({f"p_{s}": r.uniform(.3, .6, n) if s.endswith("rate") else r.uniform(5, 30, n) for s in teams.STATS + ["opp_points"]})
    for s in teams.STATS + ["opp_points"]:
        t[s] = t[f"p_{s}"] + r.normal(0, .1 if s.endswith("rate") else 5, n)
    return b, t


def test_ranges_hold_on_games_they_were_not_fitted_on():
    table = json.loads(json.dumps(ranges.fit(*made_up())))  # as saved and read back
    b, t = made_up(seed=1)
    for pos, s in (("QB", "passing_yards"), ("WR", "receiving_yards"), ("RB", "rushing_yards"), ("LB", "tackles")):
        for hurt in (0, 1):
            d = b[(b.pos == pos) & (b.hurt == hurt)]
            lo, hi = ranges.player_range(table, s, pos, hurt, d[f"p_{s}"]).T
            assert (lo >= 0).all() and (hi >= lo).all() and .7 < d[s].between(lo, hi).mean() < .92, (pos, s, hurt)
    d = b[b.pos == "WR"]
    p = ranges.chance(table, "receiving_tds", "WR", d.p_receiving_tds)
    assert abs(p.mean() - (d.receiving_tds >= 1).mean()) < .05 and (np.diff(p[np.argsort(d.p_receiving_tds)]) >= 0).all()
    bust, boom, level = ranges.swing(table, "WR", d.p_receiving_yards)
    assert abs(bust.mean() - (d.receiving_yards < .5 * d.p_receiving_yards).mean()) < .05 and set(level) <= {0, 1, 2}
    lo, hi = ranges.team_range(table, "margin", t.p_points - t.p_opp_points).T
    assert .75 < (t.points - t.opp_points).between(lo, hi).mean() < .85 and (lo < 0).any()


def test_saved_fields():
    table = ranges.fit(*made_up())
    f = ranges.player_fields(table, "RB", 0, {"rushing_yards": 60., "receiving_yards": 20., "rushing_tds": .5, "carries": 12., "targets": np.nan})
    assert set(f["range"]) == {"rushing_yards", "receiving_yards", "carries"} and set(f["any"]) == {"rushing_tds"}
    assert f["swing"]["stat"] == "scrimmage_yards" and f["swing"]["level"] in ranges.LEVELS
    assert "swing" not in ranges.player_fields(table, "K", 0, {"fg_made": 1.5})
    low, high = ranges.team_fields(table, {"points": 24.})["points"]
    assert low < 24 < high
    g, h = ranges.game_fields(table, 27., 20.), ranges.game_fields(table, 20., 27.)
    assert g["total"] == h["total"] and g["margin_home"][0] < 7 < g["margin_home"][1]
    json.dumps([f, g])


def test_seasons_without_projections_change_nothing():
    b, t = made_up()
    early_b, early_t = b.head(500).copy(), t.head(500).copy()
    for d in (early_b, early_t):
        d[[c for c in d if c.startswith("p_")]] = np.nan
    table = ranges.fit(b, t)
    assert ranges.fit(pd.concat([early_b, b], ignore_index=True), pd.concat([early_t, t], ignore_index=True)) == table
    assert "NaN" not in json.dumps(table)
