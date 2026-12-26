"""Offline: later results must not move any earlier receiving, passing, rushing, kicking, tackle or team-form input."""
import numpy as np
import pandas as pd

from matchup import passing, players, receiving, rushing, teams

CUT = 6  # results from this week on are changed
RESULTS = ["targets", "carries", "attempts"] + passing.STATS[1:] + ["rushing_yards", "tackles", "fg_att"]


def world(changed=False, weeks=10):
    r, rows, role = np.random.default_rng(1), [], []
    clubs = [f"T{i}" for i in range(8)]
    for season in (2021, 2022, 2023):
        for w in range(1, weeks + 1):
            order = np.roll(clubs, w)
            for i in range(4):
                for t, o in ((order[i], order[7 - i]), (order[7 - i], order[i])):
                    g = dict(game_id=f"{season}_{w:02d}_{i}", season=season, week=w, team=t, opp=o, kickoff=pd.Timestamp(f"{season}-09-03") + pd.Timedelta(days=7 * w))
                    for n, pos in enumerate(("QB", "RB", "RB", "WR", "WR", "LB", "K")):
                        x, today = r.random(len(RESULTS) + 6), r.random(4)
                        if changed and season == 2023 and w >= CUT:
                            x = 1 - x ** 3
                        s = dict(zip(RESULTS, 30 * x))
                        if pos != "QB":
                            s.update({c: 0. for c in passing.STATS})
                        rows.append(dict(g, **s, player_id=f"{t}{n}", pos=pos, played=1., snap=1. if pos == "QB" else .3 + x[-1] / 2, car_share=x[-2], qb1=float(pos == "QB"), hurt=0,
                                         exp_snap=.4 + today[0] / 2, rank=float(n), opp_lead=today[1], pts=20 + today[2], opp_pts=20 + today[3], indoor=0., windy=today[0], cold=0.,
                                         **{f"t_{c}": 20. for c in ("attempts", "carries", "completions", "passing_yards", "passing_tds", "rushing_tds")}))
                        role.append(dict(game_id=g["game_id"], player_id=f"{t}{n}", **dict(zip(rushing.ROLES, np.round(5 * x[:6])))))
    b = pd.DataFrame(rows).sort_values(["kickoff", "game_id", "player_id"]).reset_index(drop=True)
    ew = lambda c, h: b.groupby("player_id")[c].transform(lambda s: s.shift().ewm(halflife=h).mean())
    b["snap_p_f"], b["car_share_s"], b["last_snap"] = ew("snap", 3), ew("car_share", 12), b.groupby("player_id").snap.shift()
    return b, pd.DataFrame(role)


def built(changed):
    b, role = world(changed)
    old = set(b)
    ids = pd.DataFrame(dict(gsis_id=b.player_id.unique(), draft_pick=50., rookie_season=2020))
    n = rushing.add(receiving.add(passing.add(b), ids), role)
    assert n.index.equals(b.index) and (n.player_id == b.player_id).all()
    n["ypc"] = passing.pulled_rate(b, "rushing_yards", "carries", 250)
    n["kick"] = players.kicker_line(b, "fg_att", 2023)
    t = b.groupby(["game_id", "team", "opp", "kickoff", "season"], as_index=False)[["carries", "completions"]].sum()
    t["neutral"], t["is_home_side"], t["p_carries"], t["p_completions"] = 0, (t.team < t.opp).astype(int), 25., 20.
    t["t_tackles"] = players.team_tackles(t, b)
    n = n.set_index(["game_id", "player_id"])[["kick", "ypc"] + [c for c in n if c not in old | {"kick", "ypc"}]]
    return n, t.set_index(["game_id", "team"])[["t_tackles"]]


def test_later_results_move_no_earlier_input():
    for x, y in zip(built(False), built(True)):
        # the first changed week was itself described before it was played, so it may not move either
        early = x.index.get_level_values("game_id") < f"2023_{CUT + 1:02d}"
        pd.testing.assert_frame_equal(x[early], y[early])
        assert not np.allclose(x[~early].fillna(0).astype(float), y[~early].fillna(0).astype(float))


def test_own_form_leaves_points_alone():
    assert "points" not in teams.OWN_FORM and "points" not in teams.LUCK
