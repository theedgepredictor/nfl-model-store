import pandas as pd

from review import ideas, spike


def test_recovery_luck_counts_both_teams_and_skips_balls_out_of_bounds(monkeypatch):
    plays = pd.DataFrame(0, index=range(3), columns=ideas.PLAY).assign(
        game_id="a", play_id=range(3), posteam=["A", "B", "A"], defteam=["B", "A", "B"],
        home_team="A", play_type="run", penalty_type="", fumble=1,
        fumble_lost=[0, 1, 0], fumbled_1_team=["A", "B", "A"], fumble_out_of_bounds=[0, 0, 1])
    monkeypatch.setattr(ideas.data, "read", lambda *args: plays)
    games = ideas._season(2020)
    assert set(games) == ideas.GAME_COLS
    assert games.set_index("team").recovery_luck.to_dict() == {"A": 1., "B": -1.}


def test_first_back_counts_a_missing_row_and_uses_expected_snaps(monkeypatch):
    f = pd.DataFrame(dict(game_id=list("abcde"), team="A", season=2020, week=range(1, 6), kickoff=range(5)))
    regular = f[ideas.KEY].assign(player_id="x", pos="WR", snap=[.9, 0, 0, .2, .8],
                                  hurt=[0, 3, 0, 0, 0], status="ACT", exp_snap=.75).drop(index=2)
    other = f[ideas.KEY].assign(player_id="y", pos="TE", snap=.5, hurt=0, status="ACT", exp_snap=.25)
    defense = other.assign(player_id="z", pos="LB", snap=[.8, 0, 0, .8, .8], hurt=[0, 1, 2, 0, 0])
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: pd.concat([regular, other, defense]))
    out = ideas.first_back(f)
    assert out.first_back.tolist() == [0, 0, 0, .75, 0]
    assert out.first_back_def.eq(0).all()


def test_later_game_cannot_change_earlier_ideas(monkeypatch):
    f = pd.DataFrame(dict(game_id=list("abcde"), team="A", season=[2019, 2020, 2020, 2020, 2020],
                          week=[17, 1, 2, 3, 4], kickoff=range(5), coach=["X", "Y", "Y", "Y", "Y"], qb_id="q"))
    games = f.assign(picks=[1, 0, 1, 0, 0], defended=4, picks_def=1, defended_def=3, recovery_luck=.5,
                     short_field=2., short_field_def=-1., pace_when_ahead=5., plays=60, ahead_plays=20,
                     fourth_quarter=.1, fourth_quarter_def=-.2)
    players = f[ideas.KEY].assign(player_id="q", pos="QB", snap=[1., 0, 0, 1., 1.],
                                  hurt=[0, 2, 3, 0, 0], status="ACT", exp_snap=.9)
    monkeypatch.setattr(ideas, "_games", lambda: games)
    monkeypatch.setattr(ideas, "_staff", lambda frame: frame)
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **kw: players)
    keys = ("pick_luck", "recovery_luck", "short_field", "first_back", "qb_first_back",
            "pace_when_ahead", "comfort", "fourth_quarter", "coach_first_year_weeks")

    def earlier(key):
        idea = ideas.IDEAS[key]
        return idea["build"](f).set_index("game_id").loc[list("abcd"), idea["columns"]]

    before = {key: earlier(key) for key in keys}
    games.loc[4, games.columns.difference(f.columns)] = 10
    players.loc[4, ["snap", "hurt", "exp_snap"]] = [0., 3, 0.]
    f.loc[4, ["coach", "qb_id"]] = ["X", "r"]
    for key in keys:
        pd.testing.assert_frame_equal(before[key], earlier(key))


def test_form_uses_only_earlier_results():
    f = pd.DataFrame({
        "game_id": ["c", "a", "b"], "team": "A", "coach": "X",
        "kickoff": pd.to_datetime(["2020-09-20", "2020-09-06", "2020-09-13"]),
        "margin": [3., 7., -4.], "own_points": 21., "opp_own_points": 20.,
    })
    for build in (ideas.recent_vs_model, ideas.coach_vs_model):
        before = build(f).set_index("game_id").sort_index()
        later = build(f.assign(margin=[90., 7., -4.])).set_index("game_id").sort_index()
        pd.testing.assert_frame_equal(before, later)
        changed = build(f.assign(margin=[3., 7., 60.])).set_index("game_id").sort_index()
        pd.testing.assert_frame_equal(before.loc[["a", "b"]], changed.loc[["a", "b"]])
        assert before.loc["c", build.__name__] != changed.loc["c", build.__name__]


def test_fill_excludes_simultaneous_games_and_resets_each_season():
    f = pd.DataFrame({"season": [1, 1, 1, 1, 2], "kickoff": [1, 2, 2, 3, 4]})
    x = pd.DataFrame({"value": [3., None, 9., None, None]})
    assert spike._fill(f, x).value.tolist() == [3., 3., 9., 6., 0.]


def test_one_loss_difference_per_game():
    f = pd.DataFrame({"game_id": ["a", "b", "b", "a"], "season": 2020, "is_home_side": [1, 0, 1, 0],
                      "points": [10., 10., 10., 10.]})
    scores = spike.compare(f, [12., 9., 11., 12.], [10.] * 4)
    points, margin = [r for r in scores if r["period"] == "2019-2021"]
    assert points["gain_pct"] == margin["gain_pct"] == 100
    assert abs(points["z"] - 5 / 3) < 1e-10
    assert margin["z"] == 1


def test_verdict_requires_both_periods_on_one_target():
    rows = [dict(target=target, period=period, gain_pct=.1, z=z)
            for target, pair in [("points", (2, .99)), ("margin", (1.99, 1))]
            for period, z in zip(spike.PERIODS, pair)]
    assert spike.verdict(rows) == "failed"
    rows[1]["z"] = 1
    assert spike.verdict(rows) == "trial"
    rows[1]["gain_pct"] = 0
    assert spike.verdict(rows) == "failed"
    rows[2]["z"] = 2
    assert spike.verdict(rows) == "trial"
