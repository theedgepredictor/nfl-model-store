import pandas as pd

from matchup.features import pick_starters
from matchup.pipeline import _pregame_games


def test_late_inactives_are_scoped_to_unstarted_games_in_the_selected_slate():
    games = pd.DataFrame({
        "game_id": ["started", "next", "later", "other_week", "has_score"],
        "season": [2026] * 5, "week": [17, 17, 17, 18, 17],
        "kickoff": pd.to_datetime([
            "2026-12-31T19:00", "2026-12-31T20:15", "2026-12-31T21:45",
            "2026-12-31T20:15", "2026-12-31T20:15",
        ]),
        "home_score": [None, None, None, None, 7], "away_score": [None] * 5,
    })
    assert _pregame_games(games, 2026, 17, pd.Timestamp("2026-12-31T19:15")) == {"next"}


def test_confirmed_unavailable_named_qb_does_not_take_snaps_from_backup():
    players = pd.DataFrame({
        "game_id": ["next", "next", "other", "other"], "team": ["BAL"] * 4,
        "player_id": ["starter", "backup", "starter", "backup"], "pos": ["QB"] * 4,
        "hurt": [3, 0, 3, 0], "exp_snap": [0.0, 0.5, 0.0, 0.5],
    })
    slate = pd.DataFrame({
        "game_id": ["next", "other"], "team": ["BAL"] * 2,
        "actual_qb": ["starter"] * 2, "points": [None] * 2,
    })
    starters = pick_starters(players, slate, pregame_games={"next"})

    assert starters.exp_snap.tolist() == [0.0, 0.96, 0.96, 0.04]
    assert starters.qb1.tolist() == [0.0, 1.0, 1.0, 0.0]
