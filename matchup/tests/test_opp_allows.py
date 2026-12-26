"""Offline: what a defense allows comes from earlier games only."""
import pandas as pd

from matchup import project


def panel(last_yards):
    rows = []
    for w in (1, 2, 3):
        yards = last_yards if w == 3 else 90.0
        rows.append(dict(game_id=f"g{w}", season=2024, week=w, kickoff=pd.Timestamp("2024-09-01") + pd.Timedelta(days=7 * w), opp="BBB", pos="WR",
                         exp_snap=.9, snap_p_s=.9, snap=.9, qb1=0, receptions=5.0, receptions_s=4.0, receiving_yards=yards, receiving_yards_s=60.0,
                         receiving_tds=1.0, receiving_tds_s=.5, rushing_yards=0.0, rushing_yards_s=0.0, rushing_tds=0.0, rushing_tds_s=0.0,
                         passing_yards=0.0, passing_yards_s=0.0, passing_tds=0.0, passing_tds_s=0.0))
    return pd.DataFrame(rows)


def test_only_earlier_games_count():
    a = project.defense_allows(panel(90.0), 2024, 3)[("g3", "BBB")]["WR"]
    assert a["receiving_yards"] == 30.0  # 90 allowed against a usual 60
    assert project.defense_allows(panel(500.0), 2024, 3)[("g3", "BBB")]["WR"] == a
