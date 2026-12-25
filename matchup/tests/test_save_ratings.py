"""Run: python -m pytest matchup/tests. The last two tests use real data and are skipped until ratings_runner.py has filled the cache."""
import urllib.error

import numpy as np
import pandas as pd
import pytest

from matchup import data, pipeline, ratings, save_ratings as sr

TEAMS = [f"T{i:02d}" for i in range(32)]


def table(season=2025, weeks=(1, 2), rating=50.0, made="2025-09-01"):
    return pd.DataFrame([dict(season=season, week=w, player_id=f"p{i}", name=f"P{i}", team=TEAMS[i % 32], position=ratings.GROUPS[i % 10],
                              rating=rating, change=np.nan, madden=70.0, madden_source="real", made=made)
                         for w in weeks for i in range(64)])


def schedule(season=2025, played=1):
    return pd.DataFrame([dict(season=season, week=w, game_id=f"{season}_{w}", result=1.0 if w <= played else np.nan,
                              kickoff=pd.Timestamp(f"{season}-09-07") + pd.Timedelta(days=7 * (w - 1))) for w in (1, 2, 3)])


def test_started_weeks_keep_their_saved_rows():
    out = sr.keep_started(table(rating=60.0, made="new"), table(rating=50.0, made="old"), {1})
    assert set(out[out.week == 1].made) == {"old"} and set(out[out.week == 2].made) == {"new"}
    assert set(out[out.week == 2].change) == {10.0}  # against the saved week 1, not the revised one
    assert out[out.week == 1].change.isna().all()


def test_a_started_week_with_nothing_saved_is_filled():
    out = sr.keep_started(table(), table(weeks=(1,), made="old"), {1, 2})
    assert sorted(out.week.unique()) == [1, 2] and len(out) == 128


@pytest.mark.parametrize("broken, says", [
    (lambda t: pd.concat([t, t.head(1)]), "twice"),
    (lambda t: t.assign(rating=99.5), "outside"),
    (lambda t: t[t.position != "QB"], "no QB"),
    (lambda t: t[t.team != "T00"], "31 teams"),
    (lambda t: t[(t.week == 1) | ~t.player_id.isin([f"p{i}" for i in range(40, 50)])], "keeps only"),
    (lambda t: t[t.week == 1], "schedule is at 2"),
    (lambda t: t.iloc[:0], "no ratings"),
])
def test_checks(broken, says):
    assert any(says in x for x in sr.check(broken(table()), 2))


def test_good_table_passes():
    assert sr.check(table(), 2) == []


def test_later_runs_write_only_the_current_season_and_rebuild_replaces_all(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "FIRST", 2024)
    games = pd.concat([schedule(2024, 3), schedule(2025, 1)])
    new = pd.concat([table(2024), table(2025)])
    after_week_1 = pd.Timestamp("2025-09-09")
    assert sr.save(new, games, tmp_path, False, after_week_1) == [2024, 2025]
    revised = new.assign(rating=60.0)
    assert sr.save(revised, games, tmp_path, False, after_week_1) == [2025]
    saved = pd.read_parquet(tmp_path / "2025.parquet")
    assert set(saved[saved.week == 1].rating) == {50.0} and set(saved[saved.week == 2].rating) == {60.0}
    assert sr.save(revised, games, tmp_path, True, after_week_1) == [2024, 2025]
    assert set(pd.read_parquet(tmp_path / "2025.parquet").rating) == {60.0}


def test_a_failed_check_leaves_the_old_files(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "FIRST", 2024)
    games = pd.concat([schedule(2024, 3), schedule(2025, 1)])
    now = pd.Timestamp("2025-09-09")
    sr.save(pd.concat([table(2024), table(2025)]), games, tmp_path, False, now)
    bad = pd.concat([table(2024, rating=60.0), table(2025, rating=120.0)])
    with pytest.raises(SystemExit):
        sr.save(bad, games, tmp_path, True, now)
    assert set(pd.read_parquet(tmp_path / "2024.parquet").rating) == {50.0}


def test_missing_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DATA", tmp_path)
    for name in ["stats_player_week", "snap_counts", "play_by_play", "advstats_week_def"]:
        pd.DataFrame({"game_id": ["2025_1"]}).to_parquet(tmp_path / f"{name}_2025.parquet")
    assert sr.missing_stats(schedule(played=1), 2025) == []
    assert sr.missing_stats(schedule(played=2), 2025) == ["2025_2"]


@pytest.mark.parametrize("name, skips", [("stats_player_week_2025", True), ("stats_player_week_2024", False)])
def test_a_season_file_not_published_yet_saves_nothing(tmp_path, monkeypatch, name, skips):
    def not_there(*a, **k):
        raise urllib.error.HTTPError(f"https://x/{name}.parquet", 404, "Not Found", None, None)

    monkeypatch.setattr(data, "DATA", tmp_path)
    monkeypatch.setattr(data, "_get", lambda *a: schedule().to_parquet(tmp_path / "games.parquet"))
    monkeypatch.setattr(data, "download", not_there)
    monkeypatch.setattr(sr, "OUT", tmp_path / "ratings")
    if skips:
        sr.run()
    else:
        with pytest.raises(urllib.error.HTTPError):
            sr.run()
    assert not sr.OUT.exists()


def made_up(seasons=(2023, 2024), weeks=5):
    perf, pri = [], []
    rng = np.random.default_rng(0)
    for season in seasons:
        for pos in ratings.GROUPS:
            for i in range(6):
                pri.append(dict(season=season, player_id=f"{pos}{i}", pos=pos, z=i / 3 - 1, madden=60 + 5 * i))
                for w in range(1, weeks + 1):
                    perf.append(dict(game_id=f"{season}_{w}", season=season, week=w, player_id=f"{pos}{i}",
                                     team=TEAMS[i], opp=TEAMS[i ^ 1], pos=pos, y=rng.normal(i, 1), w=30.0))
    return pd.DataFrame(perf), pd.DataFrame(pri)


def test_later_games_never_change_an_earlier_rating():
    perf, pri = made_up()
    full = ratings.build(perf, pri)[1]
    cut = ratings.build(perf[(perf.season < 2024) | (perf.week < 3)], pri)[1]
    m = cut.merge(full, on=["season", "week", "player_id"], suffixes=("_cut", "_full"))
    assert len(m) == len(cut) and m[m.season == 2024].week.max() == 3
    np.testing.assert_allclose(m.rating_cut, m.rating_full)


# ---------------------------------------------------------------- real data
cached = pytest.mark.skipif(not (data.DATA / "play_by_play_2025.parquet").exists(), reason="no downloaded data")


def season_of(weekly, season):
    w = weekly[weekly.season == season].dropna(subset=["rating"])
    return w.astype({"week": int}).set_index(["week", "player_id"]).rating.sort_index()


@cached
def test_same_ratings_as_the_prototype(monkeypatch):
    class Stop(Exception):
        pass

    def grab(weekly, tg):  # the first thing pipeline.build does with its weekly ratings
        raise Stop(weekly)

    monkeypatch.setattr(pipeline, "add_next_week", grab)
    with pytest.raises(Stop) as got:
        pipeline.build(2025, log=lambda *_: None)
    weekly, rosters, real = sr.build(2025)
    saved = sr.rows(weekly, rosters, real.assign(madden_source="real"), {}, "x")
    pd.testing.assert_series_equal(season_of(saved, 2024), season_of(got.value.args[0], 2024), check_index_type=False)


@cached
def test_removing_later_real_games_changes_nothing(monkeypatch):
    full = season_of(sr.build(2024)[0], 2024)
    every = data.team_games

    def until_week_9(g):
        t = every(g)
        return t[(t.season < 2024) | (t.week <= 9)]

    monkeypatch.setattr(data, "team_games", until_week_9)
    cut = season_of(sr.build(2024)[0], 2024)
    assert cut.index.get_level_values("week").max() == 10
    pd.testing.assert_series_equal(cut, full[full.index.get_level_values("week") <= 10])
