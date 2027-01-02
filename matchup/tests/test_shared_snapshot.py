from hashlib import sha256
import json

import pandas as pd
import pytest

from matchup.shared_snapshot import TEAM_FILE, WORKLOAD_FILE, read_snapshot


CUTOFF = pd.Timestamp("2026-12-25T01:15:00Z")
HISTORY = CUTOFF - pd.Timedelta(days=1)


@pytest.fixture
def tables():
    game = dict(edge_game_id="tep-nfl-espn-1", game_id="2026_16_LA_SEA", season=2026, week=16,
                kickoff=CUTOFF, as_of=CUTOFF, availability_mode="captured")
    teams = pd.DataFrame([
        dict(game, team="LAR", opponent="SEA", is_home=False, last_pbp_available_at=HISTORY),
        dict(game, team="SEA", opponent="LAR", is_home=True, last_pbp_available_at=HISTORY),
    ])
    players = pd.DataFrame([dict(game, team="LAR", opponent="SEA", player_id="00-1",
                                 last_player_stats_available_at=HISTORY)])
    return teams, players


def publish(path, teams, players, **changes):
    recipe = dict(schema_version=1, season=2026, week=16, as_of=CUTOFF.isoformat(), reconstructed=False,
                  loader_revision="a" * 40, feature_writer_sha256="b" * 64,
                  source_sha256=dict.fromkeys(("schedule", "plays", "player_stats"), "c" * 64))
    recipe.update(changes)
    tables = {}
    for filename, frame in ((TEAM_FILE, teams), (WORKLOAD_FILE, players)):
        artifact = path / filename
        frame.to_parquet(artifact, index=False)
        tables[filename] = dict(rows=len(frame), sha256=sha256(artifact.read_bytes()).hexdigest())
    manifest = dict(recipe=recipe, tables=tables)
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def test_snapshot_preserves_permanent_ids_and_public_team_aliases(tmp_path, tables):
    teams, players = tables
    manifest = publish(tmp_path, teams, players.iloc[:0])
    loaded, metadata = read_snapshot(tmp_path)
    pd.testing.assert_frame_equal(loaded, teams)
    assert manifest == metadata


def test_snapshot_requires_explicit_reconstruction_opt_in(tmp_path, tables):
    teams, players = (frame.assign(availability_mode="reconstructed") for frame in tables)
    publish(tmp_path, teams, players, reconstructed=True)
    with pytest.raises(ValueError, match="explicit opt-in"):
        read_snapshot(tmp_path)
    loaded, _ = read_snapshot(tmp_path, allow_reconstructed=True)
    assert len(loaded) == 2


@pytest.mark.parametrize("filename", [TEAM_FILE, WORKLOAD_FILE])
def test_snapshot_verifies_both_table_digests(tmp_path, tables, filename):
    publish(tmp_path, *tables)
    artifact = tmp_path / filename
    artifact.write_bytes(artifact.read_bytes() + b"changed")
    with pytest.raises(ValueError, match=f"checksum mismatch for {filename}"):
        read_snapshot(tmp_path)


@pytest.mark.parametrize("change, match", [
    ({"kickoff": HISTORY}, "pregame cutoff"),
    ({"kickoff": CUTOFF + pd.Timedelta(hours=3)}, "same kickoff"),
    ({"last_pbp_available_at": CUTOFF}, "pregame cutoff"),
    ({"game_id": "2026_16_DEN_SEA"}, "one-to-one"),
    ({"is_home": False}, "reciprocal sides"),
    ({"opponent": "BUF"}, "reciprocal sides"),
])
def test_snapshot_rejects_inconsistent_sides(tmp_path, tables, change, match):
    teams, players = tables
    changed = pd.concat([teams.iloc[:1], teams.iloc[1:].assign(**change)], ignore_index=True)
    publish(tmp_path, changed, players)
    with pytest.raises(ValueError, match=match):
        read_snapshot(tmp_path)


def test_snapshot_rejects_naive_kickoff(tmp_path, tables):
    teams, players = tables
    publish(tmp_path, teams.assign(kickoff=teams.kickoff.dt.tz_localize(None)), players)
    with pytest.raises(ValueError, match="UTC timestamps"):
        read_snapshot(tmp_path)


def test_snapshot_rejects_invalid_workload_join(tmp_path, tables):
    teams, players = tables
    publish(tmp_path, teams, players.assign(team="SEA"))
    with pytest.raises(ValueError, match="workload needs unique dated players on a matchup side"):
        read_snapshot(tmp_path)
