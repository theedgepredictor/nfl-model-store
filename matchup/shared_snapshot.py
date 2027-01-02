"""Read and verify a dated feature-store matchup snapshot for shadow inference."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import pandas as pd


TEAM_FILE = "team_matchup.parquet"
WORKLOAD_FILE = "player_workload.parquet"
SIDE = ["edge_game_id", "game_id", "season", "week", "kickoff", "team", "opponent"]


def _digest(value, length):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def _recipe(manifest, allow_reconstructed):
    recipe = manifest.get("recipe")
    if not isinstance(recipe, dict):
        raise ValueError("snapshot recipe is missing")
    if type(recipe.get("schema_version")) is not int or recipe["schema_version"] != 1:
        raise ValueError("unsupported snapshot schema version")
    if any(type(recipe.get(c)) is not int or recipe[c] < 1 for c in ("season", "week")):
        raise ValueError("snapshot recipe needs a season and week")
    sources = recipe.get("source_sha256")
    if (
        not _digest(recipe.get("loader_revision"), 40)
        or not _digest(recipe.get("feature_writer_sha256"), 64)
        or not isinstance(sources, dict)
        or set(sources) != {"schedule", "plays", "player_stats"}
        or not all(_digest(value, 64) for value in sources.values())
    ):
        raise ValueError("snapshot recipe needs source hashes and exact revisions")
    if type(recipe.get("reconstructed")) is not bool:
        raise ValueError("snapshot recipe needs an availability mode")
    if recipe["reconstructed"] and not allow_reconstructed:
        raise ValueError("reconstructed availability requires explicit opt-in")
    raw_cutoff = recipe.get("as_of")
    if not isinstance(raw_cutoff, str):
        raise ValueError("snapshot cutoff must include a UTC offset")
    cutoff = pd.Timestamp(raw_cutoff)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("snapshot cutoff must include a UTC offset")
    return recipe, cutoff.tz_convert("UTC")


def _read_table(directory, filename, manifest):
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("rows")) is not int
        or manifest["rows"] < 0
        or not _digest(manifest.get("sha256"), 64)
    ):
        raise ValueError(f"invalid snapshot manifest entry for {filename}")
    content = (directory / filename).read_bytes()
    if sha256(content).hexdigest() != manifest["sha256"]:
        raise ValueError(f"snapshot checksum mismatch for {filename}")
    frame = pd.read_parquet(BytesIO(content))
    if len(frame) != manifest["rows"]:
        raise ValueError(f"snapshot row count mismatch for {filename}")
    return frame


def _validate_vintage(frame, recipe, cutoff, history):
    mode = "reconstructed" if recipe["reconstructed"] else "captured"
    required = {*SIDE, "as_of", "availability_mode", history}
    if not required <= set(frame):
        raise ValueError(f"snapshot table is missing {sorted(required - set(frame))}")
    for column in ("kickoff", "as_of", history):
        dtype = frame[column].dtype
        if not isinstance(dtype, pd.DatetimeTZDtype) or str(dtype.tz) != "UTC":
            raise ValueError(f"{column} must contain UTC timestamps")
    if (
        frame[SIDE].isna().any().any()
        or not frame.season.eq(recipe["season"]).fillna(False).all()
        or not frame.week.eq(recipe["week"]).fillna(False).all()
        or not frame.availability_mode.eq(mode).fillna(False).all()
        or not frame.as_of.eq(cutoff).all()
        or not frame.kickoff.ge(cutoff).all()
        or not frame[history].dropna().lt(cutoff).all()
    ):
        raise ValueError("snapshot rows disagree with the slate, availability mode or pregame cutoff")


def _validate_sides(teams):
    if (
        teams.empty
        or "is_home" not in teams
        or not pd.api.types.is_bool_dtype(teams.is_home)
        or teams.is_home.isna().any()
        or not teams.edge_game_id.astype("string").str.fullmatch(r"tep-nfl-espn-[0-9]+").all()
        or any(not teams[c].astype("string").str.strip().ne("").all() for c in ("game_id", "team", "opponent"))
        or teams.team.eq(teams.opponent).any()
        or teams.duplicated(["edge_game_id", "team"]).any()
        or teams.duplicated(["game_id", "team"]).any()
    ):
        raise ValueError("snapshot needs unique game and team side identities")
    games = teams[["edge_game_id", "game_id"]].drop_duplicates()
    if games.edge_game_id.duplicated().any() or games.game_id.duplicated().any():
        raise ValueError("snapshot game IDs must map one-to-one")
    home = teams.loc[teams.is_home, SIDE]
    away = teams.loc[~teams.is_home, SIDE].rename(columns={"team": "opponent", "opponent": "team"})
    if len(home) != len(games) or len(away) != len(games) or len(home.merge(away, on=SIDE)) != len(games):
        raise ValueError("each snapshot game needs two reciprocal sides at the same kickoff")


def read_snapshot(path, *, allow_reconstructed=False):
    """Read published team features after verifying both tables against their manifest."""
    directory = Path(path)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("snapshot manifest must be an object")
    recipe, cutoff = _recipe(manifest, allow_reconstructed)
    tables = manifest.get("tables")
    if not isinstance(tables, dict) or set(tables) != {TEAM_FILE, WORKLOAD_FILE}:
        raise ValueError("snapshot manifest must describe both Phase 2 tables")

    teams = _read_table(directory, TEAM_FILE, tables[TEAM_FILE])
    _validate_vintage(teams, recipe, cutoff, "last_pbp_available_at")
    _validate_sides(teams)

    players = _read_table(directory, WORKLOAD_FILE, tables[WORKLOAD_FILE])
    _validate_vintage(players, recipe, cutoff, "last_player_stats_available_at")
    if (
        "player_id" not in players
        or players.player_id.isna().any()
        or not players.player_id.astype("string").str.strip().ne("").all()
        or players.duplicated(["edge_game_id", "player_id"]).any()
        or players.last_player_stats_available_at.isna().any()
        or len(players[SIDE].merge(teams[SIDE], on=SIDE, validate="many_to_one")) != len(players)
    ):
        raise ValueError("snapshot workload needs unique dated players on a matchup side")
    return teams, manifest
