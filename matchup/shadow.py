"""Fit offline and score a dated shared team-points snapshot in shadow."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from .shared_points import fit_points, predict_points
from .shared_snapshot import read_snapshot
from .teams import win_prob


def score_snapshot(path, fit_path, fit_sha256, *, allow_reconstructed=False):
    artifact_bytes = fit_path.read_bytes()
    fit_sha256 = fit_sha256.lower()
    if hashlib.sha256(artifact_bytes).hexdigest() != fit_sha256:
        raise ValueError("fitted points artifact checksum does not match --fit-sha256")
    artifact = json.loads(artifact_bytes)
    teams, manifest = read_snapshot(path, allow_reconstructed=allow_reconstructed)
    scored = teams[["edge_game_id", "game_id", "team", "opponent", "is_home", "kickoff"]].copy()
    scored["points"] = predict_points(teams, artifact)
    margins = 2 * scored.points - scored.groupby("edge_game_id").points.transform("sum")
    scored["win_probability"] = win_prob(margins)
    scored["kickoff"] = scored.kickoff.map(pd.Timestamp.isoformat)
    return {
        "fit_sha256": fit_sha256,
        "training_availability_modes": artifact["training_availability_modes"],
        "snapshot_id": path.name,
        "snapshot": manifest,
        "predictions": scored.to_dict("records"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="train offline from labeled historical team rows")
    fit.add_argument("--training", type=Path, required=True)
    fit.add_argument("--target-season", type=int, required=True)
    fit.add_argument("--training-cutoff", required=True, help="ISO-8601 timestamp with UTC offset")
    score = commands.add_parser("score", help="run inference from a fitted artifact")
    score.add_argument("--snapshot", type=Path, required=True)
    score.add_argument("--fit", type=Path, required=True)
    score.add_argument("--fit-sha256", required=True)
    score.add_argument("--allow-reconstructed", action="store_true")
    args = parser.parse_args()

    if args.command == "fit":
        training_bytes = args.training.read_bytes()
        result = fit_points(pd.read_parquet(io.BytesIO(training_bytes)), target_season=args.target_season,
                            training_cutoff=args.training_cutoff)
        result["training_sha256"] = hashlib.sha256(training_bytes).hexdigest()
    else:
        result = score_snapshot(args.snapshot, args.fit, args.fit_sha256,
                                allow_reconstructed=args.allow_reconstructed)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
