"""Fit and score a line-free points candidate on shared matchup features."""

import numpy as np
import pandas as pd


FEATURES = (
    "is_home",
    "pass_epa_offense",
    "rush_epa_offense",
    "opp_pass_epa_defense",
    "opp_rush_epa_defense",
)
MODEL = "shared-points-ridge-v1"
ALPHA = 1500


def _utc(value):
    if pd.isna(value):
        return pd.NaT
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        raise ValueError("model timestamps must include a UTC offset")
    return stamp.tz_convert("UTC")


def _matrix(rows):
    if not rows.is_home.isin([True, False]).all():
        raise ValueError("is_home must identify each side")
    features = rows.loc[:, FEATURES].apply(pd.to_numeric).fillna(0).to_numpy(dtype=float)
    if not np.isfinite(features).all():
        raise ValueError("points features must be finite")
    return features


def fit_points(rows, *, target_season, training_cutoff):
    """Fit with earlier-season labels finalized strictly before training_cutoff."""
    from .teams import _ridge

    cutoff = _utc(training_cutoff)
    if pd.isna(cutoff):
        raise ValueError("training_cutoff is required")
    earlier = rows.loc[rows.season.lt(target_season) & rows.points.notna()].reset_index(drop=True)
    finals = pd.to_datetime(earlier.final_available_at.map(_utc), utc=True)
    eligible = earlier.loc[finals.lt(cutoff)]
    if eligible.empty:
        raise ValueError("no eligible earlier-season points labels")
    keys = ["edge_game_id", "team"]
    if eligible[keys].isna().any().any() or eligible.duplicated(keys).any():
        raise ValueError("training needs one row per permanent game ID and team")
    as_of = pd.to_datetime(eligible.as_of.map(_utc), utc=True)
    kickoff = pd.to_datetime(eligible.kickoff.map(_utc), utc=True)
    if not (as_of.le(kickoff) & finals.loc[eligible.index].gt(kickoff)).all():
        raise ValueError("training features must predate kickoff or match it, and the outcome must follow kickoff")
    if not eligible.availability_mode.isin(["captured", "reconstructed"]).all():
        raise ValueError("training rows must specify a valid availability mode")
    points = pd.to_numeric(eligible.points).to_numpy(dtype=float)
    if not np.isfinite(points).all() or (points < 0).any():
        raise ValueError("points labels must be finite and nonnegative")

    fit = _ridge(ALPHA).fit(_matrix(eligible), points)
    scaler, ridge = fit.steps[0][1], fit.steps[1][1]
    # Fold the scaler into the coefficients so inference only needs the JSON artifact.
    coefficients = ridge.coef_ / scaler.scale_
    return {
        "model": MODEL,
        "features": list(FEATURES),
        "alpha": ALPHA,
        "target_season": int(target_season),
        "training_cutoff": cutoff.isoformat(),
        "training_seasons": sorted({int(season) for season in eligible.season}),
        "training_availability_modes": sorted(eligible.availability_mode.unique()),
        "training_rows": len(eligible),
        "latest_training_final": finals.loc[eligible.index].max().isoformat(),
        "intercept": float(ridge.intercept_ - scaler.mean_ @ coefficients),
        "coefficients": coefficients.tolist(),
    }


def predict_points(teams, artifact):
    """Score team sides using an existing fit, preserving their index."""
    if artifact.get("model") != MODEL or artifact.get("features") != list(FEATURES):
        raise ValueError("incompatible points artifact")
    cutoff = _utc(artifact["training_cutoff"])
    last_final = _utc(artifact["latest_training_final"])
    target = artifact["target_season"]
    training_seasons = artifact["training_seasons"]
    if (not last_final < cutoff or not training_seasons or max(training_seasons) >= target
            or not teams.season.eq(target).fillna(False).all()):
        raise ValueError("points artifact does not match the target season or cutoff")
    as_of = pd.to_datetime(teams.as_of.map(_utc), utc=True)
    if not as_of.ge(cutoff).all():
        raise ValueError("points artifact was fitted after the snapshot cutoff")
    coefficients = np.asarray(artifact["coefficients"], dtype=float)
    intercept = float(artifact["intercept"])
    if coefficients.shape != (len(FEATURES),) or not np.isfinite(coefficients).all() or not np.isfinite(intercept):
        raise ValueError("invalid points artifact coefficients")
    return pd.Series(_matrix(teams) @ coefficients + intercept, index=teams.index, name="own_points")
