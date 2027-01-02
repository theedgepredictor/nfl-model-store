import json

import numpy as np
import pandas as pd
import pytest

from matchup.shared_points import fit_points, predict_points


CUTOFF = "2026-09-10T20:00:00Z"


def rows():
    return pd.DataFrame({
        "season": [2025, 2025, 2025, 2025, 2026],
        "edge_game_id": ["tep-nfl-espn-1"] * 2 + ["tep-nfl-espn-2"] * 2 + ["tep-nfl-espn-3"],
        "team": ["NYJ", "BUF", "NYJ", "BUF", "NYJ"],
        "availability_mode": ["reconstructed"] * 5,
        "as_of": ["2025-09-07T13:00:00Z"] * 4 + [CUTOFF],
        "kickoff": ["2025-09-07T17:00:00Z"] * 4 + [CUTOFF],
        "final_available_at": ["2025-09-08T04:00:00Z"] * 2 + [CUTOFF, None, "2026-09-11T04:00:00Z"],
        "points": [30, 14, 90, 100, 200],
        "is_home": [True, False, True, False, True],
        "pass_epa_offense": [0.5, -0.5, -4, 4, None],
        "rush_epa_offense": [0.2, 0, 0, 4, None],
        "opp_pass_epa_defense": [-0.1, -0.3, -2, 2, 0.1],
        "opp_rush_epa_defense": [0.0, 0.4, 0, 3, 0.0],
    })


def test_fit_uses_earlier_season_finals_strictly_before_cutoff():
    source = rows()
    artifact = fit_points(source, target_season=2026, training_cutoff=CUTOFF)
    assert artifact["training_rows"] == 2
    assert artifact["training_seasons"] == [2025]
    assert artifact["training_availability_modes"] == ["reconstructed"]
    assert artifact["latest_training_final"] == "2025-09-08T04:00:00+00:00"
    source.loc[2:, ["points", "pass_epa_offense"]] = 500
    assert fit_points(source, target_season=2026, training_cutoff=CUTOFF) == artifact


def test_json_fit_scores_from_features_only_and_zero_fills_unobserved_epa(monkeypatch):
    from sklearn.linear_model import Ridge

    source = rows()
    artifact = json.loads(json.dumps(fit_points(source, target_season=2026, training_cutoff=CUTOFF), allow_nan=False))
    fixture = source.loc[[4]].drop(columns=["points", "final_available_at"])

    def fail_fit(*args, **kwargs):
        pytest.fail("inference must not fit")

    monkeypatch.setattr(Ridge, "fit", fail_fit)
    scores = predict_points(fixture, artifact)
    assert scores.index.equals(fixture.index) and np.isfinite(scores).all()
    pd.testing.assert_series_equal(scores, predict_points(fixture.fillna(0), artifact))


def test_fit_rejects_naive_finals_and_features_after_outcomes():
    source = rows()
    source.loc[0, "final_available_at"] = "2025-09-08 04:00"
    with pytest.raises(ValueError, match="UTC offset"):
        fit_points(source, target_season=2026, training_cutoff=CUTOFF)
    source.loc[0, "final_available_at"] = source.loc[0, "as_of"]
    with pytest.raises(ValueError, match="outcome must follow kickoff"):
        fit_points(source, target_season=2026, training_cutoff=CUTOFF)


def test_fit_rejects_repeated_sides_and_in_game_features():
    source = rows()
    repeated = pd.concat([source, source.iloc[[0]].assign(as_of="2025-09-07T16:00:00Z")])
    with pytest.raises(ValueError, match="one row per permanent game ID and team"):
        fit_points(repeated, target_season=2026, training_cutoff=CUTOFF)
    source.loc[0, "as_of"] = "2025-09-07T19:00:00Z"
    with pytest.raises(ValueError, match="kickoff"):
        fit_points(source, target_season=2026, training_cutoff=CUTOFF)


def test_inference_rejects_later_fits_and_incompatible_artifacts():
    source = rows()
    artifact = fit_points(source, target_season=2026, training_cutoff=CUTOFF)
    fixture = source.loc[[4]].assign(as_of="2026-09-10T19:00:00Z")
    with pytest.raises(ValueError, match="after the snapshot cutoff"):
        predict_points(fixture, artifact)
    with pytest.raises(ValueError, match="incompatible points artifact"):
        predict_points(fixture, {**artifact, "features": ["spread_line"]})
    with pytest.raises(ValueError, match="does not match the target season"):
        predict_points(fixture, {**artifact, "training_seasons": [2026]})
