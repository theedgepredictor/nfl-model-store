import hashlib
from unittest.mock import patch

import pandas as pd
import pytest

from matchup.shadow import score_snapshot


def test_score_uses_the_pinned_fit_and_pairs_each_permanent_game(tmp_path):
    fit_path = tmp_path / "fit.json"
    fit_bytes = b'{"training_availability_modes": ["reconstructed"]}'
    fit_path.write_bytes(fit_bytes)
    digest = hashlib.sha256(fit_bytes).hexdigest()
    slate = pd.DataFrame({
        "edge_game_id": ["tep-nfl-espn-1"] * 2,
        "game_id": ["2026_16_BUF_NYJ"] * 2,
        "team": ["NYJ", "BUF"],
        "opponent": ["BUF", "NYJ"],
        "is_home": [True, False],
        "kickoff": pd.to_datetime(["2026-12-25T01:15:00Z"] * 2),
        "final_score": [14, 28],
    })
    with patch("matchup.shadow.read_snapshot", return_value=(slate, {"recipe": {}})) as read:
        with patch("matchup.shadow.fit_points", side_effect=AssertionError("inference cannot fit")):
            with patch("matchup.shadow.predict_points", return_value=pd.Series([24.0, 17.0])):
                output = score_snapshot(tmp_path, fit_path, digest.upper(), allow_reconstructed=True)
        read.assert_called_once_with(tmp_path, allow_reconstructed=True)
        with pytest.raises(ValueError, match="checksum"):
            score_snapshot(tmp_path, fit_path, "0" * 64)
        assert read.call_count == 1

    home, away = output["predictions"]
    assert output["fit_sha256"] == digest
    assert output["training_availability_modes"] == ["reconstructed"]
    assert home["edge_game_id"] == away["edge_game_id"] == "tep-nfl-espn-1"
    assert home["win_probability"] > 0.5
    assert home["win_probability"] + away["win_probability"] == pytest.approx(1)
    assert "final_score" not in home
