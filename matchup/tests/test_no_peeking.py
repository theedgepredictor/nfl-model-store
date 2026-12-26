"""Offline: later results must not move an earlier row of any feature. Fits beside matchup/tests/test_matchup.py."""
import numpy as np
import pandas as pd

from matchup import context, features, players

CUT = 6  # results from this week on are changed


def world(changed=False, weeks=16):
    """Two made-up seasons (16 weeks, as team_form takes its starting average from the first 500 rows): 32 teams, one back, two receivers and a passer each, with every result after the cut altered if asked."""
    r, tg, b = np.random.default_rng(0), [], []
    for season in (2022, 2023):
        for w in range(1, weeks + 1):
            order = np.roll(context.TEAMS, w * 5)
            for i in range(16):
                for t, o in ((order[i], order[31 - i]), (order[31 - i], order[i])):
                    x = r.normal(size=20)
                    if changed and season == 2023 and w >= CUT:
                        x = x * -3 + 5
                    g = dict(game_id=f"{season}_{w:02d}_{i:02d}", season=season, week=w, team=t, opp=o, kickoff=pd.Timestamp(f"{season}-09-03") + pd.Timedelta(days=7 * w))
                    tg.append(dict(g, coach=f"coach {t}", margin=10 * x[0], spread=0., points=22 + 8 * x[1], go_n=2., go_y=abs(x[2]), sec_per_play=28 + x[3], plays=60 + 5 * x[4],
                                   dropbacks=35 + 4 * x[5], proe=x[6] / 10, pass_epa=x[7] / 5, rush_epa=x[8] / 5, off_success=.45 + x[9] / 20))
                    share = np.abs(x[10:14]) / np.abs(x[10:14]).sum()
                    for n, pos in enumerate(("QB", "RB", "WR", "WR")):
                        b.append(dict(g, player_id=f"{t}{n}", pos=pos, hurt=0, played=1., snap=float(np.clip(.6 + x[14 + n] / 10, .1, 1)), exp_snap=.6 - n / 20,
                                      targets=35 * share[n], carries=25 * share[-n], tgt_share=share[n], car_share=share[-n], t_attempts=35., t_carries=25.))
    return pd.DataFrame(tg), pd.DataFrame(b).sort_values(["kickoff", "game_id", "player_id"]).reset_index(drop=True)


def built(changed):
    tg, b = world(changed)
    stats = [c for c in features.FORM if c != "points"]
    form = features.team_form(tg.drop(columns=stats), tg[["game_id", "team"] + stats])
    habits = ["proe", "sec_per_play", "go_n", "go_y"]
    coach = context.coaching(tg.drop(columns=habits), tg[["game_id", "team"] + habits])
    hist = ["targets", "carries", "tgt_share", "car_share", "snap"]
    b = pd.concat([b, features._ew(b, hist, "player_id", features.FAST, "_f"), features._ew(b, hist, "player_id", features.SLOW, "_s")], axis=1)
    b = b.rename(columns={"snap_f": "snap_p_f", "snap_s": "snap_p_s"})
    b = b.join(players.allowed(b, "targets"))
    b = players.place_shares(players.ball_shares(b))
    known = [c for c in b if c.endswith(("_f", "_s", "_last", "_exp", "_place")) or c == "place"]
    return {"form": form.set_index(["game_id", "team"]), "coach": coach.set_index(["game_id", "team"]), "players": b.set_index(["game_id", "player_id"])[known]}


def test_later_results_move_no_earlier_feature():
    a, b = built(False), built(True)
    for name in a:
        x, y = a[name].sort_index(), b[name].sort_index()
        # the first changed week was itself described before it was played, so it may not move either
        early = x.index.get_level_values("game_id") < f"2023_{CUT + 1:02d}"
        pd.testing.assert_frame_equal(x[early], y[early])
        moved = ~np.isclose(x[~early].astype(float), y[~early].astype(float), equal_nan=True).all(axis=0)
        still = {"place", "coach_games"}  # the order of expected snaps and a count of games: no result in either
        assert set(x.columns[~moved]) <= still, f"{name}: the change never reached {set(x.columns[~moved])}"
