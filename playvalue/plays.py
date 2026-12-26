"""Turn play by play into the parts a play is scored on, each measured against the average for its situation.

    python -m playvalue.plays        # writes one small file per season to data/matchup_cache/playvalue/

Every part is a plain number per play, so a play's value is a weighted sum of parts and the weights can be fitted later (weights.json).
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from matchup import data

FIRST = 1999
BASE = range(1999, 2012)  # the seasons the average for a situation is learned from: all before the first forecast
OUT = data.DATA / "playvalue"
COLS = ["game_id", "season_type", "week", "posteam", "defteam", "home_team", "play_type", "down", "ydstogo", "yardline_100", "qtr",
        "half_seconds_remaining", "score_differential", "yards_gained", "sack", "interception", "fumble", "fumble_lost", "qb_scramble",
        "qb_dropback", "qb_kneel", "qb_spike", "two_point_attempt", "touchdown", "goal_to_go", "shotgun", "penalty_type", "penalty_yards",
        "epa", "wp", "location", "kick_distance", "field_goal_result", "extra_point_result", "passer_player_id", "rusher_player_id", "receiver_player_id"]
PARTS = ["success", "big", "loss", "interception", "fumble", "fumble_lost", "red_success", "red_big", "touchdown"]
SITUATION = ["down", "ydstogo", "yardline_100", "qtr", "half_seconds_remaining", "score_differential"]
KICKS = ["field_goal", "extra_point", "kickoff", "punt"]


def raw(y):
    f = data.DATA / f"play_by_play_{y}.parquet"
    have = set(pq.read_schema(f).names)
    p = pd.read_parquet(f, columns=[c for c in COLS if c in have]).reindex(columns=COLS)
    for c in ("posteam", "defteam", "home_team"):
        p[c] = data.fix_team(p[c])
    p.loc[p.location == "Neutral", "home_team"] = ""  # nobody has home field
    p["season"] = y
    return p[p.posteam.notna() & p.defteam.notna()]


def scrimmage(p):
    """Runs, passes and sacks. Pass interference by the defense counts as a completed pass for its yards and a first down."""
    dpi = (p.play_type == "no_play") & (p.penalty_type == "Defensive Pass Interference") & p.penalty_yards.notna()
    s = p[(p.play_type.isin(["pass", "run"]) | dpi) & p.down.notna() & p.ydstogo.gt(0) & p.qb_kneel.ne(1) & p.qb_spike.ne(1) & p.two_point_attempt.ne(1)].copy()
    d = s["free_first"] = dpi[s.index]
    s.loc[d, "yards_gained"], s.loc[d, "qb_dropback"] = s.penalty_yards[d], 1
    s["is_pass"] = ((s.qb_dropback == 1) | (s.play_type == "pass")).astype("int8")
    return score(s)


def score(s):
    """The published idea: 45% of the yards needed on first down, 60% on second, all of them on third and fourth is one point."""
    g, need = s.yards_gained.fillna(0).to_numpy(float), s.ydstogo.to_numpy(float)
    part = np.select([s.down == 1, s.down == 2], [.45, .6], 1.) * need
    made = s.free_first.to_numpy(bool) if "free_first" in s else np.zeros(len(s), bool)
    # falling short on third or fourth down earns less than its share of the yards: 8 of 10 is worth 0.54
    s["success"] = np.where(made | (g >= part), 1, np.clip(g / part, 0, 1) * np.where(s.down >= 3, .675, 1))
    # bonus on top of the one point: up to 2 at 10 yards, 3 at 20, 4 at 40, only when the yards make a first down
    s["big"] = np.where(made | (g >= need), np.interp(g, [3, 10, 20, 40], [0, 2, 3, 4]), 0)
    s["loss"] = np.clip(-g / 3, 0, 1)
    for c in ("interception", "fumble", "fumble_lost", "touchdown"):
        s[c] = s[c].fillna(0).astype(float)
    s.loc[(s.interception == 1) | (s.fumble_lost == 1), "touchdown"] = 0  # the other side's touchdown
    red = s.yardline_100 <= 20
    s["red_success"], s["red_big"] = s.success * red, s.big * red
    return s


def baseline(train, parts=PARTS, by=SITUATION):
    import lightgbm as lgb
    return {c: lgb.train(dict(objective="regression", num_leaves=31, learning_rate=.1, min_data_in_leaf=2000, max_bin=63, num_threads=2, verbose=-1),
                         lgb.Dataset(train[by].astype("float32"), train[c]), 60) for c in parts}


def kicks(p):
    """Kicking plays by what they were worth in points against the usual kick from there: distance for goals, the spot for the rest."""
    k = p[p.play_type.isin(KICKS) & p.epa.notna()].copy()
    k["spot"] = np.where(k.play_type == "field_goal", k.kick_distance.fillna(k.yardline_100 + 18), k.yardline_100.fillna(35))
    return k[["game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "play_type", "spot", "epa"]]


def models():
    """The average for a situation, learned once and kept."""
    import lightgbm as lgb
    files = {c: OUT / f"average_{c}.txt" for c in PARTS}
    if not all(f.exists() for f in files.values()):
        for c, m in baseline(pd.concat([scrimmage(raw(y))[SITUATION + PARTS].astype("float32") for y in BASE], ignore_index=True)).items():
            files[c].write_text(m.model_to_string(), "utf8", newline="\n")
    return {c: lgb.Booster(model_str=f.read_text("utf8")) for c, f in files.items()}


def build(last=2026, first=FIRST):
    OUT.mkdir(exist_ok=True)
    average = models()
    keep = ["game_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "is_pass", "qb_scramble", "wp", "epa", "down",
            "passer_player_id", "rusher_player_id", "receiver_player_id"]
    for y in range(first, last + 1):
        p = raw(y)
        s = scrimmage(p)
        x = s[SITUATION].astype("float32")
        o = s[keep].copy()
        for c in PARTS:
            o[c] = (s[c] - average[c].predict(x, num_threads=2)).astype("float32")
        o.to_parquet(OUT / f"plays_{y}.parquet")
        kicks(p).to_parquet(OUT / f"kicks_{y}.parquet")
        print(y, len(o), flush=True)


if __name__ == "__main__":
    build()
