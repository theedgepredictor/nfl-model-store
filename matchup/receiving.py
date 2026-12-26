"""What each receiver should be thrown: his targets per snap, times the snaps he should get today, shared out within the team."""
import numpy as np
import pandas as pd

STATS = ["targets", "tgt_share", "receptions", "receiving_yards", "receiving_air_yards", "receiving_first_downs"]  # touchdowns gained nothing
COLS = ["tps", "tps_share", "tps_norm", "tps_exp", "pick", "exp"]
START = {"RB": .167, "TE": .159, "WR": .240}  # the same rate over 2013-2014, for the first season in the panel
PULL = 40  # targets-worth of an average man at the position mixed into each player's rate


def add(b, ids):
    """b: the player panel after join_team. ids: data.id_map(), for the draft pick and first season."""
    d = b[b.pos.isin(["RB", "WR", "TE"])].sort_values(["kickoff", "game_id", "player_id"], kind="stable")
    team = [d.game_id, d.team]
    on = d.played.eq(1) & d.snap.gt(0)
    d = d.assign(got=d.targets.where(on), chances=(d.snap * d.targets.where(d.played.eq(1)).groupby(team).transform("sum")).where(on))
    past = d.astype({"got": float, "chances": float}).groupby("player_id")[["got", "chances"]].ewm(halflife=10, ignore_na=True).sum().droplevel(0).reindex(d.index)
    past = past.groupby(d.player_id).shift().fillna(0)  # earlier games only
    year = d.groupby(["season", "pos"])[["got", "chances"]].sum()
    usual = (year.got / year.chances.replace(0, np.nan)).groupby("pos").shift()  # last season's
    usual = d[["season", "pos"]].join(usual.rename("r"), on=["season", "pos"]).r.fillna(d.pos.map(START))
    rate = (past.got + PULL * usual) / (past.chances + PULL)
    share = (rate * d.exp_snap).where(d.hurt < 3, 0)
    norm = share / share.groupby(team).transform("sum").clip(lower=.3)
    p = ids.set_index("gsis_id")
    return b.join(pd.DataFrame({"tps": rate, "tps_share": share, "tps_norm": norm, "tps_exp": norm * d.t_attempts,
                                "pick": d.player_id.map(p.draft_pick).fillna(270), "exp": (d.season - d.player_id.map(p.rookie_season)).clip(0, 12)}).astype("float32"))
