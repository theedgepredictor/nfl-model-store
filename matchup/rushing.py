"""Who gets the rushes: how the backs have split them, who is back or out today, and who has the lead role."""
import numpy as np
import pandas as pd

from . import data

STATS = ["carries", "car_share", "rushing_yards"]  # touchdowns gained nothing
ROLES = ["kneel", "scram", "des", "open3", "early", "goal"]
COLS = ["rbsh_f", "rbsh_s", "pool_share", "rbn_f", "rbn_s", "others", "rb_exp",  # his part of the backs' rushes
        "now_n", "now_sh", "old_sh", "old_n", "with_team",  # this season against last
        "last_snap", "last_snap2", "last_played", "played_rate", "new_season", "days_off", "years_exp", "madden", "week",
        "back", "gone", "n_act", "best_other", "snap_other", "snap_part",  # teammates back or out
        "depth", "depth_move", "rank_other", "like_sh", "like_w",
        "open3_l", "open3_f", "early_l", "early_f", "lead_jump", "lead_n", "lost_lead", "new_lead", "lead_out",  # the lead role
        "goal_l", "goal_f", "goal_s", "goal_exp",
        "kneel_f", "kneel_s", "scram_f", "scram_s", "des_f", "des_s", "qb_runs", "rb_pool", "rb_exp2"]  # quarterback runs, and what they leave the backs
GAME = ["game_id", "team"]


def roles(seasons):
    """Per player and game: kneels, scrambles, designed runs, and rushes on the first three drives, on early downs, and near the goal line."""
    out = []
    for y in seasons:
        a = data.read(f"play_by_play_{y}", ["game_id", "posteam", "play_type", "down", "yardline_100", "wp", "rusher_player_id", "qb_scramble", "qb_kneel", "two_point_attempt", "fixed_drive"])
        a = a[a.play_type.isin(["run", "pass", "qb_kneel"])].assign(team=lambda x: data.fix_team(x.posteam))
        n = a[a.play_type != "qb_kneel"].drop_duplicates(GAME + ["fixed_drive"]).sort_values(["game_id", "fixed_drive"])
        n["poss"] = n.groupby(GAME).cumcount() + 1
        d = a[a.rusher_player_id.notna() & (a.two_point_attempt.fillna(0) == 0)].merge(n[GAME + ["fixed_drive", "poss"]], on=GAME + ["fixed_drive"], how="left")
        kneel = d.qb_kneel.fillna(0) == 1
        scram = (d.qb_scramble.fillna(0) == 1) & ~kneel
        run = ~kneel & ~scram
        d = d.assign(kneel=kneel, scram=scram, des=run, open3=run & (d.poss <= 3), early=run & d.down.isin([1, 2]) & d.wp.between(.15, .85), goal=run & (d.yardline_100 <= 5))
        out.append(d.groupby(["game_id", "rusher_player_id"])[ROLES].sum().astype("float32").reset_index().rename(columns={"rusher_player_id": "player_id"}))
    return pd.concat(out, ignore_index=True)


def _ew(x, by, h):
    return x.groupby(by, sort=False).transform(lambda s: s.shift().ewm(halflife=h, ignore_na=True).mean())


def add(b, role):
    """b: the player panel after join_team. role: roles(). Every average is over earlier games; health, expected snaps and depth chart are today's, before kickoff."""
    index = b.index
    b = b.assign(_at=np.arange(len(b))).merge(role.drop_duplicates(["game_id", "player_id"]), on=["game_id", "player_id"], how="left")
    b = b.sort_values(["kickoff", "game_id", "_at"], ignore_index=True)
    b[ROLES] = b[ROLES].fillna(0).where(b.played == 1)
    n = pd.DataFrame(index=b.index)
    team, spot, year = [b.game_id, b.team], [b.game_id, b.team, b.pos], [b.player_id, b.season]
    rb, on = b.pos.eq("RB"), b.played == 1
    usage = (b.exp_snap / b.snap_p_f.clip(lower=.1)).clip(0, 2).fillna(0)
    active = (b.hurt < 3) & (b.exp_snap > .1)

    # his part of the backs' rushes, and the backs' part of the team's
    car = b.carries.where(on).fillna(0)
    pool, every = car.where(rb, 0).groupby(team).transform("sum"), car.groupby(team).transform("sum")
    part = (car / pool.replace(0, np.nan)).where(rb & on)
    n["rbsh_f"], n["rbsh_s"] = _ew(part, b.player_id, 2), _ew(part, b.player_id, 8)
    t = pd.DataFrame({"p": pool / every.replace(0, np.nan)}).where(b.snap.notna()).assign(game_id=b.game_id, team=b.team).drop_duplicates(GAME).set_index(GAME).p
    n["pool_share"] = b[GAME].join(_ew(t, t.index.get_level_values("team"), 6).rename("p"), on=GAME).p
    for s in "fs":
        v = (n[f"rbsh_{s}"].fillna(0) * usage).where((b.hurt < 3) & rb, 0)
        total = v.groupby(team).transform("sum")
        n[f"rbn_{s}"] = (v / total.clip(lower=.3)).where(rb)
        if s == "f":
            n["others"] = (total - v).where(rb)
    n["rb_exp"] = n.rbn_f * n.pool_share * b.t_carries

    # this season against last, and games with this team
    share = b.car_share.where(on).astype(float)
    past = lambda x: x.groupby(year).cumsum().groupby(year).shift(fill_value=0)
    n["now_n"] = past(share.notna().astype(float))
    n["now_sh"] = past(share.fillna(0)) / n.now_n.replace(0, np.nan)
    old = share.groupby(year).agg(["mean", "count"])
    old.index = pd.MultiIndex.from_arrays([old.index.get_level_values(0), old.index.get_level_values(1) + 1])
    n[["old_sh", "old_n"]] = old.reindex(pd.MultiIndex.from_arrays(year)).to_numpy()
    played = b.played.fillna(0)
    n["with_team"] = played.groupby([b.player_id, b.team]).cumsum() - played

    # who at his position came back or dropped out, and the best of the others
    usual = b.car_share_s.fillna(0)
    back, gone = usual.where(active & (b.last_snap.fillna(0) == 0), 0), usual.where(~active & (b.last_snap.fillna(0) > .1), 0)
    n["back"], n["gone"] = back.groupby(spot).transform("sum") - back, gone.groupby(spot).transform("sum") - gone
    n["n_act"] = active.astype(float).groupby(spot).transform("sum")
    snaps = b.exp_snap.where(active, 0)
    for name, v in (("best_other", (usual * usage).where(active, 0)), ("snap_other", snaps)):
        place = v.groupby(spot).rank(ascending=False, method="first")
        n[name] = np.where(place == 1, v.where(place == 2).groupby(spot).transform("max"), v.groupby(spot).transform("max"))
    n["snap_part"] = snaps / snaps.groupby(spot).transform("sum").clip(lower=.2)
    n["depth"] = b["rank"].where(active).groupby(spot).rank(method="min")
    n["depth_move"] = (b["rank"] - b["rank"].groupby(b.player_id, sort=False).shift()).clip(-3, 3)
    n["rank_other"] = np.where(n.depth == 1, np.nan, b["rank"].where(active).groupby(spot).transform("min") - b["rank"])
    n["like_sh"], n["like_w"] = _same_backs(b, active)

    # early work, goal line work, and whether the first rush changed hands
    for c in ("open3", "early", "goal"):
        v = b[c].where(rb)
        s = (v / v.groupby(team).transform("sum").replace(0, np.nan)).where(on)
        n[f"{c}_l"], n[f"{c}_f"], n[f"{c}_s"] = s.groupby(b.player_id, sort=False).shift(), _ew(s, b.player_id, 2.5), _ew(s, b.player_id, 10)
    n["lead_jump"] = n.open3_l - n.open3_s
    n["goal_exp"] = n.goal_s.fillna(0) * b.t_rushing_tds
    k = b.open3.where(rb, 0) + .01 * b.des.where(rb, 0)
    top = b.loc[k > 0, GAME + ["player_id"]].assign(k=k[k > 0]).sort_values(["k", "player_id"]).drop_duplicates(GAME, keep="last").set_index(GAME).player_id
    games = b[GAME].drop_duplicates()
    games["lead"] = pd.MultiIndex.from_frame(games[GAME]).map(top)
    was = [b[GAME].merge(games.assign(lead=games.groupby("team", sort=False).lead.shift(i)), on=GAME, how="left").lead for i in (1, 2, 3)]
    a, c, d = ((x == b.player_id).astype(float) for x in was)
    n["lead_n"], n["lost_lead"], n["new_lead"] = a + a * c + a * c * d, (1 - a) * c, a * (1 - c) * (1 - d)
    here = active.groupby([b.game_id, b.player_id]).max()
    n["lead_out"] = 1. - pd.Series(pd.MultiIndex.from_arrays([b.game_id, was[0]]).map(here), b.index).eq(True)

    # what the quarterback's own runs leave for the backs
    passer = b.pos.eq("QB")
    for c in ("kneel", "scram", "des"):
        for s, h in (("f", 4), ("s", 16)):
            n[f"{c}_{s}"] = _ew(b[c].where(passer & on & (b.attempts > 10)), b.player_id, h)
    now = b[GAME].assign(r=n[["des_s", "scram_s", "kneel_s"]].sum(axis=1, min_count=1))[passer & (b.qb1 == 1)].drop_duplicates(GAME).set_index(GAME).r
    n["qb_runs"] = b[GAME].join(now, on=GAME).r
    n["rb_pool"] = b.t_carries - n.qb_runs.fillna(3.5)
    n["rb_exp2"] = n.rbn_f * n.rb_pool
    n = n.set_index(b._at.to_numpy()).sort_index().set_axis(index).astype("float32")
    return pd.concat([b.sort_values("_at").set_axis(index).drop(columns=["_at"] + ROLES), n], axis=1)


def _same_backs(b, active, halflife=8, harsh=6):
    """His share in the team's last 24 games, counting most those where the same backs were active."""
    d, out, past = b[b.pos.eq("RB")], np.full((len(b), 2), np.nan), {}
    ids, on, played = d.player_id.to_numpy(), active[d.index].to_numpy(), d.played.to_numpy()
    size, share, at = d.car_share_s.fillna(.05).to_numpy(), np.nan_to_num(d.car_share.to_numpy()), d.index.to_numpy()
    for (_, team), ix in d.groupby(GAME, sort=False).indices.items():
        now = {ids[i]: size[i] for i in ix if on[i]}
        seen = past.setdefault(team, [])
        like = [.5 ** ((len(seen) - 1 - j) / halflife) * np.exp(-harsh * sum(max(now.get(p, 0), was.get(p, 0)) for p in set(now) ^ set(was))) for j, (was, _) in enumerate(seen)]
        for i in ix:
            z = [(w, got[ids[i]]) for w, (_, got) in zip(like, seen) if ids[i] in got]
            if z:
                total = sum(w for w, _ in z)
                out[at[i]] = (sum(w * s for w, s in z) / total if total > 1e-9 else np.nan), total
        if np.nansum(played[ix]) > 0:
            there = [i for i in ix if played[i] == 1]
            seen.append(({ids[i]: size[i] for i in there}, {ids[i]: share[i] for i in there}))
            del seen[:-24]
    return out[:, 0], out[:, 1]
