"""A closer look at one lead: returning players plus the coach's record.  python -m review.lead

Three questions, set before looking: does it help in most single seasons, does it help most early in the year as the reason behind it says, and
does it help more when the weights are learned from past betting lines, which carry far less luck than scores?
"""
import numpy as np
import pandas as pd

from matchup import teams

from . import ideas, spike, tables


def taught(f, x, base, first=2019):
    """Our margin plus a correction whose weights come from earlier seasons' gap between the line and us. The line of the game itself is never used."""
    own = base - _other(f, base)
    diff = x[[c for c in x if not c.startswith("opp_")]].to_numpy() - x[[c for c in x if c.startswith("opp_")]].to_numpy()
    out = pd.Series(np.nan, f.index)
    for y in range(first + 1, f.season.max() + 1):  # the first season has no earlier gap to learn from
        old = (f.season < y) & f.spread.notna() & own.notna()
        sd = diff[old].std(axis=0)
        z = diff / np.where(sd > 0, sd, 1)
        w = np.linalg.solve(z[old].T @ z[old] + 50 * np.eye(z.shape[1]), z[old].T @ (f.spread - own)[old])
        now = f.season == y
        out[now] = own[now] + z[now] @ w
    return own, out


def _other(f, v):
    k = pd.Series(v.to_numpy(), pd.MultiIndex.from_frame(f[["game_id", "team"]]))
    return pd.Series(k.reindex(pd.MultiIndex.from_frame(f[["game_id", "opp"]])).to_numpy(), f.index)


def gain(f, old, new, rows):
    d = pd.DataFrame({"a": (old - f.margin) ** 2, "b": (new - f.margin) ** 2})[rows & (f.is_home_side == 1)].dropna()
    s = d.a - d.b
    return f"{len(d):5} games  {100 * s.mean() / d.a.mean():+.2f}%  z={s.mean() / s.sem():+.1f}"


def main():
    f = pd.read_parquet(tables.CACHE / "teams.parquet").sort_values("kickoff").reset_index(drop=True)
    cols = teams.columns(teams.DROPPED)
    model = f[["season", "points"]].join(spike._fill(f, f[cols]))
    base = teams.walk(model, "points", cols, first=2019)
    x = spike._inputs(f, ideas.IDEAS["back_and_coach"])
    trial = teams.walk(model.join(x), "points", cols + list(x), first=2019)
    own, new = base - _other(f, base), trial - _other(f, trial)
    print("squared error of the winning margin removed, weights learned from scores")
    for y in range(2019, f.season.max() + 1):
        print(f"  {y}        ", gain(f, own, new, f.season == y))
    for name, k in (("weeks 1-6 ", f.week <= 6), ("weeks 7-12", f.week.between(7, 12)), ("week 13 on", f.week >= 13)):
        print(f"  {name}  ", gain(f, own, new, k & (f.season >= 2019)))
    _, t = taught(f, x, base)
    print("weights learned from past betting lines")
    for name, k in (("2020-2021 ", f.season.between(2020, 2021)), ("2022-2026 ", f.season >= 2022), ("weeks 1-6 ", (f.week <= 6) & (f.season >= 2020))):
        print(f"  {name}  ", gain(f, own, t, k))


if __name__ == "__main__":
    main()
