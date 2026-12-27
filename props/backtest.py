"""Our projections against the final prop line, stat by stat:  python -m props.backtest

Everything is chosen on 2023 and 2024 and judged on 2025 and the first five weeks of 2026. Writes props/record.json. `--check` then plays the
winners once on the later weeks of 2026 with nothing changed, and a stat keeps its edge only if it wins there too. Rebuilding the projections
takes about ten minutes and 3 GB; --projections reuses a saved table.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from matchup import data, teams

from . import lines

RECORD = Path(__file__).parent / "record.json"
CHOOSE, FIRST = (2023, 2024), 2023  # 2022's final lines are mixed with ones taken during games
THRESHOLDS = (0, .02, .04, .06, .08, .10)  # expected profit a pick needs
LAST = (2026, 5)  # the last season and week the rules were judged on; later weeks are for --check
THROUGH = 15  # the last week of --check: the last one with every result when it was run
SURE = .10  # a check may show no profit in at most this part of the redrawn seasons, at the consensus and at the books; set before looking
FEW = 20  # fewer picks than this say nothing
ENOUGH = 40  # picks a threshold needs before it can be chosen


def projections(last):
    """Every player's line and every team's points for each game, from models that saw only earlier seasons and finished weeks."""
    from matchup import pipeline, players
    need = sorted({p for s in lines.STATS.values() for p in lines.PARTS.get(s, {s: 1})})
    w = pipeline.build(last)
    b = w.panel
    out = b[["game_id", "season", "player_id", "played", *need]].join(pd.DataFrame({f"p_{s}": players.project(b, s, FIRST) for s in need}))
    return out[out.season >= FIRST], w.teams[["game_id", "is_home_side", "points", "own_points", "opp_points", "opp_own_points"]]


def grade(p, x):
    """One row per line on a player who took the field, with our number and the result. A bet on a player who sat out is refunded."""
    rows = []
    for s in x.stat.unique():
        parts = lines.PARTS.get(s, {s: 1})
        rows.append(p[["game_id", "player_id", "played"]].assign(stat=s, result=sum(p[k].fillna(0) * n for k, n in parts.items()), ours=sum(p[f"p_{k}"] * n for k, n in parts.items())))
    d = x.merge(pd.concat(rows), on=["game_id", "player_id", "stat"])
    return d[d.played.eq(1) & d.ours.notna()].reset_index(drop=True)


def grade_games(t, x):
    """The same for the game's own lines: our points without the line, and the score."""
    h = t[t.is_home_side.eq(1) & t.points.notna() & t.own_points.notna()]
    ours = lines.game_numbers(h.own_points, h.opp_own_points, teams.win_prob(h.own_points - h.opp_own_points))
    came = lines.game_numbers(h.points, h.opp_points, (np.sign(h.points - h.opp_points) + 1) / 2)  # a tie refunds a bet on the winner
    d = pd.concat([pd.DataFrame(dict(game_id=h.game_id, stat=s, ours=ours[s], result=came[s])) for s in lines.GAME])
    return x.merge(d, on=["game_id", "stat"]).reset_index(drop=True)


def odds(p):
    return np.log(p / (1 - p))


def fit(d):
    """How far to move from the line's own chance: a lean plus a weight on our gap, both pulled toward zero, which means trusting the line."""
    d = d[d.result != d.line]
    base, gap, sign = odds(d.chance).to_numpy(), d.gap.to_numpy(), np.where(d.result > d.line, -1, 1)
    return minimize(lambda b: np.logaddexp(0, sign * (base + b[0] + b[1] * gap)).sum() + 2 * b[0] ** 2 + .5 * b[1] ** 2, [0, 0]).x


def pick(d, b):
    """The better side of each line and the profit we would expect from it."""
    over = 1 / (1 + np.exp(-(odds(d.chance) + b[0] + b[1] * d.gap)))
    a, u = over * lines.payout(d.over) - 1, (1 - over) * lines.payout(d.under) - 1
    return pd.DataFrame(dict(side=np.where(a >= u, "over", "under"), expected=np.maximum(a, u)), d.index)


def settle(d, side):
    """Profit per unit at the real price; a tie is refunded."""
    won = np.where(side == "over", d.result > d.line, d.result < d.line)
    price = np.where(side == "over", lines.payout(d.over), lines.payout(d.under))
    return pd.Series(np.where(d.result == d.line, 0, np.where(won, price - 1, -1.)), d.index)


def spread(x, game, n=4000):
    """Averages from redrawing whole games, since players in one game rise and fall together."""
    z = pd.DataFrame(dict(x=np.asarray(x, float), g=np.asarray(game))).groupby("g").x.agg(["sum", "count"]).to_numpy()
    s = z[np.random.default_rng(0).integers(0, len(z), (n, len(z)))].sum(1)
    return s[:, 0] / s[:, 1]


def summary(profit, game):
    """How a set of picks did. `luck`: how often redrawn games would show no profit at all."""
    s = spread(profit, game)
    return dict(picks=len(profit), won=(profit > 0).sum() / (profit != 0).sum(), profit=profit.mean(), profit_range=np.percentile(s, [5, 95]).tolist(), luck=float((s <= 0).mean()))


def test_stat(d, books):
    early = d.season.isin(CHOOSE)
    scale = (d.result - d.base)[early].abs().mean()
    d = d.assign(gap=(d.ours - d.base) / scale)
    a, b = d[early], d[~early]
    seen = []  # each early season picked by a fit on the other one
    for y in CHOOSE:
        k = a[a.season == y]
        p = pick(k, fit(a[a.season != y]))
        seen.append(p.assign(profit=settle(k, p.side)))
    seen = pd.concat(seen)
    worth = {t: seen.profit[seen.expected > t] for t in THRESHOLDS}
    able = [t for t in THRESHOLDS if len(worth[t]) >= ENOUGH]
    least = max(able, key=lambda t: worth[t].sum()) if able else 0
    w = fit(a)
    p = pick(b, w)
    k = p.expected > least
    profit, game = settle(b, p.side)[k], b.game_id[k]
    leans = np.where(b.ours > b.base, "over", "under")
    whole = b.result != b.line
    right = (settle(b, leans) > 0)[whole]
    lean = spread(right, b.game_id[whole])
    miss_ours, miss_line = (b.result - b.ours).abs(), (b.result - b.base).abs()
    better = spread(miss_line - miss_ours, b.game_id)
    r = dict(chosen_on=len(a), lines=len(b), our_miss=miss_ours.mean(), line_miss=miss_line.mean(), closer=np.percentile(better, [5, 95]).tolist(),
             right=right.mean(), right_range=np.percentile(lean, [5, 95]).tolist(), lean_profit=settle(b, leans).mean(),
             scale=scale, weights=w.tolist(), least=least, early_profit=worth[least].mean() if len(worth[least]) else None, picks=int(k.sum()))
    if k.sum() >= FEW:
        r.update(summary(profit, game), unders=float((p.side[k] == "under").mean()), blind_under=settle(b, np.full(len(b), "under")).mean())
        # the consensus is an average nobody offers, so the same rule must also win at each real book's own number and price
        o = books[~books.season.isin(CHOOSE)].assign(gap=lambda x: (x.ours - x.base) / scale)
        q = pick(o, w)
        q = q[q.expected > least]
        if len(q) >= FEW:
            r["books"] = summary(settle(o.loc[q.index], q.side), o.game_id[q.index])
    return r, pd.DataFrame(dict(profit=profit, game_id=game))


def run(d, books):
    out, bets = {}, []
    for s, x in d.groupby("stat"):
        early = x.season.isin(CHOOSE).sum()
        if early >= 300 and len(x) - early >= 300:
            out[s], k = test_stat(x, books[books.stat == s])
            bets.append(k)
    for r in out.values():  # one stat in twenty would pass by luck alone, so each must clear a bar divided by the number of stats
        r["edge"] = all(x.get("luck", 1) < .05 / len(out) for x in (r, r.get("books", {})))
    bets = pd.concat(bets)
    s = spread(bets.profit, bets.game_id)
    return dict(stats=out, tried=len(out) * len(THRESHOLDS), picks=len(bets), profit=bets.profit.mean(), profit_range=np.percentile(s, [5, 95]).tolist())


def confirm(stats, d, books):
    """Play each winner on weeks its rules have never seen, and note how it went."""
    kept = {}
    for s, r in stats.items():
        if not r["edge"]:
            continue
        got = []
        for x in (d[d.stat == s], books[books.stat == s]):
            p = pick(x.assign(gap=(x.ours - x.base) / r["scale"]), r["weights"])
            p = p[p.expected > r["least"]]
            got.append(summary(settle(x.loc[p.index], p.side), x.game_id[p.index]) if len(p) >= FEW else dict(picks=len(p)))
        r["check"] = dict(got[0], books=got[1])
        kept[s] = all(g.get("luck", 1) < SURE for g in got)
    return kept


def tidy(v):
    if isinstance(v, dict):
        return {k: tidy(x) for k, x in v.items()}
    if isinstance(v, list):
        return [tidy(x) for x in v]
    return v if v is None or isinstance(v, (bool, str, int)) else round(float(v), 4)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--projections", type=Path, help="folder of saved tables: read if there, else written")
    a.add_argument("--check", action="store_true", help="play the winners on the weeks after the test, rules unchanged")
    a = a.parse_args()
    if a.projections and a.projections.exists():
        p, t = (pd.read_parquet(a.projections / f"{n}.parquet") for n in ("players", "teams"))
    else:
        p, t = projections(LAST[0])
        if a.projections:
            a.projections.mkdir(parents=True)
            p.to_parquet(a.projections / "players.parquet"), t.to_parquet(a.projections / "teams.parquet")
    p = p[p.season >= FIRST]
    years = [LAST[0]] if a.check else range(FIRST, LAST[0] + 1)
    raw, games = pd.concat([lines.load(y) for y in years], ignore_index=True), data.games(years)
    late = raw.season.eq(LAST[0]) & raw.week.gt(LAST[1])
    raw = raw[late & raw.week.le(THROUGH) if a.check else ~late]
    roster = data.read_seasons("roster_weekly", years).rename(columns={"gsis_id": "player_id"})
    roster["team"] = data.fix_team(roster.team)

    def at(book):
        x = lines.match(lines.pair(raw, book), games, roster)
        return grade(p, x[lines.usable(x)])
    x = lines.game_lines(games)
    late = x.season.eq(LAST[0]) & x.week.gt(LAST[1])
    g = grade_games(t, x[late & x.week.le(THROUGH) if a.check else ~late])  # one set of game lines, at prices that were on offer, so it stands for the books too
    d, books = pd.concat([at(lines.CONSENSUS), g], ignore_index=True), pd.concat([*(at(b) for b in lines.BOOKS), g], ignore_index=True)
    if a.check:
        r = json.loads(RECORD.read_text("utf8"))
        kept = confirm(r["stats"], d, books)
        for s, ok in kept.items():
            r["stats"][s]["edge"] = ok
        r["checked"] = [LAST[0], int(d.week.min()), int(d.week.max())]
        print(json.dumps(tidy({s: dict(kept=ok, **r["stats"][s]["check"]) for s, ok in kept.items()}), indent=1))
    else:
        r = dict(chosen=list(CHOOSE), judged=[CHOOSE[-1] + 1, *LAST], checked=None, **run(d, books))
        t = pd.DataFrame(r["stats"]).T[["lines", "our_miss", "line_miss", "right", "picks", "won", "profit", "luck", "edge"]]
        print(t.map(lambda v: round(v, 3) if isinstance(v, float) else v).to_string())
    RECORD.write_text(json.dumps(tidy(r), indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
