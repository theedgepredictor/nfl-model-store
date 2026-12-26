"""Try one addition at a time: python -m review.spike [idea ...]

`points` and `margin` decide. `line` asks a different question: does the idea help us guess the betting line? The line moves far less by chance
than a score does, so it shows sooner whether an idea holds something the market already knows and we leave out. It is a hint, never a pass.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from statistics import NormalDist

if __name__ == "__main__":
    # These small ridge fits spend more time starting threads than solving.
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import pandas as pd

from matchup import teams
from . import ideas, tables

PERIODS = {"2019-2021": (2019, 2021), "2022-2026": (2022, 2026)}
OUTPUT = tables.ROOT / "data" / "game_reviews" / "ideas.json"


def _fill(f, x):
    missing = x.columns[x.isna().any()]
    if not len(missing):
        return x
    # All games at the same kickoff see the same history.
    grouped = x[missing].groupby([f.season, f.kickoff])

    def before(d):
        return d.groupby(level=0).cumsum().groupby(level=0).shift()

    mean = before(grouped.sum()) / before(grouped.count()).replace(0, np.nan)
    past = mean.reindex(pd.MultiIndex.from_frame(f[["season", "kickoff"]]))
    past.index = x.index
    return x.fillna(past).fillna(0)


def _inputs(f, idea):
    raw = idea["build"](f).set_index(ideas.KEY)[idea["columns"]]
    own = f[ideas.KEY].join(raw, on=ideas.KEY, validate="one_to_one")
    own = _fill(f, own[idea["columns"]])
    other = own.set_index([f.game_id, f.team]).add_prefix("opp_")
    opponent = f[["game_id", "opp"]].join(other, on=["game_id", "opp"])
    return own.join(opponent[other.columns].fillna(0))


def _loss(d, target):
    errors = d[["base", "trial"]].sub(d.points, axis=0)
    if target == "points":
        return errors.pow(2).groupby(d.game_id).mean()
    sign = 2 * d.is_home_side.astype(int) - 1
    return errors.mul(sign, axis=0).groupby(d.game_id).sum().pow(2)


def compare(f, base, trial):
    d = f[["game_id", "season", "points", "is_home_side"]].assign(base=base, trial=trial).dropna()
    d = d[d.groupby("game_id").game_id.transform("size") == 2]
    results = []
    for target in ("points", "margin"):
        for period, (start, end) in PERIODS.items():
            loss = _loss(d[d.season.between(start, end)], target)
            saved = loss.base - loss.trial
            se = saved.sem()
            gain = 100 * saved.mean() / loss.base.mean() if loss.base.mean() > 0 else 0.
            z = saved.mean() / se if se > 0 else 0.
            results.append(dict(target=target, period=period, gain_pct=float(gain), z=float(z)))
    return results


def compare_line(f, base, trial):
    d = f[["season", "spread"]].assign(base=base, trial=trial)[(f.is_home_side == 1) & f.points.notna()].dropna()
    old, new = (d.base - d.spread) ** 2, (d.trial - d.spread) ** 2
    out = []
    for period, (start, end) in PERIODS.items():
        k = d.season.between(start, end)
        saved = (old - new)[k]
        out.append(dict(target="line", period=period, gain_pct=float(100 * saved.mean() / old[k].mean()), z=float(saved.mean() / saved.sem()) if saved.sem() > 0 else 0.))
    return out


def verdict(results):
    first, second = PERIODS
    for target in ("points", "margin"):
        r = {row["period"]: row for row in results if row["target"] == target}
        if first in r and second in r and r[first]["z"] >= 2 and r[second]["gain_pct"] > 0 and r[second]["z"] >= 1:
            return "trial"
    return "failed"


def _save(rows):
    old = json.loads(OUTPUT.read_text("utf8")) if OUTPUT.exists() else []
    index = {row["id"]: row for row in old}
    index.update({row["id"]: row for row in rows})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(list(index.values()), indent=2, allow_nan=False) + "\n", encoding="utf8")


def run(keys):
    f = pd.read_parquet(tables.CACHE / "teams.parquet").sort_values("kickoff").reset_index(drop=True)
    cols = teams.columns(teams.DROPPED)
    model = f[["season", "points", "spread"]].join(_fill(f, f[cols]))
    base, base_line = teams.walk(model, "points", cols, first=2019), teams.walk(model, "spread", cols, first=2019)
    rows = []
    for key in keys:
        idea = ideas.IDEAS[key]
        x = _inputs(f, idea)
        trial = teams.walk(model.join(x), "points", cols + list(x), first=2019)
        results = compare(f, base, trial) + compare_line(f, base_line, teams.walk(model.join(x), "spread", cols + list(x), first=2019))
        status = verdict(results)
        rows.append(dict(id=key, name=idea["name"], group=idea["group"], why=idea["why"], status=status,
                         results=results, tested_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))
        print(f"{key}  {status}")
        for r in results:
            print(f"  {r['target']:6}  {r['period']}  {r['gain_pct']:+.3f}% squared error removed  z={r['z']:+.2f}")
    _save(rows)
    normal = NormalDist()
    chance = normal.cdf(-2) * normal.cdf(-1)
    print(f"{len(rows)} ideas tried. With independent periods and normal scores, expect at most "
          f"{2 * len(rows) * chance:.2f} passes by luck across both targets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ideas", nargs="*", help="defaults to all ideas and three noise checks")
    keys = list(dict.fromkeys(parser.parse_args().ideas or ideas.IDEAS))
    for key in keys:
        if key not in ideas.IDEAS:
            parser.error(f"unknown idea {key}. Choose from {', '.join(ideas.IDEAS)}")
    run(keys)


if __name__ == "__main__":
    main()
