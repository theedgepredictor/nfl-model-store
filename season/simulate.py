"""The forward pass: draw the games left, seed both conferences, play the bracket."""
from collections import Counter

import numpy as np
from scipy.stats import norm

from matchup.context import DIV, TEAMS
from matchup.teams import SIGMA

from .standings import CONFERENCES, Table

OUTCOMES = ("playoffs", "division", "first_seed", "conference", "super_bowl")


def spots(season):
    return 7 if season >= 2020 else 6


def bracket(seeds, play):
    """One conference. The higher seed hosts, and the top seed left always meets the lowest one left."""
    n = len(seeds)
    byes = 8 - n
    alive = list(range(byes))
    alive += [i if play(seeds[i], seeds[n - 1 - (i - byes)], False) else n - 1 - (i - byes) for i in range(byes, byes + (n - byes) // 2)]
    while len(alive) > 1:
        alive.sort()
        alive = [alive[i] if play(seeds[alive[i]], seeds[alive[-1 - i]], False) else alive[-1 - i] for i in range(len(alive) // 2)]
    return seeds[alive[0]]


def first_round(seeds):
    n = len(seeds)
    return {(seeds[i], seeds[n - 1 - (i - (8 - n))]) for i in range(8 - n, 4)}


def run(games, season, rating, home_edge, sims=20000, tau=0.0, seed=1, tie_rate=0.0, decided=None, priced=None, wildcard=frozenset()):
    """Play the season `sims` times.

    games: regular-season rows of (home, away, result, expected). `result` is the home margin of a finished game, else None.
    `expected` is the home margin the model expects of an unfinished one.
    tau: how unsure each team's strength is, in points. One draw per team and run, so a team that is better than we think is
    better all the way through. The luck of each game is narrowed to match, so every game's average chance stays the model's.
    decided: {frozenset(two teams): winner} for playoff games already played.
    priced: {frozenset(two teams): (home, expected margin)} for playoff games scheduled and not finished.
    wildcard: {(home, away)} of the real first round, once it is set; a run's seeding has to produce these games.
    Returns (chances, chance of each seed, average final wins, share of runs that needed a random draw).
    """
    rng = np.random.default_rng(seed)
    ix = {t: i for i, t in enumerate(TEAMS)}
    luck = np.sqrt(SIGMA ** 2 - 2 * tau ** 2)
    off = rng.normal(0, 1, (sims, 32)) * tau
    done = [(h, a, m) for h, a, m, _ in games if m is not None]
    todo = [(h, a, e) for h, a, m, e in games if m is None]
    h, a = [ix[g[0]] for g in todo], [ix[g[1]] for g in todo]
    margins = np.array([g[2] for g in todo]) + off[:, h] - off[:, a] + rng.normal(0, 1, (sims, len(todo))) * luck
    margins[rng.random(margins.shape) < tie_rate] = 0  # the model's chance is the chance given that someone wins
    coins = rng.random((sims, 32))
    count = {k: Counter() for k in OUTCOMES}
    seeded = {t: [0] * spots(season) for t in TEAMS}
    wins, drawn = Counter(), 0
    decided, priced = decided or {}, priced or {}
    lost = {t for two, winner in decided.items() for t in two if t != winner}
    for i in range(sims):
        results = done + [(g[0], g[1], m) for g, m in zip(todo, margins[i].tolist())]
        coin = coins[i]
        for _ in range(100):
            table = Table(results, dict(zip(TEAMS, coin.tolist())))
            field = [table.seeds(c, spots(season)) for c in CONFERENCES]
            if wildcard <= set().union(*(first_round(s) for s, _ in field)):
                break
            coin = rng.random(32)  # a drawn tie went against the games really played: draw it again
        wins.update(table.w)
        strength = {t: rating[t] + o for t, o in zip(TEAMS, off[i].tolist())}

        def play(home, away, neutral):
            won = decided.get(frozenset((home, away)))
            if won:
                return won == home
            if home in lost or away in lost:  # a drawn tie can pair teams that never met: a beaten one stays beaten
                return home not in lost
            host, expected = priced.get(frozenset((home, away)), (home, rating[home] - rating[away] + (0 if neutral else home_edge)))
            doubt = strength[home] - rating[home] - strength[away] + rating[away]
            return (expected if host == home else -expected) + doubt + rng.normal(0, luck) > 0
        champs = []
        for seeds, winners in field:
            count["playoffs"].update(seeds)
            count["division"].update(winners)
            count["first_seed"][seeds[0]] += 1
            for n, t in enumerate(seeds):
                seeded[t][n] += 1
            champs.append(bracket(seeds, play))
            count["conference"][champs[-1]] += 1
        count["super_bowl"][champs[0] if play(champs[0], champs[1], True) else champs[1]] += 1
        drawn += table.coin_used
    return ({k: {t: v[t] / sims for t in TEAMS} for k, v in count.items()}, {t: [n / sims for n in v] for t, v in seeded.items()},
            {t: wins[t] / sims for t in TEAMS}, drawn / sims)


def home_chance(expected):
    return float(norm.cdf(expected / SIGMA))


def margin_for(chance):
    return float(norm.ppf(chance) * SIGMA)


def settled(games, season):
    """What the win counts alone already decide: {team: {outcome: 'clinched' | 'out'}}.

    Never wrong, but not complete: a place that is certain only through a tie-breaker stays open until the games end.
    """
    won, left, total = dict.fromkeys(TEAMS, 0.0), dict.fromkeys(TEAMS, 0), dict.fromkeys(TEAMS, 0)
    for h, a, m, _ in games:
        for t, margin in ((h, m), (a, None if m is None else -m)):
            total[t] += 1
            if margin is None:
                left[t] += 1
            else:
                won[t] += 1 if margin > 0 else .5 if margin == 0 else 0
    # the lowest and highest winning percentage each team can finish with: teams may play unequal numbers of games
    low = {t: won[t] / max(total[t], 1) for t in TEAMS}
    high = {t: (won[t] + left[t]) / max(total[t], 1) for t in TEAMS}
    wild = spots(season) - 4
    out = {t: {} for t in TEAMS}
    for t in TEAMS:
        conf = [x for x in TEAMS if x != t and DIV[x][:3] == DIV[t][:3]]
        mates = [x for x in conf if DIV[x] == DIV[t]]

        def extra(ahead):  # how many of those teams cannot be their division's winner
            return sum(max(n - 1, 0) for n in Counter(DIV[x] for x in ahead).values())
        could = [x for x in conf if high[x] >= low[t]]  # could finish level or ahead
        sure = [x for x in conf if low[x] > high[t]]  # will finish ahead
        lost_division = any(x in sure for x in mates)
        if not any(x in could for x in mates):
            out[t]["division"] = out[t]["playoffs"] = "clinched"
        elif lost_division:
            out[t]["division"] = "out"
        # in the worst case the winner of its own division is one of `could`, so it does not take a wild-card place
        if extra(could) <= wild - 1:
            out[t]["playoffs"] = "clinched"
        if lost_division and extra(sure) >= wild:
            out[t]["playoffs"] = "out"
        if not could:
            out[t]["first_seed"] = "clinched"
        elif sure:
            out[t]["first_seed"] = "out"
        if out[t].get("playoffs") == "out":
            out[t]["conference"] = out[t]["super_bowl"] = out[t]["first_seed"] = "out"
    return out
