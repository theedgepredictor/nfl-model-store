"""Seed a conference by the NFL's tie-breaking procedures (operations.nfl.com, "NFL tie-breaking procedures").

shortcut: the steps after strength of schedule (points rankings, net points, net touchdowns) need scores, and a
simulated game has only a winner, so a tie that gets that far is drawn at random and counted.
"""
from matchup.context import DIV, DIVISIONS

CONFERENCES = ("AFC", "NFC")
COIN_STEP = {True: 6, False: 5}  # where the coin sits among the steps, by tie within a division or not


class Table:
    """One season's regular-season results. `games` is (home, away, home margin) rows."""

    def __init__(self, games, coin):
        self.w = {t: 0.0 for t in DIV}  # ties count half
        self.n = dict.fromkeys(DIV, 0)
        self.log = {t: [] for t in DIV}  # (opponent, 1/.5/0, margin)
        for h, a, m in games:
            r = 1.0 if m > 0 else 0.0 if m < 0 else .5
            for t, o, won in ((h, a, r), (a, h, 1 - r)):
                self.w[t] += won
                self.n[t] += 1
                self.log[t].append((o, won))
        self.coin, self.coin_used = coin, False  # {team: random number}, the last step

    def pct(self, t):
        return self.w[t] / self.n[t] if self.n[t] else 0.0

    def _record(self, t, keep):
        r = [won for o, won in self.log[t] if keep(o)]
        return (sum(r) / len(r), len(r)) if r else (None, 0)

    def _strength(self, opps):
        g = sum(self.n[o] for o in opps)
        return sum(self.w[o] for o in opps) / g if g else 0.0

    def _common(self, group):
        c = set.intersection(*({o for o, _ in self.log[t]} for t in group))
        return c.difference(group)

    def _steps(self, group, division):
        """One {team: value} per step, higher is better; a step that does not apply gives None."""
        def h2h():
            r = {t: self._record(t, lambda o: o in group) for t in group}
            if division or len(group) == 2:
                return {t: p for t, (p, n) in r.items()} if all(n for _, n in r.values()) else None
            # three or more wild-card clubs: only a sweep counts
            beat = {t: {o for o, won in self.log[t] if o in group and won == 1} for t in group}
            lost = {t: {o for o, won in self.log[t] if o in group and won < 1} for t in group}
            v = {t: 1 if len(beat[t]) == len(group) - 1 and not lost[t] else
                    -1 if not beat[t] and {o for o, won in self.log[t] if o in group and won == 0} == set(group) - {t} else 0 for t in group}
            return v
        yield h2h

        def common():
            c = self._common(group)
            r = {t: self._record(t, lambda o: o in c) for t in group}
            need = 1 if division else 4
            return {t: p for t, (p, n) in r.items()} if all(n >= need for _, n in r.values()) else None

        def conference():
            return {t: self._record(t, lambda o: DIV[o][:3] == DIV[t][:3])[0] or 0 for t in group}
        if division:
            yield lambda: {t: self._record(t, lambda o: DIV[o] == DIV[t])[0] or 0 for t in group}
            yield common
            yield conference
        else:
            yield conference
            yield common
        yield lambda: {t: self._strength([o for o, won in self.log[t] if won == 1]) for t in group}
        yield lambda: {t: self._strength([o for o, _ in self.log[t]]) for t in group}
        yield lambda: {t: self.coin[t] for t in group}  # the last step used: see the shortcut note above

    def best(self, group, division):
        """The one team of a tied group that ranks first. Whenever a step drops someone, start again with the rest."""
        if len(group) == 1:
            return group[0]
        for i, step in enumerate(self._steps(group, division)):
            v = step()
            if v is None:
                continue
            top = max(v.values())
            keep = [t for t in group if v[t] >= top - 1e-9]
            if len(keep) < len(group):
                self.coin_used |= i == COIN_STEP[division]
                return self.best(keep, division)
        raise AssertionError(f"coin flip did not separate {group}")

    def order_division(self, teams):
        left, out = list(teams), []
        while left:
            top = max(self.pct(t) for t in left)
            out.append(self.best([t for t in left if self.pct(t) == top], True))
            left.remove(out[-1])
        return out

    def rank(self, teams, orders, places):
        """Rank clubs from different or the same divisions: wild-card rules, one per division at a time."""
        left, out = set(teams), []
        while left and len(out) < places:  # a tie below the last place decides nothing, so it is never broken
            top = max(self.pct(t) for t in left)
            tied = []
            for order in orders:  # only the highest club of each division may compete
                first = next((t for t in order if t in left), None)
                if first is not None and self.pct(first) == top:
                    tied.append(first)
            out.append(self.best(tied, False))
            left.remove(out[-1])
        return out

    def seeds(self, conference, spots):
        """Seeds 1..spots, and each division's winner."""
        orders = [self.order_division(DIVISIONS[d].split()) for d in sorted(DIVISIONS) if d.startswith(conference)]
        winners = [o[0] for o in orders]
        top = self.rank(winners, orders, 4)
        rest = self.rank([t for o in orders for t in o[1:]], [o[1:] for o in orders], spots - 4)
        return top + rest, winners
