"""Player prop lines from odds-data: one row per player, game and stat, tied to nflverse ids."""
import numpy as np
import pandas as pd

from matchup import data

SOURCE = "https://raw.githubusercontent.com/theedgepredictor/odds-data/main/data/processed/football/nfl/player_props"
CONSENSUS, BOOKS = 15, [68, 69, 79]
# prop name in odds-data -> our stat; a stat made of others lists its parts
STATS = {"passing_yards": "passing_yards", "attempts": "attempts", "completions": "completions", "passing_tds": "passing_tds",
         "passing_interceptions": "passing_interceptions", "rushing_yards": "rushing_yards", "rushing_attempts": "carries",
         "receiving_yards": "receiving_yards", "receptions": "receptions", "rushing_receiving_yards": "rushing_receiving_yards",
         "passing_rushing_yards": "passing_rushing_yards", "tackles_assists": "tackles", "core_bet_type_578_sacks": "def_sacks",
         "kicking_points": "kicking_points", "field_goals_made": "fg_made", "extra_points_made": "pat_made"}
PARTS = {"rushing_receiving_yards": {"rushing_yards": 1, "receiving_yards": 1}, "passing_rushing_yards": {"passing_yards": 1, "rushing_yards": 1},
         "kicking_points": {"fg_made": 3, "pat_made": 1}}
GAME = ["spread", "total", "winner"]  # over means the home side for the spread and the winner
LOPSIDED = ["passing_tds", "passing_interceptions", "def_sacks"]  # their lines sit at 0.5 or 1.5, so the prices do the work
COLUMNS = ["bet_type", "event_id", "book_id", "action_network_player_id", "period", "side", "value", "odds", "join_name", "player_id", "season", "week", "last_updated"]
KEY = ["season", "week", "event_id", "action_network_player_id", "stat"]


def total(row, stat):
    """A stat, or the sum of its parts, from anything with named values. None when a part is missing."""
    got = [(row.get(k), n) for k, n in PARTS.get(stat, {stat: 1}).items()]
    return None if any(v is None for v, _ in got) else sum(v * n for v, n in got)


def load(season, refresh=False):
    f = data.DATA / f"player_props_{season}.parquet"
    data._get(f"{SOURCE}/{season}.parquet", f, refresh)
    return pd.read_parquet(f, columns=COLUMNS, filters=[("period", "==", "event"), ("side", "in", ["over", "under"])])


def payout(american):
    """What one unit returns, stake included."""
    return (1 + american / 100).where(american > 0, 1 + 100 / american.abs())


def pair(d, book=CONSENSUS):
    """Over and under side by side at one book's number, with the middle of the three books' numbers to check it against."""
    d = d[d.bet_type.isin(STATS)].assign(stat=lambda x: x.bet_type.map(STATS)).astype({"value": float, "odds": float})
    d = d.sort_values("last_updated", kind="stable").drop_duplicates(KEY + ["book_id", "side"], keep="last")
    books = d[d.book_id.isin(BOOKS) & d.side.eq("over")].groupby(KEY).value.median().rename("books").reset_index()
    d = d[d.book_id == book]
    o = d[d.side == "over"][KEY + ["value", "odds", "join_name", "player_id", "last_updated"]].rename(columns={"value": "line", "odds": "over", "last_updated": "updated"})
    u = d[d.side == "under"][KEY + ["value", "odds"]].rename(columns={"value": "line", "odds": "under"})
    return priced(o.merge(u, on=KEY + ["line"]).merge(books, on=KEY, how="left"))


def priced(x):
    """Adds the over's chance with the books' cut taken out, and `base`, the number ours is held against."""
    a, b = 1 / payout(x.over), 1 / payout(x.under)
    return x.assign(hold=a + b - 1, chance=a / (a + b), base=x.line)


def game_lines(g):
    """The schedule's spread, total and winner prices in the same shape as the props. The winner is a yes or no, so ours is held against its chance."""
    k = g[["season", "week", "game_id"]]
    x = pd.concat([k.assign(stat="spread", line=g.spread_line, over=g.home_spread_odds, under=g.away_spread_odds),
                   k.assign(stat="total", line=g.total_line, over=g.over_odds, under=g.under_odds),
                   k.assign(stat="winner", line=.5, over=g.home_moneyline, under=g.away_moneyline)], ignore_index=True)
    x = priced(x.dropna(subset=["line", "over", "under"]).astype({"line": float, "over": float, "under": float}))
    return x.assign(base=x.base.mask(x.stat.eq("winner"), x.chance))


def game_numbers(home, away, home_win):
    """Ours, or the result, for each game stat. The winner counts 1 for home."""
    return dict(spread=home - away, total=home + away, winner=home_win)


def usable(x):
    """Prices a line set before kickoff would have. The files hold some taken during or after games, which show up as lopsided or far from the books."""
    even = np.where(x.stat.isin(LOPSIDED), x.chance.between(.2, .8), x.chance.between(.35, .65))
    near = x.books.isna() | ((x.line - x.books).abs() <= np.maximum(1, .15 * x.line))
    return even & x.hold.between(0, .12) & near


def short(name):
    """'Amon-Ra St. Brown' -> 'a.st brown', the way odds-data writes names."""
    n = name.lower().translate(str.maketrans("", "", ".'’-")).split()
    n = n[:-1] if len(n) > 2 and n[-1] in ("jr", "sr", "ii", "iii", "iv", "v") else n
    return f"{n[0][0]}.{' '.join(n[1:])}"


def match(x, games, roster):
    """Tie each line to a game and a player. The event's game is the one most of its players are in; a player without an id is looked up by name there."""
    r = roster[["season", "week", "team", "player_id", "full_name"]].dropna().drop_duplicates(["season", "week", "player_id"])
    side = pd.concat([games[["season", "week", "game_id", c]].rename(columns={c: "team"}) for c in ("home_team", "away_team")])
    r = r.merge(side, on=["season", "week", "team"]).assign(name=lambda d: d.full_name.map(short))
    e = ["season", "week", "event_id"]
    seen = x.drop_duplicates(e + ["player_id"]).merge(r, on=["season", "week", "player_id"])
    votes = seen.groupby(e + ["game_id"]).size().rename("n").reset_index()
    votes = votes[votes.n.eq(votes.groupby(e).n.transform("max"))].drop_duplicates(e, keep=False)  # a tie says nothing, so that event is left out
    x = x.merge(votes[e + ["game_id"]], on=e)
    by_name = r.drop_duplicates(["game_id", "name"], keep=False).set_index(["game_id", "name"]).player_id
    names = x.join_name.str.replace("-", "").str.replace("'", "")
    found = pd.Series(by_name.reindex(pd.MultiIndex.from_arrays([x.game_id, names])).to_numpy(), x.index)
    x = x.assign(player_id=x.player_id.fillna(found)).merge(r[["game_id", "player_id", "team"]], on=["game_id", "player_id"])  # drops a namesake from another game
    return x.drop_duplicates(["game_id", "player_id", "stat"], keep=False)
