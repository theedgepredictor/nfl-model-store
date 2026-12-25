"""What surrounds a game: Elo, importance, travel, weather, coaching and news tone.

Every column is built only from games played before the one it describes.
"""
import re
import urllib.error
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import data

DIVISIONS = {
    "AFC East": "BUF MIA NE NYJ", "AFC North": "BAL CIN CLE PIT", "AFC South": "HOU IND JAX TEN", "AFC West": "DEN KC LAC LV",
    "NFC East": "DAL NYG PHI WAS", "NFC North": "CHI DET GB MIN", "NFC South": "ATL CAR NO TB", "NFC West": "ARI LA SEA SF",
}
DIV = {t: d for d, ts in DIVISIONS.items() for t in ts.split()}
TEAMS = sorted(DIV)

ELO_HOME, ELO_K, ELO_KEEP = 40, 20, 2 / 3


# ---------------------------------------------------------------- Elo
def elo(g):
    """Pre-game Elo for both sides, with margin of victory; a third of the gap to 1500 is lost each summer."""
    r = dict.fromkeys(TEAMS, 1500.0)
    season, rows = None, []
    for x in g.itertuples():
        if x.season != season:
            if season is not None:
                r = {t: 1500 + (v - 1500) * ELO_KEEP for t, v in r.items()}
            season = x.season
        h, a = r[x.home_team], r[x.away_team]
        diff = h - a + (0 if x.neutral else ELO_HOME)
        rows.append((x.game_id, h, a))
        if pd.notna(x.result):
            p = 1 / (1 + 10 ** (-diff / 400))
            won = 1.0 if x.result > 0 else 0.5 if x.result == 0 else 0.0
            lead = diff if x.result > 0 else -diff
            step = ELO_K * np.log(abs(x.result) + 1) * 2.2 / (lead * .001 + 2.2) * (won - p)
            r[x.home_team], r[x.away_team] = h + step, a - step
    return pd.DataFrame(rows, columns=["game_id", "elo_home", "elo_away"])


# ---------------------------------------------------------------- importance
def importance(g, e, sims=2000, seed=7):
    """How much one result moves a team's playoff and first-seed chances.

    Plays out the rest of each season from the Elo known that week. Ties are split by conference wins, then
    at random: shortcut: not the league's full tiebreak list, replace if late-season odds need to be exact.
    """
    rng = np.random.default_rng(seed)
    g = g.merge(e, on="game_id")
    ix = {t: i for i, t in enumerate(TEAMS)}
    conf = np.array([DIV[t][:3] == "AFC" for t in TEAMS])
    div = np.array([sorted(DIVISIONS).index(DIV[t]) for t in TEAMS])
    rows = []
    for season, s in g[g.playoff == 0].groupby("season"):
        spots = 7 if season >= 2020 else 6
        h, a = s.home_team.map(ix).to_numpy(), s.away_team.map(ix).to_numpy()
        same = conf[h] == conf[a]
        res, week = s.result.to_numpy(float), s.week.to_numpy()
        for w in np.unique(week):
            now = week >= w
            # Elo as of this week: each team's rating before its next game
            r = np.full(32, 1500.0)
            for i in np.flatnonzero(now)[::-1]:
                r[h[i]], r[a[i]] = s.elo_home.iat[i], s.elo_away.iat[i]
            # shortcut: later games in a played season hold later Elo, but the loop above ends on this week's, so only this week's is used
            p = 1 / (1 + 10 ** (-(r[h] - r[a] + ELO_HOME) / 400))
            hw = np.where(now[:, None], rng.random((len(s), sims)) < p[:, None],
                          (np.where(np.isnan(res), 0, np.sign(res))[:, None] + 1) / 2).astype(np.float32)
            wins, cwins = np.zeros((32, sims), np.float32), np.zeros((32, sims), np.float32)
            np.add.at(wins, h, hw); np.add.at(wins, a, 1 - hw)
            np.add.at(cwins, h[same], hw[same]); np.add.at(cwins, a[same], 1 - hw[same])
            score = wins + cwins * .01 + rng.random(wins.shape) * .005
            champ = np.zeros_like(score, bool)
            for d in range(8):
                m = np.flatnonzero(div == d)
                champ[m[score[m].argmax(0)], np.arange(sims)] = True
            seedscore = score + champ * 100
            made, first = np.zeros_like(champ), np.zeros_like(champ)
            for c in (True, False):
                m = np.flatnonzero(conf == c)
                rank = (-seedscore[m]).argsort(0).argsort(0)
                made[m], first[m] = rank < spots, rank == 0
            for i in np.flatnonzero(week == w):
                for t, won in ((h[i], hw[i] == 1), (a[i], hw[i] == 0)):
                    n = max(won.sum(), 1), max((~won).sum(), 1)
                    rows.append((s.game_id.iat[i], TEAMS[t], made[t].mean(),
                                 (made[t] & won).sum() / n[0] - (made[t] & ~won).sum() / n[1],
                                 (first[t] & won).sum() / n[0] - (first[t] & ~won).sum() / n[1]))
    reg = pd.DataFrame(rows, columns=["game_id", "team", "playoff_odds", "imp_playoff", "imp_first"])
    po = g[g.playoff == 1]
    post = pd.concat([pd.DataFrame({"game_id": po.game_id, "team": po[c], "playoff_odds": 1., "imp_playoff": 1., "imp_first": 0.})
                      for c in ("home_team", "away_team")])
    return pd.concat([reg, post], ignore_index=True)


# ---------------------------------------------------------------- travel
def _miles(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 3959 * 2 * np.arcsin(np.sqrt(h))


def travel(tg):
    """Miles from each team's own stadium that season, clock hours crossed (east is positive) and altitude."""
    st = pd.read_csv(data.HERE / "stadiums.csv").set_index("stadium_id")
    missing = set(tg.stadium_id) - set(st.index)
    if missing:
        raise ValueError(f"add coordinates to stadiums.csv for {sorted(missing)}")
    base = tg[tg.home == 1].groupby(["season", "team"]).stadium_id.agg(lambda s: s.mode().iat[0]).rename("base")
    t = tg[["game_id", "season", "team", "stadium_id"]].join(base, on=["season", "team"])
    here, home = st.loc[t.stadium_id].reset_index(), st.loc[t.base].reset_index()
    return pd.DataFrame({
        "game_id": t.game_id.values, "team": t.team.values,
        "miles": _miles(home.lat, home.lon, here.lat, here.lon),
        "tz_shift": (((here.lon - home.lon) / 15 + 12) % 24 - 12).round(),
        "alt_gain": (here.alt_ft - home.alt_ft).clip(lower=0) / 1000,
    })


# ---------------------------------------------------------------- weather
WET = re.compile(r"rain|shower|drizzle|storm|wet|sleet", re.I)
DRY = re.compile(r"(?:no|0%|zero)\s*(?:chance of )?(?:rain|precip)", re.I)
SNOW = re.compile(r"snow|flurr", re.I)


def weather(g):
    """Game-time weather from the league's own reports; forecasts for games not yet played.

    Past games use what was measured at kickoff, which is a little better than the forecast a real pick would have had.
    """
    frames = [data.read(f"play_by_play_{y}", ["game_id", "weather"]).drop_duplicates("game_id")
              for y in g.season.unique() if (data.DATA / f"play_by_play_{y}.parquet").exists()]
    t = g[["game_id", "season", "roof", "stadium_id", "kickoff", "result", "temp", "wind"]].merge(
        pd.concat(frames), on="game_id", how="left")
    # A retractable roof is announced late: until then assume what that stadium usually does
    shut = t.roof.isin(["dome", "closed"]).groupby(t.stadium_id).transform("mean") > .5
    t["roof"] = t.roof.where(t.roof.notna(), shut.map({True: "closed", False: "outdoors"}))
    txt = t.weather.fillna("")
    t["temp"] = t.temp.fillna(pd.to_numeric(txt.str.extract(r"Temp:\s*(-?\d+)")[0]))
    t["wind"] = t.wind.fillna(pd.to_numeric(txt.str.extract(r"Wind:\D*(\d+)")[0]))
    head = txt.str.split("Temp:").str[0]
    t["rain"] = (head.str.contains(WET) & ~head.str.contains(DRY)).astype(int)
    t["snow"] = head.str.contains(SNOW).astype(int)
    todo = t.index[t.result.isna() & ~t.roof.isin(["dome", "closed"]) & (t.kickoff < pd.Timestamp.now() + pd.Timedelta(days=14))]
    st = pd.read_csv(data.HERE / "stadiums.csv").set_index("stadium_id")

    def forecast(i):
        x, s = t.loc[i], st.loc[t.at[i, "stadium_id"]]
        day = x.kickoff.date()
        try:
            h = data._meteo("api.open-meteo.com/v1/forecast", s.lat, s.lon, day, day + pd.Timedelta(days=1))
        except urllib.error.URLError as e:
            print(f"no forecast for {x.game_id} ({e}), so it assumes an ordinary day")
            return None
        return h[h.hour.between(x.kickoff.floor("h"), x.kickoff + pd.Timedelta(hours=3))]

    with ThreadPoolExecutor(8) as ex:
        for i, h in zip(todo, ex.map(forecast, todo)):
            if h is None:
                continue
            wet, cold = h.precip.sum() > .5, h.temp.mean() < 33
            t.loc[i, ["temp", "wind", "rain", "snow"]] = h.temp.mean(), h.wind.mean(), int(wet and not cold), int(wet and cold)
    t["indoor"] = t.roof.isin(["dome", "closed"]).astype(int)
    # Indoors nothing blows
    t.loc[t.indoor == 1, ["temp", "wind", "rain", "snow"]] = [70, 0, 0, 0]
    t["temp"], t["wind"] = t.temp.fillna(60), t.wind.fillna(t.wind[t.indoor == 0].median())
    t["cold"], t["windy"] = (40 - t.temp).clip(lower=0), (t.wind - 10).clip(lower=0)
    return t[["game_id", "indoor", "temp", "wind", "rain", "snow", "cold", "windy"]]


# ---------------------------------------------------------------- coaching
def coaching(tg, pbp):
    """Each head coach's habits before this game: pass lean, tempo, fourth-down nerve, and games in charge.

    Follows the coach, not the team, and is pulled toward the league when the coach has few games.
    """
    t = tg[["game_id", "season", "kickoff", "team", "coach"]].merge(pbp, on=["game_id", "team"], how="left").sort_values("kickoff")
    last = t.groupby("season")[["proe", "sec_per_play"]].mean().shift(1).bfill()
    last["go"] = (t.groupby("season").go_y.sum() / t.groupby("season").go_n.sum()).shift(1).bfill()
    out = t[["game_id", "team"]].copy()
    k = 8  # games of league-average habit added to every coach
    by = t.groupby("coach")

    def ew(col):
        v = by[col].transform(lambda s: s.shift().ewm(halflife=16, ignore_na=True).mean())
        n = by[col].transform(lambda s: s.shift().notna().cumsum())
        return v, n
    for col, name in (("proe", "coach_pass_lean"), ("sec_per_play", "coach_tempo")):
        v, n = ew(col)
        base = t.season.map(last[col])
        n = n.clip(upper=32)
        out[name] = (v.fillna(base) * n + base * k) / (n + k) - base
    # fourth downs are counted against the league's rate that was normal a year earlier
    exp = t.go_n * t.season.map(last.go)
    over = by.apply(lambda d: pd.DataFrame({"y": (d.go_y - exp.loc[d.index]).shift().ewm(halflife=16, ignore_na=True).mean(),
                                            "n": d.go_n.shift().ewm(halflife=16, ignore_na=True).mean()}), include_groups=False)
    over = over.reset_index(level=0, drop=True).reindex(t.index)
    out["coach_go"] = (over.y / (over.n + 2)).fillna(0)
    first = (t.coach != t.groupby("team").coach.shift()).astype(int)
    stint = first.groupby(t.team).cumsum()
    out["coach_games"] = t.groupby([t.team, stint]).cumcount().clip(upper=48)
    return out.reset_index(drop=True)


# ---------------------------------------------------------------- news tone
def news(tg):
    """Seven-day news tone per team, against that team's own last six months. Empty if not downloaded."""
    folder = data.DATA / "gdelt"
    rows = []
    for t in TEAMS:
        try:
            d = pd.read_csv(folder / f"{t}_timelinetone.csv", parse_dates=["Date"]).groupby("Date").Value.first()
        except FileNotFoundError:
            continue
        d = d.replace(0, np.nan).asfreq("D")  # exactly 0 means no articles that day
        week = d.rolling(7, min_periods=3).mean()
        base, sd = d.rolling(180, min_periods=60).mean().shift(7), d.rolling(7).mean().rolling(180, min_periods=60).std().shift(7)
        z = ((week - base) / sd).clip(-4, 4).shift(1, freq="D")  # up to the day before the game
        rows.append(z.rename("news_tone").reset_index().assign(team=t))
    if not rows:
        return None
    n = pd.concat(rows)
    out = tg[["game_id", "team"]].assign(Date=tg.kickoff.dt.normalize().astype(n.Date.dtype)).sort_values("Date")
    out = pd.merge_asof(out, n.dropna().sort_values("Date"), on="Date", by="team", tolerance=pd.Timedelta(days=7))
    return out[["game_id", "team", "news_tone"]]
