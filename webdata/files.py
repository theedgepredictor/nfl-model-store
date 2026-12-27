"""Put the week, the 32 teams and the metric list together, check them, and only then write them."""
import json
import os
from collections import Counter

import pandas as pd

from matchup import data
from matchup.context import TEAMS
from matchup.project import SHOW, keep_started

from . import metrics
from .tables import RESERVE

EMPTY = dict(own_points=None, points=None, own_win=None, win=None, stats={}, why={}, players={})
SKILLS = {"changeofdirection": "Change of direction", "playrecognition": "Play recognition", "throwpower": "Throw power", "throwaccuracyshort": "Throw accuracy short",
          "throwaccuracymid": "Throw accuracy mid", "throwaccuracydeep": "Throw accuracy deep", "playaction": "Play action", "throwonrun": "Throw on the run",
          "ballcarriervision": "Ball carrier vision", "stiffarm": "Stiff arm", "spinmove": "Spin move", "jukemove": "Juke move", "shortrouterunning": "Short route running",
          "midrouterunning": "Medium route running", "deeprouterunning": "Deep route running", "spectacularcatch": "Spectacular catch", "catchintraffic": "Catch in traffic",
          "runblocking": "Run blocking", "passblocking": "Pass blocking", "impactblocking": "Impact blocking", "mancoverage": "Man coverage", "zonecoverage": "Zone coverage",
          "hitpower": "Hit power", "kickaccuracy": "Kick accuracy", "kickpower": "Kick power",
          **{k: k.capitalize() for k in ("agility", "acceleration", "speed", "stamina", "strength", "toughness", "injury", "awareness", "jumping", "trucking", "carrying", "catching",
                                         "release", "tackle", "press", "pursuit", "return")}}


class CheckFailed(Exception):
    pass


def _load(text):
    return json.loads(text, parse_constant=lambda _: None)  # NaN is not JSON; it means missing


def _num(v, digits=1):
    return None if v is None or pd.isna(v) else round(float(v), digits)


def before_kickoff(game):
    """Was this prediction made before the game began? `kickoff` is US Eastern without a zone."""
    return pd.Timestamp(game["made"]).tz_convert("America/New_York").tz_localize(None) < pd.Timestamp(game["kickoff"])


def save_predictions(fresh, old, games, now):
    """This week's predictions, where a game that kicked off keeps the one saved before. The schedule says when that is, even if the game was moved."""
    kick = games.set_index("game_id").kickoff
    move = lambda g: {**g, "kickoff": kick[g["id"]].isoformat() if g["id"] in kick.index else g["kickoff"]}
    fresh = [move(g) for g in fresh]
    return keep_started(fresh, {**old, "games": [move(g) for g in old["games"]]}, now) if old else fresh


def week_games(saved, fresh, games, now):
    """The week's games for the site: status, score, and no prediction where none was saved before kickoff."""
    g, out = games.set_index("game_id"), []
    for keep, new in zip(saved, fresh):
        s = g.loc[keep["id"]]
        done, begun = pd.notna(s.home_score) and pd.notna(s.away_score), s.kickoff <= now
        if not before_kickoff(keep):
            keep = {**new, "made": None, "faces": [], "home": {**new["home"], **EMPTY}, "away": {**new["away"], **EMPTY}}
        out.append({**keep, "kickoff": s.kickoff.isoformat(), "started": bool(done or begun), "status": "final" if done else "in_progress" if begun else "upcoming",
                    "score": dict(home=int(s.home_score), away=int(s.away_score)) if done else None})
    return out


def played(t, week):
    """One row per player and game he was on the field for, with his stats. A game he missed has no row."""
    s = t.stats.drop_duplicates(["player_id", "game_id"])
    team = s.groupby(["game_id", "team"])  # nflverse has no share of rushes: both shares are of the team's own total
    s = s.assign(tgt_share=s.targets / team.targets.transform("sum"), car_share=s.carries / team.carries.transform("sum"))
    s = s.assign(tackles=s[["def_tackles_solo", "def_tackles_with_assist", "def_tackle_assists"]].sum(axis=1))
    keys = pd.concat([s[["player_id", "game_id", "team"]], t.snaps[["player_id", "game_id", "team"]]]).drop_duplicates(["player_id", "game_id"])
    cols = list(dict.fromkeys(k for v in SHOW.values() for k in v))
    d = keys.merge(t.games[["game_id", "week", "kickoff", "home_team", "away_team"]], on="game_id").merge(s[["player_id", "game_id"] + cols], on=["player_id", "game_id"], how="left")
    d["opp"] = d.away_team.where(d.team == d.home_team, d.home_team)
    return d[d.week <= week].fillna({c: 0 for c in cols}).rename(columns={"player_id": "id"}).sort_values("kickoff", kind="stable")


def _results(t, team, week):
    rows = []
    for g in t.games[((t.games.home_team == team) | (t.games.away_team == team)) & t.games.home_score.notna() & (t.games.week <= week)].itertuples():
        home = g.home_team == team
        us, them = (int(g.home_score), int(g.away_score))[:: 1 if home else -1]
        rows.append(dict(week=int(g.week), opp=g.away_team if home else g.home_team, home=home, points_for=us, points_against=them,
                         result="W" if us > them else "L" if us < them else "T", playoff=bool(g.playoff)))
    return rows


def _coach(t, team, week):
    g = t.games[(t.games.home_team == team) | (t.games.away_team == team)]
    g = g[g.week <= week] if (g.week <= week).any() else g
    if g.empty:
        return None
    last = g.iloc[-1]
    return last.home_coach if last.home_team == team else last.away_coach


def _person(t, r, status):
    return dict(id=r.player_id, name=t.names.get(r.player_id, getattr(r, "full_name", None)), pos=r.pos, status=status, rating=_num(t.rating.get(r.player_id), 0))


def _reserve(t, team):
    r = t.roster[(t.roster.team == team) & t.roster.status.isin(RESERVE)]
    rows = [_person(t, p, "Injured reserve" if p.status_description_abbr in ("R01", "R48") else "Reserve list") for p in r.itertuples()]
    return sorted(rows, key=lambda p: -(p["rating"] or 0))


def _injuries(t, team, inactives):
    """Everyone with a game status on the injury report, and the inactive list when the projections used it. Reserve players have their own list."""
    r = t.roster[(t.roster.team == team) & ~t.roster.status.isin(RESERVE)]
    r = r.merge(t.injuries[["player_id", "team", "report_status", "report_primary_injury"]].drop_duplicates(["player_id", "team"]), on=["player_id", "team"], how="left")
    if inactives:
        r["report_status"] = r.report_status.mask(r.status == "INA", "Inactive")
    r = r[r.report_status.notna()]
    rows = [dict(_person(t, p, p.report_status), why=p.report_primary_injury if isinstance(p.report_primary_injury, str) else "") for p in r.itertuples()]
    return sorted(rows, key=lambda p: -(p["rating"] or 0))


def _madden(t):
    if t.madden is None:
        return {}
    out = {}
    for r in t.madden.dropna(subset=["player_id"]).drop_duplicates("player_id").to_dict("records"):
        guess, source = r.get("estimated_skills"), r.get("rating_source")
        # older files do not mark estimates: there they are the fractions, as matchup.data reads them
        estimated = source != "madden" if isinstance(source, str) else bool(r["overallrating"] % 1)
        out[r["player_id"]] = dict(rating=_num(r["overallrating"], 0), estimated=estimated, skills={n: _num(r.get(k), 0) for k, n in SKILLS.items()},
                                   estimated_skills=[SKILLS[k] for k in guess.split(",") if k in SKILLS] if isinstance(guess, str) else [])
    return out


def _player(p, projected, listed, t, history, form, madden):
    stats = SHOW.get(p["pos"], [])
    h = history.get(p["id"])
    n = 0 if h is None else len(h)
    line = lambda r: {k: _num(getattr(r, k), 2) for k in stats}
    return dict({k: p.get(k) for k in metrics.BASE}, snap=p["snap"] if projected else None, madden=madden.get(p["id"]),
                starter=None if p["pos"] != "QB" else "listed" if p["id"] == listed else "predicted",
                projection={k: v for k, v in p.items() if k not in metrics.BASE} if projected else {},
                season=dict(games=n, averages={k: _num(h[k].mean(), 3) for k in stats} if n else {}),
                last3=[dict(week=int(r.week), opp=r.opp, stats=line(r)) for r in h.tail(3).itertuples()] if n else [],
                form={k: v for k, v in form.get(p["id"], {}).items() if p["pos"] in metrics.POSITIONS[k]})


def team_files(games, fresh, t, season, week, made, inactives=False):
    hist = played(t, week)
    form, madden = metrics.recent(hist, t.form), _madden(t)
    history = dict(list(hist.groupby("id")))
    done = t.games[t.games.home_score.notna() & (t.games.week <= week)]
    line = metrics.recent(pd.concat([done[["game_id", c]].rename(columns={c: "id"}) for c in ("home_team", "away_team")]).sort_index(kind="stable"), t.form, team=True)
    qb = {(g.game_id, c): i for g in t.games.itertuples() for c, i in ((g.home_team, g.home_qb_id), (g.away_team, g.away_qb_id))}
    empty = {k: None for k in metrics.POSITIONS if metrics.POSITIONS[k] == ["TEAM"]}
    out = {}
    for code in TEAMS:
        mine = next(((g, new, s, o) for g, new in zip(games, fresh) for s, o in (("home", "away"), ("away", "home")) if g[s]["code"] == code), None)
        reserve, results, squad, following = _reserve(t, code), _results(t, code, week), [], None
        if mine:
            g, new, side, other = mine
            off = {p["id"] for p in reserve}
            following = dict(game_id=g["id"], week=week, opp=g[other]["code"], home=side == "home", kickoff=g["kickoff"])
            # Without a saved prediction the expected players are still shown, but nothing is projected for them
            squad = [_player(p, g["made"] is not None, qb.get((g["id"], code)), t, history, form, madden)
                     for rows in (g if g["made"] else new)[side]["players"].values() for p in rows if p["id"] not in off]
        club, regular = t.club.loc[code], Counter(r["result"] for r in results if not r["playoff"])
        model = {name: _num(t.efficiency[col].get(code), 3) if col in t.efficiency else None for col, (name, *_) in metrics.EFFICIENCY.items()}
        out[code] = dict(code=code, name=club.team_name, nick=club.team_nick, color=club.team_color, color2=club.team_color2,
                         coach=g[side]["coach"] if mine else _coach(t, code, week), season=season, week=week, made=made,
                         record=dict(w=regular["W"], l=regular["L"], t=regular["T"]), results=results, next=following,
                         units=g[side]["units"] if mine else t.units.get(code, {}), form={**empty, **model, **line.get(code, {})},
                         players=squad, injuries=_injuries(t, code, inactives), reserve=reserve)
    return out


def check(week, teams_, listed):
    """Every reason these files should not go out."""
    bad, kind = [], {m["key"]: m["kind"] for m in listed}
    if sorted(teams_) != sorted(TEAMS):
        bad.append(f"{len(teams_)} team files instead of 32")
    if len(kind) != len(listed):
        bad.append("a metric is listed twice")
    status = {g["id"]: g["status"] for g in week["games"]}

    def kinds(where, keys, want):
        bad.extend(f"{where}: {k} is listed as {kind.get(k)}, not {want}" for k in keys if kind.get(k) != want)
    for g in week["games"]:
        kinds(g["id"], list(g["weather"]) + ["spread_home", "total"], "context")
        for s in ("home", "away"):
            kinds(g["id"], g[s]["situation"], "context")
            kinds(g["id"], [k for k in g[s]["stats"]] + [k for rows in g[s]["players"].values() for p in rows for k in p if k not in metrics.BASE + metrics.SPREAD], "projected")
            if g["made"] and None in (g[s]["own_points"], g[s]["own_win"]):
                bad.append(f"{g['id']}: no projected score for {g[s]['code']}")
    for code, f in teams_.items():
        ids = [p["id"] for p in f["players"]]
        both = set(ids) & {p["id"] for p in f["reserve"]}
        if both:
            bad.append(f"{code}: expected and on reserve: {sorted(both)}")
        if len(set(ids)) != len(ids) or not all(ids):
            bad.append(f"{code}: a player is missing his id or is there twice")
        if f["next"] and status[f["next"]["game_id"]] == "upcoming":
            q = [p for p in f["players"] if p["pos"] == "QB"]
            if len(q) != 1:
                bad.append(f"{code}: {len(q)} quarterbacks for {f['next']['game_id']}")
        kinds(code, f["form"], "form")
        for p in f["players"]:
            kinds(f"{code} {p['id']}", p["form"], "form")
            kinds(f"{code} {p['id']}", [k for k in p["projection"] if k not in metrics.SPREAD] + list(p["season"]["averages"]) + [k for r in p["last3"] for k in r["stats"]], "projected")
    if bad:
        raise CheckFailed("nothing was written:\n" + "\n".join(bad))


def publish(fresh, t, season, week, store, out, now=None, inactives=False):
    """Build everything from this run's projections, check it, then replace the saved predictions and the site's files.

    `store` is the saved week that `matchup.project` writes; `out` is the site's data folder.
    """
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None) if now is None else now
    made = pd.Timestamp.now(tz="UTC").isoformat()
    old = _load(store.read_text("utf8")) if store.exists() else None
    if old and (old["season"], old["week"]) != (season, week):
        raise CheckFailed(f"{store} holds {old['season']} week {old['week']}")
    fresh = _load(json.dumps(fresh, default=str))
    saved = save_predictions(fresh, old, t.games, now)
    # a game moved earlier can leave a prediction made after it began: never score that one
    saved = [g if before_kickoff(g) else {**g, "started": True} for g in saved]
    site = dict(season=season, week=week, made=made, games=week_games(saved, fresh, t.games, now))
    clubs = team_files(site["games"], fresh, t, season, week, made, inactives)
    listed = metrics.listing(site)
    check(site, clubs, listed)
    files = {store: dict(season=season, week=week, made=made, games=saved), out / "week.json": site, out / "metrics.json": listed,
             **{out / "teams" / f"{c}.json": f for c, f in clubs.items()}}
    text = {p: json.dumps(f, ensure_ascii=False, allow_nan=False) for p, f in files.items()}
    part = f".{os.getpid()}.part"  # two runs at once must not write into each other's staged files
    for p, s in text.items():
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(part).write_text(s, "utf8")
    # shortcut: files are swapped one by one, so a crash right here leaves a mix until the next run; swap folders if that ever matters
    for p in text:
        p.with_suffix(part).replace(p)
