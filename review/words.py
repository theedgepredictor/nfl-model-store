"""Turn a sorted miss into plain sentences. Every sentence states something measured; when the data gives no reason, the text says so."""
import pandas as pd

QUIET = {"variance", "yards per try"}


def pts(v):
    v = abs(v)
    return "1 point" if round(v) == 1 else "under a point" if v < .5 else f"{v:.0f} points"


def times(k):
    return {0: "0 times", 1: "once", 2: "twice"}.get(int(k), f"{k:.0f} times")


def _list(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _who(who, kinds, team=None, qb=None, most=3):
    """Names in the lineup table, worst losses first. `qb` keeps only quarterbacks or only the rest."""
    x = [w for w in who if w["kind"] in kinds and (team is None or w["team"] == team) and (qb is None or (w["pos"] == "QB") == qb) and w["pos"] != "K"]
    out = [f"{w['name']} ({w['team']} {w['pos']}{', quarter ' + str(int(w['quarter'])) if w['quarter'] and w['quarter'] <= 4 and w['kind'] == 'left' else ''})" for w in x[:most]]
    return _list(out + ([f"{len(x) - most} more"] if len(x) > most else [])) if x else ""


def evidence(cause, r, who):
    h, a = r.team, r.opp
    swing = lambda p: f"Worth {pts(r[p])} to {h if r[p] > 0 else a}, where we expected " + (f"about {pts(r['exp_' + p])} to {h if r['exp_' + p] > 0 else a}." if round(abs(r["exp_" + p])) else "about even.")
    if cause == "turnovers":
        return f"{h} lost the ball {times(r.home_lost)}, {a} {times(r.away_lost)}. " + swing("turnovers")
    if cause in ("kicks", "late_downs"):
        return swing(cause)
    if cause == "qb_left":
        return f"{'Hurt' if _who(who, ('left',), qb=True) else 'Probably hurt'} during the game: {_who(who, ('left', 'left_likely'), qb=True)}. The points are what such a loss has cost on average, not measured in this game."
    if cause == "injuries":
        return f"Hurt, or probably hurt, during the game: {_who(who, ('left', 'left_likely'), qb=False)}. The points are the average cost of the snaps lost."
    if cause == "wrong_starter":
        return f"We projected {_who(who, ('scratch',), qb=True)}, and someone else started."
    if cause == "scratches":
        return f"Expected but never played: {_who(who, ('scratch',), qb=False)}. The points are the average cost of the snaps lost."
    if cause == "line_knew":
        fav = lambda m: f"{h if m > 0 else a} by {abs(m):.1f}"
        return f"The line had {fav(r.spread)}, we had {fav(r.proj)}. The line missed by {abs(r.margin - r.spread):.0f}, we missed by {abs(r.margin - r.proj):.0f}."
    if cause == "outplayed":
        v = r.early_pass + r.early_run
        return f"First and second downs were worth {pts(v)} to {h if v > 0 else a}, mostly {'passing' if abs(r.early_pass - r.exp_early_pass) >= abs(r.early_run - r.exp_early_run) else 'running'}."
    raise ValueError(cause)


def _stat(v, s):
    t = s.replace("_", " ").replace("fg made", "field goals")
    return f"{v:.0f} {t[:-1] if abs(round(v)) == 1 else t}"


def _flow(r):
    """How the score ran."""
    h, a, win = r.team, r.opp, r.team if r.margin > 0 else r.opp
    s = 1 if r.margin > 0 else -1
    half, late = (0 if pd.isna(r.half) else r.half) * s, (0 if pd.isna(r.after3) else r.after3) * s
    if r.margin == 0:
        return f"{h} and {a} tied {r.points:.0f}-{r.opp_points:.0f}{' in overtime' if r.overtime else ''}."
    score = f"{win} won {max(r.points, r.opp_points):.0f}-{min(r.points, r.opp_points):.0f}"
    if r.overtime:
        return f"{score} in overtime."
    if late < 0:
        return f"{score} after trailing by {-late:.0f} going into the fourth quarter."
    if half < 0:
        return f"{score} after trailing by {-half:.0f} at halftime."
    if half >= 14:
        return f"{score} and led by {half:.0f} at halftime."
    if late <= 3:
        return f"{score}. It was {'level' if late == 0 else f'a {late:.0f}-point game'} going into the fourth quarter."
    return f"{score}. It was level at halftime, and {win} led by {late:.0f} after three quarters." if half == 0 else f"{score}, leading by {half:.0f} at halftime and {late:.0f} after three quarters."


def writeup(g, r, total):
    h, a, miss, v = r.team, r.opp, g["miss"], g["verdict"]
    fav = lambda m: f"{h if m > 0 else a} by {abs(m):.1f}"
    out = [f"{_flow(r)} The play that swung it most was {r.big}, for {r.big_for}."]
    better = h if miss["margin"] > 0 else a
    call = "a tie, so no winner to score" if miss["winner_right"] is None else "the right winner" if miss["winner_right"] else "the wrong winner"
    said = f"We had {fav(r.proj)}: {call}, and the margin came out {pts(miss['margin'])} better for {better}."
    if miss["margin_in_range"]:
        said += f" That is inside our range of {r.margin_reach:.0f} points either way, so it is ordinary variance and not a mistake to explain."
    else:
        said += f" That is outside our range of {r.margin_reach:.0f} points either way, which has happened in about 1 game in 5."
    out.append(said)
    top = next((c for c in g["causes"] if c["cause"] == v["cause"]), None)
    if not miss["margin_in_range"]:
        if v["cause"] == "outplayed":
            out.append(f"No single event explains it. {top['evidence'] + ' ' if top else ''}We have not found what we missed, so it goes on the list to look for new measures in.")
        else:
            how = {"high": "That swing is most of the miss.", "medium": "That swing is part of the miss.", "low": "This is a possible reason, not a proven one."}[v["sure"]]
            if v["cause"] in ("qb_left", "wrong_starter"):
                how = f"A change like this has cost about {pts(top['points'])} on average, out of the {abs(miss['margin']):.0f} we missed by."
            out.append(f"{'Clearest event' if v['cause'] in ('qb_left', 'wrong_starter') else 'The clearest part we can name'}: {v['label'].lower()}. {top['evidence']} {how}")
    rest = [c for c in g["causes"] if c is not top and c["points"] >= 3 and c["cause"] != "outplayed" or (c["cause"] in ("qb_left", "wrong_starter") and c is not top)][:3]
    if rest:
        out.append(("Also in play: " if not miss["margin_in_range"] else "What moved the score, for the record: ") + " ".join(f"{c['label']} (helped {c['helped']}). {c['evidence']}" for c in rest))
    if not miss["total_in_range"]:
        k = max(total, key=lambda x: total[x] * (1 if miss["total"] > 0 else -1))
        why = {"overtime": "overtime added points", "returns": "defenses and special teams scored more touchdowns than usual" if miss["total"] > 0 else "no return touchdowns came",
               "pace": f"the teams ran {r.plays:.0f} plays against {r.proj_plays:.0f} projected", "rate": f"the teams scored {'more' if miss['total'] > 0 else 'less'} per play than we projected"}[k]
        wet = [w for w, on in ((f"{r.wind:.0f} mph wind", r.wind >= 15), ("rain", r.rain), ("snow", r.snow)) if on and not r.indoor]
        weather = f" It was played in {_list(wet)}, and our number already used that weather, so it may have mattered more than we gave it." if wet and miss["total"] < 0 else ""
        if v["cause"] == "qb_left":
            why += ". A starting quarterback was hurt during the game, which may have cost points"
        out.append(f"Together they scored {r.total:.0f} against {r.proj_total:.0f} projected, outside our range, mainly because {why}.{weather}")
    far = [p for p in g["players"] if p["reason"] and p["reason"] not in QUIET]
    size = lambda p: abs(p["stats"][p["main"]]["a"] - p["stats"][p["main"]]["p"]) * (1 if p["main"].endswith("yards") else 4)
    for p in sorted(far, key=size, reverse=True)[:3]:
        m = p["stats"][p["main"]]
        out.append(f"{p['name']} ({p['team']} {p['pos']}): {_stat(m['a'], p['main'])} against {m['p']:.1f} projected. {p['note']}")
    if miss["margin_in_range"]:
        head = f"{'Right winner' if miss['winner_right'] else 'Tie' if miss['winner_right'] is None else 'Wrong winner'}, margin inside our range" + ("" if miss["total_in_range"] else f"; {'more' if miss['total'] > 0 else 'less'} scoring than expected")
    else:
        head = f"{v['label']}: {better} did {pts(miss['margin'])} better than projected"
    return head, out
