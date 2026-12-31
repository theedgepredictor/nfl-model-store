"""Dated depth charts and observed practice reports for the team lineup."""
import pandas as pd

from matchup import data

PRACTICE = {
    "did not participate in practice": "DNP",
    "limited participation in practice": "LP",
    "full participation in practice": "FP",
}
SLOTS = {
    "offense": set("QB RB FB TE LT LG C RG RT WR1 WR2 WR3".split()),
    "defense": set("LDE LDT NT RDT RDE WLB MLB SLB LILB RILB LCB RCB NB FS SS".split()),
    "special": set("K P H PR KR LS".split()),
}


def _utc(eastern):
    return pd.Timestamp(eastern).tz_localize("America/New_York").tz_convert("UTC")


def depth_source(rows):
    """Older weekly charts have no observation time suitable for this view."""
    needed = {"dt", "team", "gsis_id", "espn_id", "pos_grp", "pos_abb", "pos_slot", "pos_rank"}
    if rows is None or not needed <= set(rows):
        return pd.DataFrame()
    return rows.assign(dt=pd.to_datetime(rows.dt, utc=True, errors="coerce", format="ISO8601"), team=data.fix_team(rows.team)).dropna(subset=["dt"])


def espn_ids(roster):
    """Map unambiguous rostered player IDs to ESPN IDs for injury observations."""
    links = {}
    columns = ["team", "player_id", "espn_id"]
    if not set(columns) <= set(roster):
        return links
    rows = roster[columns].dropna().copy()
    rows["espn_id"] = rows.espn_id.astype(str).str.replace(r"\.0$", "", regex=True)
    rows = rows[rows.espn_id.str.fullmatch(r"[0-9]+")].drop_duplicates()
    rows = rows[~rows.espn_id.duplicated(keep=False) & ~rows.player_id.duplicated(keep=False)]
    for team, players in rows.groupby("team"):
        links[team] = players.set_index("player_id").espn_id.to_dict()
    return links


def _active(roster):
    """Do not select either team when the weekly roster puts an ID on both."""
    eligible = roster.status.isin(["ACT", "INA"])
    teams = roster.groupby("player_id").team.nunique()
    conflict = roster.loc[~eligible, "player_id"]
    valid = roster.player_id.map(teams).eq(1) & ~roster.player_id.isin(conflict)
    return roster[eligible & valid & roster.pos.notna()].drop_duplicates().drop_duplicates("player_id", keep=False)


def _depth(rows, roster, crosswalk, code, cutoff):
    if rows.empty:
        return {}, set(), None
    rows = rows[(rows.team == code) & (rows.dt < cutoff)]
    if rows.empty:
        return {}, set(), None
    stamp = rows.dt.max()
    rows = rows[rows.dt == stamp].copy()
    mapped = rows.espn_id.map(crosswalk).astype("string")
    gsis = rows.gsis_id.astype("string")
    # If both identifiers are present they must agree.
    ids = gsis.fillna(mapped).where(gsis.isna() | mapped.isna() | gsis.eq(mapped))
    rows["id"] = ids.where(ids.isin(roster.player_id))
    slots = {side: {} for side in SLOTS}
    charts = {"3WR 1TE": "offense", "Base 3-4 D": "defense", "Base 4-3 D": "defense", "Special Teams": "special"}
    fronts = set(rows.pos_grp) & {"Base 3-4 D", "Base 4-3 D"}
    receivers = 0
    # WR splits are separate source slots, each with its own depth order.
    for (formation, pos, _), chart in rows.groupby(["pos_grp", "pos_abb", "pos_slot"], sort=True):
        side = charts.get(formation)
        if side is None or (side == "defense" and len(fronts) != 1):
            continue
        slot = "K" if pos == "PK" else pos
        if side == "offense" and pos == "WR":
            receivers += 1
            slot = f"WR{receivers}"
        if slot not in SLOTS[side]:
            continue
        ranked = chart[["pos_rank", "id"]].drop_duplicates()
        ranked = ranked.drop_duplicates("pos_rank", keep=False).sort_values("pos_rank")
        # A missing or conflicting starter cannot be presented as a confirmed backup promotion.
        if ranked.empty or ranked.iloc[0].pos_rank != 1 or pd.isna(ranked.iloc[0].id):
            continue
        slots[side][slot] = ranked.id.dropna().drop_duplicates().tolist()
    players = set(rows.id.dropna())
    if not any(slots.values()):
        return {}, players, None
    if len(fronts) == 1 and slots["defense"]:
        slots["front"] = next(iter(fronts)).split()[1]
    return slots, players, stamp.isoformat()


def for_team(t, code, now, kickoff):
    """Use the same Eastern kickoff as the saved game and never read a later lineup observation."""
    now = _utc(now)
    kickoff = _utc(kickoff)
    cutoff = min(now, kickoff)
    crosswalk = pd.Series(dtype=str)
    if "espn_id" in t.roster:
        links = t.roster[["espn_id", "player_id"]].dropna().drop_duplicates()
        crosswalk = links.drop_duplicates("espn_id", keep=False).set_index("espn_id").player_id
    roster = _active(t.roster)
    roster = roster[roster.team == code]
    depth, charted, stamp = _depth(t.depth, roster, crosswalk, code, cutoff)
    fields, sources = {}, {}
    if depth:
        fields["depth"] = depth
        sources["depth"] = {"source": "nflverse ESPN depth charts", "observed_at": stamp}
    # shortcut: the current practice feed has no report timestamp. Use a locally observed
    # pregame copy until dated practice snapshots are available.
    if t.practice_observed_at is not None and t.practice_observed_at < cutoff:
        rows = t.practice[(t.practice.team == code) & t.practice.player_id.isin(roster.player_id)]
        rows = rows.assign(practice=rows.practice_status.str.strip().str.casefold().map(PRACTICE)).dropna(subset=["practice"])
        rows = rows[["player_id", "practice"]].drop_duplicates().drop_duplicates("player_id", keep=False)
        if not rows.empty:
            fields["practice"] = rows.set_index("player_id").practice.to_dict()
            sources["practice"] = {"source": "nflverse practice reports", "observed_at": t.practice_observed_at.isoformat()}
    if kickoff <= now:
        roster = roster[roster.player_id.isin(charted | set(fields.get("practice", {})))]
    if not roster.empty:
        sources["roster"] = {"source": "nflverse weekly rosters"}
    if sources:
        fields["lineup_sources"] = sources
    return fields, roster
