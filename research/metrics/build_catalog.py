"""Check the metric catalog and write its summary: python research/metrics/build_catalog.py [parts_dir]

With a folder of part files, first join them into catalog.csv. Every source a metric names must be in sources.csv, with its
licence and credit line. Standard library only.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
COLS = ["metric", "family", "meaning", "source", "dataset_field", "first_season", "last_season", "update_lag",
        "known_before_kickoff", "helps", "use_status", "evidence_level", "evidence", "evidence_url", "test_priority", "test_idea",
        "method", "source_ids"]
ALLOWED = {
    "family": ["passing", "rushing", "receiving", "blocking", "pass rush", "coverage", "run defense", "special teams", "team strength",
               "tempo and play choice", "coaching", "usage and role", "availability", "player background", "market", "weather and place",
               "schedule and rest", "officials", "tracking", "organization", "luck and variance"],
    "known_before_kickoff": ["yes", "prior games only", "partly", "no"],
    "use_status": ["used", "partly used", "tried, no gain", "available, unused", "not available free"],
    "evidence_level": ["tested by us", "published study", "practitioner claim", "guess"],
    "test_priority": ["high", "medium", "low", "skip"],
}


def load(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def problems(rows, sources):
    bad = [f"source {s['id']}: no {c}" for s in sources for c in ("name", "kind", "licence_or_terms", "credit_line") if not s[c]]
    known = {s["id"] for s in sources}
    for i, r in enumerate(rows, 2):
        name = r.get("metric")
        if None in r or set(r) - {None} != set(COLS) or None in r.values():
            bad.append(f"row {i} {name}: wrong number of columns")
            continue
        bad += [f"row {i} {name}: {c} is {r[c]!r}" for c, ok in ALLOWED.items() if r[c] not in ok]
        bad += [f"row {i} {name}: no {c}" for c in ("metric", "meaning", "method", "source_ids") if not r[c].strip()]
        bad += [f"row {i} {name}: unknown source {x!r}" for x in r["source_ids"].split("; ") if x and x not in known]
        if r["evidence_level"] in ("published study", "practitioner claim") and not r["evidence_url"].startswith("http"):
            bad.append(f"row {i} {name}: {r['evidence_level']} without a link")
    twice = [k for k, n in Counter((r["metric"], r["dataset_field"]) for r in rows).items() if n > 1]
    return bad + [f"listed twice: {k[0]}" for k in twice]


def summary(rows):
    out = ["# Catalog summary", "", f"{len(rows)} rows in [catalog.csv](catalog.csv). Made by `build_catalog.py`; do not edit by hand.", "",
           "| Family | Rows | Used or partly used | Tried, no gain | Free, not used yet | Not free |", "| --- | --- | --- | --- | --- | --- |"]
    for fam in ALLOWED["family"]:
        c = Counter(r["use_status"] for r in rows if r["family"] == fam)
        if c:
            out.append(f"| {fam.capitalize()} | {sum(c.values())} | {c['used'] + c['partly used']} | {c['tried, no gain']} | {c['available, unused']} | {c['not available free']} |")
    for title, col in (("How good the evidence is", "evidence_level"), ("Known before kickoff", "known_before_kickoff"), ("Test priority", "test_priority")):
        c = Counter(r[col] for r in rows)
        out += ["", f"## {title}", "", "| | Rows |", "| --- | --- |"] + [f"| {k.capitalize()} | {c[k]} |" for k in ALLOWED[col]]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    if len(sys.argv) > 1:
        rows = [r for p in sorted(Path(sys.argv[1]).glob("*.csv")) for r in load(p)]
    else:
        rows = load(HERE / "catalog.csv")
    bad = problems(rows, load(HERE / "sources.csv"))
    if bad:
        sys.exit("\n".join(bad))
    rows.sort(key=lambda r: (ALLOWED["family"].index(r["family"]), r["metric"].lower()))
    with open(HERE / "catalog.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (HERE / "summary.md").write_text(summary(rows), encoding="utf-8", newline="\n")
    print(len(rows), "rows")
