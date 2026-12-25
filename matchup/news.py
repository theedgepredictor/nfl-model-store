"""Download daily news tone and article counts per team from GDELT (free, no key):  python -m matchup.news

GDELT refuses quick callers, so this takes hours the first time. It keeps what it has and picks up where it stopped.
"""
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

from . import data

NAMES = {"LV": ["Las Vegas Raiders", "Oakland Raiders"], "LAC": ["Los Angeles Chargers"], "LA": ["Los Angeles Rams"],
         "WAS": ["Washington Commanders", "Washington Football Team", "Washington Redskins"]}
FIRST_DAY = "20170101000000"  # the earliest GDELT's article search goes


def fetch(team, name, mode, tries=8):
    q = " OR ".join(f'"{n}"' for n in NAMES.get(team, [name]))
    q = f"({q})" if " OR " in q else q
    url = "https://api.gdeltproject.org/api/v2/doc/doc?" + urllib.parse.urlencode(dict(
        query=f"{q} sourcelang:english", mode=mode, format="csv", startdatetime=FIRST_DAY, enddatetime=pd.Timestamp.now().strftime("%Y%m%d000000")))
    for k in range(tries):
        time.sleep(6 * (k + 1))  # they ask for one request every five seconds at most, and slow down further when refused
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                text = r.read().decode("utf-8-sig")
        except (urllib.error.URLError, TimeoutError):
            continue
        if text.startswith("Date"):
            return text
    return None


def main():
    club = data.read("teams_colors_logos").drop_duplicates("team_abbr").set_index("team_abbr").team_name
    folder = data.DATA / "gdelt"
    folder.mkdir(parents=True, exist_ok=True)
    from .context import TEAMS
    for mode in ("timelinetone", "timelinevolraw"):
        for t in TEAMS:
            f = folder / f"{t}_{mode}.csv"
            if f.exists() and time.time() - f.stat().st_mtime < 86400:
                continue
            text = fetch(t, club[t], mode)
            if text:
                f.write_text(text, encoding="utf8")
            print(t, mode, "saved" if text else "refused, run again later", flush=True)


if __name__ == "__main__":
    main()
