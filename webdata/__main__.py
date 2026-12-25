"""Write the website's data files for one week:  python -m webdata --season 2026 --week 16 --out <site>/public/data --refresh"""
import argparse
from pathlib import Path

from matchup import data, pipeline, project

from . import files, tables

SAVED = Path(__file__).parent.parent / "data" / "matchup_projections"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--season", type=int, required=True)
    a.add_argument("--week", type=int, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--inactives", action="store_true", help="use the inactive lists from 90 minutes before kickoff")
    a.add_argument("--refresh", action="store_true", help="download the schedule and this season's files again")
    a = a.parse_args()
    data.download(a.season, refresh_current=a.refresh)
    tables.download(a.season, a.refresh)
    w = pipeline.build(a.season, a.inactives)
    t = tables.load(a.season, a.week, w.weekly, w.teams)
    files.publish(project.week_json(w, a.season, a.week), t, a.season, a.week, SAVED / f"{a.season}_{a.week:02d}.json", a.out, inactives=a.inactives)


if __name__ == "__main__":
    main()
