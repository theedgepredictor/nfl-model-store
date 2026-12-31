"""Write the website's data files for one week:  python -m webdata --season 2026 --week 16 --out <site>/public/data --refresh"""
import argparse
import time
from pathlib import Path

from matchup import data, pipeline, project

from . import files, tables

SAVED = Path(__file__).parent.parent / "data" / "matchup_projections"


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--season", type=int, required=True)
    a.add_argument("--week", type=int, required=True)
    a.add_argument("--out", type=Path, required=True)
    mode = a.add_mutually_exclusive_group()
    mode.add_argument("--inactives", action="store_true", help="use the inactive lists from 90 minutes before kickoff")
    mode.add_argument("--pregame-inactives", action="store_true", help="use freshly downloaded roster inactives for unstarted games within 90 minutes of kickoff")
    a.add_argument("--refresh", action="store_true", help="download the schedule and this season's files again")
    a.add_argument("--inputs-only", action="store_true", help="refresh source files and exit before running models")
    args = a.parse_args()
    data.download(args.season, refresh_current=args.refresh)
    tables.download(args.season, args.refresh)
    if args.inputs_only:
        data.madden(range(data.FIRST_SEASON, args.season + 1))
        return
    roster = data.DATA / f"roster_weekly_{args.season}.parquet"
    if args.pregame_inactives and (not roster.is_file() or time.time() - roster.stat().st_mtime > 7200):
        a.error("--pregame-inactives needs a roster observed in the last two hours")
    a = args
    w = pipeline.build(a.season, a.inactives, pregame_week=a.week if a.pregame_inactives else None)
    t = tables.load(a.season, a.week, w.weekly, w.teams)
    files.publish(project.week_json(w, a.season, a.week), t, a.season, a.week, SAVED / f"{a.season}_{a.week:02d}.json", a.out, inactives=a.inactives)


if __name__ == "__main__":
    main()
