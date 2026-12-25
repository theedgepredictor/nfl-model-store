"""Save the player ratings to data/ratings/<season>.parquet:  python ratings_runner.py

The first run writes every season from 2013. Later runs write the current season, and a week whose games have
started keeps its saved rows. --rebuild works every season out again and replaces the saved rows.
"""
import argparse

from matchup import save_ratings

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--rebuild", action="store_true", help="replace every saved season, including weeks already played")
    save_ratings.run(a.parse_args().rebuild)
