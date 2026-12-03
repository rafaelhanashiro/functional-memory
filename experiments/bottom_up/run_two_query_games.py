"""Run the registered Transformer++ game with both DRAW tokens on Kennel."""
import argparse
from pathlib import Path

from experiments.bottom_up.run_one_head_games import execute
from experiments.bottom_up.two_query_fit import GAME


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("launch_commit")
    args = parser.parse_args()
    execute(args.run.resolve(), args.launch_commit, task="two_query_games",
            qualification="experiments/bottom_up/tests/test_two_query_fit.py", game=GAME)
