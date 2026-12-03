"""Launch a registered bit-pattern game run."""
import argparse
from pathlib import Path

from experiments.bottom_up.bit_pattern_fit import fit
from experiments.bottom_up.run_one_head_games import execute


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("launch_commit")
    args = parser.parse_args()
    execute(args.run.resolve(), args.launch_commit, task="bit_pattern_games", trainer=fit,
            qualification="experiments/bottom_up/tests/test_bit_pattern_fit.py")
