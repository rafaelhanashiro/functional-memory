"""Run the registered Transformer++ game with both DRAW tokens on Kennel."""
import argparse
from pathlib import Path

from experiments.bottom_up.color_game_runner import execute
from experiments.bottom_up.color_game_fit import fit
from experiments.bottom_up.two_query_fit import GAME
from scaffolds.transformer.configs import load_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("launch_commit")
    args = parser.parse_args()
    task = load_config(args.run / "config.yaml").data.dataset_config
    if task not in ("two_query_games", "two_query_extended"):
        raise ValueError(f"Expected a two-query recipe, received {task}")
    execute(args.run.resolve(), args.launch_commit, task=task, trainer=fit,
            qualification="experiments/bottom_up/tests/test_two_query_fit.py", game=GAME)
