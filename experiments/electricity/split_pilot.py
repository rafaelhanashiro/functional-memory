"""Short end-to-end check of split-local variance across the forecast implementations."""
import argparse

from experiments.electricity import native_recipe, prepare, prepare_horizon, sos
from scaffolds.transformer.configs import config_to_dict


def recipes():
    yield prepare.baseline_recipe()
    heads, seed = 2, 11
    models = (
        config_to_dict(prepare_horizon.recipe("exp_base", heads, "direct", seed)),
        config_to_dict(sos.recipe(4, "poly_base", heads, "direct", seed)),
        config_to_dict(sos.recipe(8, "poly_coeff", heads, "residual", seed)),
        native_recipe.gdn_recipe(heads, "residual", seed, shape=prepare_horizon.ORIGINAL),
    )
    for cfg in models:
        cfg["optim"].update(total_steps=1000, warmup_steps=50, cosine_decay_steps=1000)
        cfg["train"]["wandb_run_name"] += "-pilot-1000"
        yield cfg["train"]["wandb_run_name"], cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocate", action="store_true", help="Write the pilot inputs. Default prints the plan.")
    prepare.allocate(list(recipes()), dry_run=not parser.parse_args().allocate)
