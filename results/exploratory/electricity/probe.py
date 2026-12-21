"""Optional CPU reproduction of the flat-patch gradient overflow on the original data."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import yaml

from experiments.electricity import data, forecast
from scaffolds.records.selections import verify_pinned_runs
from scaffolds.transformer.configs import load_config
from scaffolds.transformer.models.architectures.continuous import create_continuous_state

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def probe(path, series):
    config = load_config(path)
    task = config.data.dataset_config
    constant = task.get("constant_feature", False)
    sampler = data.Sampler(series, data.training_ids(task["customers"]), task["context"],
                           protocol=task.get("protocol", data.LEGACY))
    x, y, weights = next(sampler.batches(config.train.seed, 1, 1, config.data.batch_size))
    flat = np.where(np.ptp(x[:, :task["patch"]], axis=1) == 0)[0]
    if flat.tolist() != [63]:
        raise ValueError("Unexpected initial history")
    state = create_continuous_state(config, input_dim=task["patch"] + int(constant),
                                    output_dim=task["horizon"])
    _, _, _, loss = forecast.functions(state.graphdef, task["patch"], task["objective"],
                                       constant_feature=constant)

    @jax.jit
    def measure(params, inputs):
        value, grad = jax.value_and_grad(loss)(params, inputs, y, weights)
        max_abs = jnp.max(jnp.array([jnp.max(jnp.abs(a)) for a in jax.tree.leaves(grad)]))
        return value, optax.tree.norm(grad), max_abs

    for perturb in (False, True):
        inputs = x.copy()
        if perturb:
            inputs[flat, 0] += 1
        print(path.parent.name, "constant", constant, "perturbation", perturb,
              "loss, gradient norm, largest absolute gradient",
              np.array(measure(state.params, inputs)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    args = parser.parse_args()
    entries = yaml.safe_load((HERE / "selection.yaml").read_text())["runs"]
    sample = [e for e in entries if e["role"] in ("scale", "constant") and e["seed"] == 23
              and e["width"] == 256 and e["objective"] == "last" and e["mechanism"] == "query"
              and e["peak_rate"] == .0001 and e["budget"] == 10000]
    if len(sample) != 2 or jax.default_backend() != "cpu":
        raise ValueError("Run on CPU with both eight-layer query recipes")
    verify_pinned_runs(ROOT, sample)
    series = data.read(args.data_root)
    for entry in sample:
        probe(ROOT / entry["sources"]["config.yaml"]["path"], series)


if __name__ == "__main__":
    main()
