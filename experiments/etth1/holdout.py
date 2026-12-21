"""Evaluate a fixed, matched panel of ETTh1 checkpoints beyond the standard test period."""
import argparse
import hashlib
import itertools
import json

import jax.numpy as jnp
import numpy as np
import yaml

from experiments.etth1 import data, forecast
from experiments.etth1.prepare import STUDY, VARIANTS, read_recipe, record_receipts
from scaffolds.records import create_run, load_run, load_study, regenerate_index, update_record
from scaffolds.transformer.data.corpora.etth1.build import TRANSFER_MANIFEST
from scaffolds.transformer.models.architectures.continuous import create_continuous_state


SEEDS = (11, 23, 37, 41, 53, 67, 79, 83, 97, 101)
MODES = ("none", "residual", "last")
WINDOW = {"context": 336, "horizon": 96}
PARAMETERS = dict(**WINDOW, patch_len=1, epochs=50)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel_recipe(parents, reference, variants=VARIANTS):
    """Freeze parent membership before the additional training runs begin."""
    study = load_study(STUDY)
    members = set(study["run_ids"])
    if not set([*parents, reference]) <= members:
        raise ValueError("Unknown study member")
    required = set(itertools.product(MODES, variants, SEEDS))
    panel = []
    for run_id in parents:
        path = STUDY / "runs" / run_id / "config.yaml"
        config, settings = read_recipe(path)
        mode = settings["centering"]
        variant = forecast.mechanism(config.model)
        seed = config.train.seed
        if (mode, variant, seed) not in required:
            raise ValueError(f"Duplicate or unexpected holdout coordinate in {run_id}")
        required.remove((mode, variant, seed))
        if (settings != dict(**PARAMETERS, centering=mode) or config.optim.learning_rate != 0.001
                or config.model.initialization != "transformer_reference"):
            raise ValueError(f"Unexpected holdout model settings in {run_id}")
        panel.append(dict(run_id=run_id, config_sha256=checksum(path), centering=mode,
                          mechanism=variant, seed=seed))
    if required:
        raise ValueError(f"Missing holdout coordinates {sorted(required)}")
    control = STUDY / "runs" / reference / "config.yaml"
    recipe = yaml.safe_load(control.read_text())
    if recipe.get("ridge_alphas") != list(data.RIDGE_ALPHAS) or recipe["data"]["dataset_config"] != WINDOW:
        raise ValueError("Reference recipe does not match the standard benchmark")
    recipe = {
        "experiment_kind": "temporal_holdout",
        "data": {"dataset_name": "ETTh1", "target": "OT", "dataset_config": WINDOW,
                 "start": data.ENDS["test"], "stop": data.SOURCE["rows"]},
        "selection_rule": "minimum validation MSE, earliest tie",
        "transfer": {**json.loads(TRANSFER_MANIFEST.read_bytes()),
                     "manifest_sha256": checksum(TRANSFER_MANIFEST), "scaling": "ETTh1_train"},
        "reference": {"run_id": reference, "config_sha256": checksum(control)},
        "parents": panel,
    }
    return recipe


def allocate(parents, reference):
    recipe = panel_recipe(parents, reference)
    study = load_study(STUDY)
    label = "etth1-336x96-temporal-holdout"
    run = create_run(STUDY, recipe, label)
    update_record(run, {"home_cluster": study["home_cluster"], "dataset": study["dataset"],
                        "transfer": recipe["transfer"]})
    record_receipts({run: recipe})
    regenerate_index(STUDY)
    print(run.name, label)


def completed(entry):
    run = STUDY / "runs" / entry["run_id"]
    record = load_run(run)
    if record["status"] != "complete" or checksum(run / "config.yaml") != entry["config_sha256"]:
        raise ValueError(f"Parent incomplete or changed in {run}")
    path = run / "completion.json"
    if checksum(path) != record["completion"]["sha256"]:
        raise ValueError(f"Parent completion hash differs in {run}")
    return run, record, json.loads(path.read_text())


def metrics(y, prediction):
    mse, mae = forecast.scores(y, prediction)
    # Separate equal-length, disjoint targets for a descriptive time comparison.
    error = np.asarray(prediction[::y.shape[1]], np.float64) - y[::y.shape[1]]
    return {"mse": mse, "mae": mae, "disjoint_mse": (error ** 2).mean(axis=1).tolist()}


def split_statistics(series):
    stats = {}
    start = 0
    for split, stop in [("train", data.ENDS["train"]), ("val", data.ENDS["val"]),
                        ("test", data.ENDS["test"]), ("holdout", len(series))]:
        values = series[start:stop].astype(np.float64)
        stats[split] = {"start": start, "stop": stop, "mean": float(values.mean()),
                        "sd": float(values.std()),
                        "daily_mean": [float(values[i:i+24].mean()) for i in range(0, len(values), 24)]}
        start = stop
    return stats


def evaluate(recipe, series, dataset, path):
    """Check the trained model and reproduce its test MSE before evaluating later targets."""
    if (recipe["data"]["start"], recipe["data"]["stop"]) != (data.ENDS["test"], len(series)):
        raise ValueError("Holdout boundaries differ")
    if recipe["transfer"]["manifest_sha256"] != checksum(TRANSFER_MANIFEST):
        raise ValueError("Transfer manifest changed")
    other = data.load_series(dataset, transfer=(path, recipe["transfer"]))
    other_x, other_y = data.windows(other, "test", **WINDOW)
    x, y = data.windows(series, "holdout", **WINDOW)
    test_x, test_y = data.windows(series, "test", **WINDOW)
    _, _, reference = completed(recipe["reference"])
    controls, alpha = data.baselines(series, **WINDOW, split="holdout")
    if alpha != reference["baselines"]["linear"]["alpha"]:
        raise ValueError("Validation-selected linear penalty differs")
    results = {method: metrics(y, pred) for method, pred in controls.items()}
    transfer, penalty = data.baselines(series, **WINDOW, target_series=other)
    if penalty != alpha:
        raise ValueError("Transfer changed the validation-selected penalty")
    other_results = {method: metrics(other_y, pred) for method, pred in transfer.items()}
    predictors = {}
    rows = []
    for entry in recipe["parents"]:
        run, record, benchmark = completed(entry)
        config, settings = read_recipe(run / "config.yaml")
        mode = settings["centering"]
        if forecast.mechanism(config.model) != entry["mechanism"]:
            raise ValueError(f"Parent mechanism differs in {run}")
        if entry["mechanism"] == "b1":
            from scaffolds.transformer.training.forecast import forecast_runtime
            resolved = forecast_runtime(config)
            if (resolved["attention_backend"] != "fused"
                    or any(record["runtime"].get(k) != v for k, v in resolved.items())):
                raise ValueError(f"B1 replay must match the fused training backend in {run}")
        key = (entry["mechanism"], mode)
        if key not in predictors:
            state = create_continuous_state(config, input_dim=1, output_dim=WINDOW["horizon"])
            state = state.replace(step=jnp.asarray(0, dtype=jnp.int32))
            _, predict = forecast.functions(state.graphdef, 1, mode)
            predictors[key] = state, predict, config.model
        template, predict, model = predictors[key]
        if model != config.model or config.train.seed != entry["seed"] or mode != entry["centering"]:
            raise ValueError(f"Predictor and parent differ in {run}")
        selected = record["selected_checkpoint"]
        history = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        step = forecast.best_row(history)["step"]
        if selected["step"] != step or benchmark["best_step"] != step:
            raise ValueError(f"Expected validation-best step {step} in {run}")
        directory = run / "checkpoints" / str(step)
        digest = checksum(directory / "state.msgpack")
        if digest != selected["files"][0]["sha256"]:
            raise ValueError(f"Checkpoint hash differs in {run}")
        state = forecast.restore(directory, template)
        if int(state.step) != step:
            raise ValueError(f"Checkpoint step differs in {run}")
        batch = config.data.batch_size
        replay = forecast.predictions(predict, state.params, test_x, batch)
        mse, mae = forecast.scores(test_y, replay)
        np.testing.assert_allclose([mse, mae], [benchmark["test_mse"], benchmark["test_mae"]],
                                   rtol=1e-4, atol=1e-6)
        pred = forecast.predictions(predict, state.params, x, batch)
        other_pred = forecast.predictions(predict, state.params, other_x, batch)
        rows.append(dict(**entry, checkpoint_sha256=digest, best_step=step,
                         transfer=metrics(other_y, other_pred),
                         test_mse_difference=mse - benchmark["test_mse"], **metrics(y, pred)))
        print(f"Replayed and evaluated {run.name} ({len(rows)}/{len(recipe['parents'])})", flush=True)
    return dict(**WINDOW, holdout_windows=len(x), forecasts=rows, baselines=results,
                ridge_alpha=alpha, split_statistics=split_statistics(series),
                transfer_baselines=other_results, transfer_windows=len(other_x),
                max_abs_test_mse_difference=max(abs(row["test_mse_difference"]) for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parents", nargs="+", required=True)
    parser.add_argument("--reference", required=True)
    args = parser.parse_args()
    allocate(args.parents, args.reference)
