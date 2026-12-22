"""Qualify four coefficient updates per Transformer++ backbone update on split or repeated batches."""
from dataclasses import replace
import math
from pathlib import Path

from scaffolds.transformer.acceptance import attention_spec, main, sha256
from scaffolds.transformer.configs import load_config, validate_config


RUNS = Path(__file__).resolve().parent / "runs"
SPLIT_RATES = {"B": (0.5, 0.25), "C": (0.5, 0.125), "D": (0.25, 0.5), "E": (0.125, 0.5)}
CONTROLS = {
    "static": ("r9c69dd7cfc8d", "f17be1f96b471b36d6c0369b4e4e7dc1ac93b0960376c920b8b40972760c9b8f"),
    "query": ("r25fffc16c2f3", "ffa72e4d99f016bedfd07b7b858199734d71596b3af18a325813bd810e3620b2"),
    "sos": ("r39d0469cc122", "71a089a89c67d4157aaeab4ef8f6f0fe25c199e924cf5b95ab44cb64108c27ab"),
}


def _control(family):
    run_id, digest = CONTROLS[family]
    path = RUNS / run_id / "config.yaml"
    if sha256(path) != digest:
        raise ValueError(f"Changed coefficient-update control recipe {run_id}")
    return load_config(path)


def check_recipe(config):
    validate_config(config)
    if config.optim.coefficient_substeps != 4:
        raise ValueError("Expected four coefficient updates per backbone step")
    family = ("sos" if config.model.attention_coefficient_parameterization == "sum_of_squares"
              else config.model.attention_coefficient_conditioning)
    control = _control(family)
    if family == "sos":
        # The SoS control used the same corpus on another cluster. Use the static control's local paths.
        local = _control("static").data
        control.data = replace(control.data, train_manifest=local.train_manifest, eval_manifest=local.eval_manifest)
    control.model = replace(control.model, attention_head_rms_prescale="max_abs")
    control.optim = replace(control.optim, coefficient_substeps=4,
                            coefficient_batch_mode=config.optim.coefficient_batch_mode)
    if family == "static" and config.optim.static_coefficient_learning_rate_scale != 1.0:
        scale = config.optim.static_coefficient_learning_rate_scale
        if scale not in {rate for rate, _ in SPLIT_RATES.values()}:
            raise ValueError("Expected a split static rate of 0.5, 0.25 or 0.125")
        control.optim = replace(control.optim, static_coefficient_learning_rate_scale=scale)
    if config.optim.coefficient_substep_decay == "per_backbone":
        rates = config.optim.query_coefficient_learning_rate_scale, config.optim.query_projection_learning_rate_scale
        if (family not in ("query", "sos") or config.optim.coefficient_batch_mode != "split"
                or rates not in SPLIT_RATES.values()):
            raise ValueError("Expected one of the four degree-eight split Query or SoS rate pairs")
        control.optim = replace(control.optim, coefficient_substep_decay="per_backbone",
                                query_coefficient_learning_rate_scale=rates[0],
                                query_projection_learning_rate_scale=rates[1])
    # Earlier sweeps captured spike states. Capture changes storage only.
    control.train = replace(control.train, gradient_event_capture=config.train.gradient_event_capture,
                            workdir=config.train.workdir,
                            checkpoint_dir=config.train.checkpoint_dir, wandb_run_name=config.train.wandb_run_name,
                            source_commit=config.train.source_commit)
    if config != control:
        raise ValueError(f"Unrelated settings differ from the {family} control")


def check_pilot(config, outcome, validation):
    step, count = outcome["final_step"], config.optim.coefficient_substeps
    expected = {"count": count, "mode": config.optim.coefficient_batch_mode,
                "coefficient_updates": count * step, "backbone_updates": step}
    actual = validation.get("coefficient_substeps", {})
    if validation["step"] != step or any(actual.get(k) != v for k, v in expected.items()):
        raise RuntimeError(f"Expected pilot coefficient updates {expected}")
    for key in ("train_nll", "heldout_nll"):
        values = actual.get("probe", {}).get(key)
        if (not isinstance(values, list) or len(values) != count + 1
                or not all(type(v) in (int, float) and math.isfinite(v) for v in values)):
            raise RuntimeError(f"Expected {count + 1} finite pilot probe values for {key}")
    return expected


def experiment_spec(config):
    check_recipe(config)
    shared = attention_spec(config, entry_module=__name__)
    tests = tuple(f"scaffolds/transformer/tests/test_{name}.py" for name in (
        "coefficient_substeps_config", "coefficient_substep_optimizer", "coefficient_substeps", "query_split_lr",
    ))
    return replace(shared, check_config=check_recipe, required_backend="mosaic", check_pilot=check_pilot,
                   cpu_tests=(*shared.cpu_tests, *tests))


if __name__ == "__main__":
    main(experiment_spec)
