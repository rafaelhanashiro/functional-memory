"""Qualify the spike-batch test at Q/K width 64: continue a completed run from its state before update 6,376, whose
batch spikes the gradient of every Transformer++ model, once with that batch (replay) and once without it (skip).

The parents, at the recipe's rate:

- e^s h(z): raeaa47865867, the query sum of squares with the exp prefactor on z = softplus(s) and a degree-eight
  core (best 14.067). Its gradient-event capture holds its state before update 6,376.
- exp: the baseline r6a76e7fbde45 (14.257) predates gradient-event capture, so a rerun, rfca621384a93 (14.235),
  repeats its recipe with the current execution settings (the exp row-maximum shift and head RMSNorm's max-abs
  prescale, both the same function) and a capture threshold lowered to max(0.5, 5 x median) keeping up to 16
  states. It captured update 6,376 at 14.5 times its running median.

Each arm is its parent's recipe with a continuation on the parent's own schedule (training/continuation.py): every
parameter and Adam moment of the capture, the parent's update clock and RNG, to the parent's 7,570 updates. The
replay reads the parent's stream from update 6,376 on. The skip leaves out that batch
(continuation.skipped_sequences = 256): its update k reads the parent's batch k + 1, and its last update reads batch
7,571, which no run has seen. The e^s arms train on one H100 or B200, the GPUs their Mosaic kernel is qualified on
(their parent trained on an H100); the exp runs on one B300 or H100, where the fused exponential is qualified (the
baseline and the rerun trained on a B300). The pinned first-update hashes are the one-device layout.
"""
import argparse
from dataclasses import replace
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

from experiments.transformer_pp import key_width_acceptance
from scaffolds.transformer.acceptance import attention_spec, comparison_recipe, main as run_acceptance
from scaffolds.transformer.configs import config_to_dict, load_config
from scaffolds.transformer.configs.base import validate_config

RUNS = Path(__file__).resolve().parent / "runs"
SPIKE_UPDATE = 6376
PARENT_STEP = SPIKE_UPDATE - 1
BATCH_SIZE = 256
# Each arm's sequences left out after its parent's last update.
ARMS = {"replay": 0, "skip": BATCH_SIZE}
# The exp baseline, whose recipe the rerun repeats: its run and recipe SHA256.
EXP_BASELINE = ("r6a76e7fbde45", "599dc40917e12a8308ae41fcb39623e1871e43fbd6d35402692d25f02450eee6")
# The rerun's capture rule: the same rule as the e^s parent's, at a lower floor and with more states kept.
EXP_CAPTURE = {"gradient_event_capture": True, "gradient_event_factor": 5.0, "gradient_event_min_norm": 0.5,
               "gradient_event_history": 100, "gradient_event_min_history": 20, "gradient_event_max_states": 16}
EXP_EXECUTION = {"attention_exp_shift": "row_max", "attention_head_rms_prescale": "max_abs"}
# Each parent: its run, recipe SHA256, the captured state before update 6,376 (the step directory) and that
# directory's tree SHA256, and the SHA256 of the parent's data_identity.json.
PARENTS = {
    "es": {"run": "raeaa47865867",
           "config_sha256": "6225bc0496c3da72aa51b4be41540cd0f88219f1622364dad16b972058102a9c",
           "checkpoint": ("/data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/"
                          "raeaa47865867/checkpoints/gradient_events/6376/6375"),
           "checkpoint_sha256": "6ed8caa36426427feecfdefb8274691a0939562084b67f5d07022d492c7a7b34",
           "data_identity_sha256": "6aad8549d983f9bc8dfb2e3bd7ff15954d112c6aeb15656635a91019c0b2c1ba"},
    "exp": {"run": "rfca621384a93",
            "config_sha256": "c2f10539e64522f23a9f087158b578d118742a80019d3ba0f6daee40e5b820df",
            "checkpoint": ("/data/cl/u/rafah/home/projects/functional-memory/experiments/transformer_pp/runs/"
                           "rfca621384a93/checkpoints/gradient_events/6376/6375"),
            "checkpoint_sha256": "611da8ee8db3d32cc117f856cb408a662a51685a428505bbd8acada6da720535",
            "data_identity_sha256": "6aad8549d983f9bc8dfb2e3bd7ff15954d112c6aeb15656635a91019c0b2c1ba"},
}
# Update 6,376's and 6,377's packed rows (sequences 1,632,000-1,632,255 and 1,632,256-1,632,511 of the train
# manifest) as the trainer's checkpoint audit hashes them on one device: 16 accumulation steps of 16 sequences, int32.
# A replay's first update reads the first, a skip's the second.
FIRST_UPDATE_BATCH_SHA256 = {0: "c3b56d8bd9266b83c4468209c43959863c2a1022e9235b427c5b6b2b1a9d9d61",
                             BATCH_SIZE: "579a1c8f7bf519e54eac19620942f2a16e7eca005eb2bb56a27854eff901e1e8"}
GPU_TYPES = {"es": ("H100", "B200"), "exp": ("B300", "H100")}
EXECUTION_KEYS = ("workdir", "checkpoint_dir", "source_commit", "wandb_run_name", "wandb_group", "wandb_dir",
                  "wandb_mode")


def _pinned(path: Path, digest: str):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"The pinned recipe {path} changed")
    return load_config(path)


def exp_baseline_config():
    run, digest = EXP_BASELINE
    return _pinned(RUNS / run / "config.yaml", digest)


def rerun_recipe():
    """The exp baseline's recipe with the current execution settings and the rerun's capture rule. Allocation
    (``scaffolds.records create``) writes the run's own directory, W&B name and source commit."""
    config = exp_baseline_config()
    config.model = replace(config.model, **EXP_EXECUTION)
    config.train = replace(config.train, **EXP_CAPTURE)
    validate_config(config)
    return config


def parent_key(config) -> str:
    if not config.continuation.parent_checkpoint:
        if config.model.attention_degree is not None:
            raise ValueError("The only run of this test without a continuation is the exp rerun")
        return "exp"
    for key, parent in PARENTS.items():
        if config.continuation.parent_config == f"experiments/transformer_pp/runs/{parent['run']}/config.yaml":
            return key
    raise ValueError(f"No pinned parent has the recipe {config.continuation.parent_config}")


def is_rerun(config) -> bool:
    return not config.continuation.parent_checkpoint


def arm(config) -> str:
    for name, skipped in ARMS.items():
        if config.continuation.skipped_sequences == skipped:
            return name
    raise ValueError(f"An arm skips {sorted(ARMS.values())} sequences, not {config.continuation.skipped_sequences}")


def parent_config(key):
    parent = PARENTS[key]
    return _pinned(RUNS / parent["run"] / "config.yaml", parent["config_sha256"])


def expected_continuation(key, skipped) -> dict:
    parent = PARENTS[key]
    return {"parent_config": f"experiments/transformer_pp/runs/{parent['run']}/config.yaml",
            "parent_config_sha256": parent["config_sha256"], "parent_checkpoint": parent["checkpoint"],
            "parent_checkpoint_sha256": parent["checkpoint_sha256"],
            "parent_data_identity_sha256": parent["data_identity_sha256"], "parent_step": PARENT_STEP,
            "new_parameter_learning_rate": None, "preserve_all_parameters": True,
            "allow_appended_train_shards": False, "optimizer": "parent", "data_start_sequence": None,
            "skipped_sequences": skipped}


def arm_recipe(key, name):
    """An arm's recipe: its parent's, with the pinned continuation."""
    from scaffolds.transformer.configs import ContinuationConfig

    config = parent_config(key)
    config.continuation = ContinuationConfig(**expected_continuation(key, ARMS[name]))
    config.train.wandb_run_name = None
    validate_config(config)
    return config


def _changed(actual: dict, expected: dict) -> list[str]:
    return sorted(f"{section}.{key}" for section in set(actual) | set(expected)
                  for key in set(actual.get(section, {})) | set(expected.get(section, {}))
                  if actual.get(section, {}).get(key) != expected.get(section, {}).get(key))


def check_recipe(config):
    validate_config(config)
    key = parent_key(config)
    if is_rerun(config):
        expected = rerun_recipe()
        label = f"the rerun of {EXP_BASELINE[0]}"
    else:
        expected = arm_recipe(key, arm(config))
        label = f"the {arm(config)} arm of {PARENTS[key]['run']}"
    actual, target = comparison_recipe(config), comparison_recipe(expected)
    for entry in (actual, target):
        for name in EXECUTION_KEYS:
            entry["train"].pop(name, None)
    if actual != target:
        raise ValueError(f"Settings differ from {label}: {_changed(actual, target)}")
    # An arm evaluates head RMSNorm as its parent trained it, and the rerun as the current recipe does.
    if config.model.attention_head_rms_prescale != expected.model.attention_head_rms_prescale:
        raise ValueError(f"Head RMSNorm's evaluation differs from {label}'s")
    continuation = config_to_dict(config)["continuation"]
    if continuation != config_to_dict(expected)["continuation"]:
        raise ValueError(f"The continuation differs from {label}'s")


def check_initialization(config):
    """The rerun starts from the baseline's initial arrays; an arm from its parent's captured state, bit for bit,
    on the parent's clock, with its data cursor after the skipped sequences."""
    import numpy as np

    if is_rerun(config):
        actual = key_width_acceptance.flat_initial_parameters(config)
        original = key_width_acceptance.flat_initial_parameters(exp_baseline_config())
        if set(actual) != set(original) or any(actual[path].dtype != original[path].dtype
                                               or not np.array_equal(actual[path], original[path])
                                               for path in actual):
            raise RuntimeError(f"Initial parameters differ from the baseline {EXP_BASELINE[0]}'s")
        return {"baseline_run_id": EXP_BASELINE[0], "all_initial_arrays_identical": True}
    from scaffolds.transformer.training.checkpointing import state_sha256
    from scaffolds.transformer.training.continuation import initialize_continuation_state

    key, skipped = parent_key(config), config.continuation.skipped_sequences
    config.model.attention_backend = "blocked"
    state, audit = initialize_continuation_state(config)
    start = PARENT_STEP * BATCH_SIZE + skipped
    if (int(state.step) != PARENT_STEP or audit["backbone_optimizer_count"] != PARENT_STEP
            or audit["new_coefficient_optimizer_count"] is not None or audit["data_start_sequence"] != start):
        raise RuntimeError(f"The arm does not continue its parent's state at update {PARENT_STEP}: {audit}")
    # The whole state, as the parent's capture recorded it when it saved the state.
    event = json.loads((Path(PARENTS[key]["checkpoint"]).parent / "event.json").read_text())
    if event["update"] != SPIKE_UPDATE or state_sha256(state) != event["pre_update_state_sha256"]:
        raise RuntimeError("The arm's state differs from the state its parent captured before update 6,376")
    return {"parent_run_id": PARENTS[key]["run"], "arm": arm(config), "start_step": PARENT_STEP,
            "data_start_sequence": start, "pre_update_state_sha256": event["pre_update_state_sha256"],
            "parent_parameters_sha256": audit["parent_parameters_sha256"],
            "parent_optimizer_sha256": audit["parent_optimizer_sha256"]}


def check_pilot(config, outcome, validation):
    """An arm's pilot is its own first updates: from the captured state, at its data cursor and batch."""
    if is_rerun(config):
        return {}
    skipped = config.continuation.skipped_sequences
    start = PARENT_STEP * BATCH_SIZE + skipped
    first = (outcome.get("checkpoint_audit") or {}).get("first_update") or {}
    if (outcome.get("start_step") != PARENT_STEP or outcome.get("restored_step") is not None
            or outcome.get("data_start_sequence") != start or first.get("step") != SPIKE_UPDATE
            or first.get("batch_sha256") != FIRST_UPDATE_BATCH_SHA256[skipped]):
        raise RuntimeError(f"The arm's pilot did not start at update {SPIKE_UPDATE} on its batch: {outcome}")
    return {"first_update": SPIKE_UPDATE, "data_start_sequence": start,
            "first_update_batch_sha256": FIRST_UPDATE_BATCH_SHA256[skipped]}


def experiment_spec(config, *, entry_module):
    check_recipe(config)
    shared = attention_spec(config, entry_module=entry_module)
    extra = key_width_acceptance.GPU_TESTS["exponential"] if parent_key(config) == "exp" else ()
    return replace(
        shared, check_config=check_recipe, required_backend=config.model.attention_backend,
        check_initialization=check_initialization, check_pilot=check_pilot,
        cpu_tests=(*shared.cpu_tests, "experiments/transformer_pp/tests/test_spike_batch_skip_acceptance.py",
                   "scaffolds/transformer/tests/test_continuation_own_schedule.py"),
        gpu_tests=(*shared.gpu_tests, *(test for test in extra if test not in shared.gpu_tests)))


def require_gpu_type(argv) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("config")
    parser.add_argument("--gpu-type", default="H100")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--runtime-env", action="store_true")
    args = parser.parse_known_args(argv)[0]
    if args.runtime_env:
        return
    key = parent_key(load_config(args.config))
    if args.gpu_type.upper() not in GPU_TYPES[key]:
        raise ValueError(f"The {key} spike-batch runs qualify and train on {' or '.join(GPU_TYPES[key])} only, "
                         f"not {args.gpu_type}")
    if args.gpu_count != 1:
        raise ValueError(f"The spike-batch runs train on one GPU: the pinned first-update hashes are the one-device "
                         f"layout, not {args.gpu_count} devices")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    require_gpu_type(argv)
    run_acceptance(partial(experiment_spec, entry_module=__name__), argv)


if __name__ == "__main__":
    main()
