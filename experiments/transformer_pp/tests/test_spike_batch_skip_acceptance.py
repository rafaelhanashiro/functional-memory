"""The spike-batch adapter: each arm is its parent's recipe continued on its schedule from the pinned capture, the
skip leaving out update 6,376's batch; the exp rerun is the baseline's recipe with the current execution settings and
its capture rule. Recipe checks only: no dataset or checkpoint is read."""
from dataclasses import replace

import pytest

from experiments.transformer_pp import spike_batch_skip_acceptance as adapter
from scaffolds.transformer.configs import config_to_dict, load_config

STUDY = adapter.RUNS.parent
ARM_RUNS = {"r88cd0e8185c9": ("es", "replay"), "rb6e0384dadb8": ("es", "skip"),
            "r9ab3d70a20b7": ("exp", "replay"), "r0c649f9fdd1e": ("exp", "skip")}
RERUN = "rfca621384a93"


def recipe(run):
    return load_config(STUDY / "runs" / run / "config.yaml")


@pytest.mark.parametrize("run", tuple(ARM_RUNS))
def test_each_arm_is_its_parents_recipe_continued_from_the_capture(run):
    config = recipe(run)
    key, name = ARM_RUNS[run]
    adapter.check_recipe(config)
    assert (adapter.parent_key(config), adapter.arm(config)) == (key, name)
    continuation = config_to_dict(config)["continuation"]
    assert continuation == adapter.expected_continuation(key, adapter.ARMS[name])
    assert continuation["parent_step"] == 6375 and continuation["optimizer"] == "parent"
    assert continuation["preserve_all_parameters"] and continuation["skipped_sequences"] == {"replay": 0, "skip": 256}[name]


@pytest.mark.parametrize("run", tuple(ARM_RUNS))
def test_an_arm_refuses_any_other_continuation_or_recipe(run):
    config = recipe(run)
    other = "skip" if adapter.arm(config) == "replay" else "replay"
    # The other arm's skip makes the other arm's recipe, which the adapter takes as that arm.
    swapped = replace(config, continuation=replace(config.continuation, skipped_sequences=adapter.ARMS[other]))
    adapter.check_recipe(swapped)
    assert adapter.arm(swapped) == other
    for continuation, message in (
            ({"skipped_sequences": 512}, "An arm skips"),
            ({"parent_checkpoint_sha256": "0" * 64}, "continuation.parent_checkpoint_sha256"),
            ({"parent_checkpoint": "/elsewhere/6375"}, "continuation.parent_checkpoint"),
            ({"parent_step": 6000}, "continuation.parent_step")):
        changed = replace(config, continuation=replace(config.continuation, **continuation))
        with pytest.raises(ValueError, match=message):
            adapter.check_recipe(changed)
    for section, change in (("model", {"rope_theta": 500000.0}), ("optim", {"total_steps": 7600}),
                            ("optim", {"learning_rate": 2e-3}), ("train", {"seed": 0})):
        changed = replace(config, **{section: replace(getattr(config, section), **change)})
        with pytest.raises(ValueError):
            adapter.check_recipe(changed)


def test_the_rerun_is_the_baselines_recipe_with_its_capture_rule_and_current_execution():
    config = recipe(RERUN)
    adapter.check_recipe(config)
    assert adapter.is_rerun(config) and adapter.parent_key(config) == "exp"
    baseline = config_to_dict(adapter.exp_baseline_config())
    actual = config_to_dict(config)
    changed = {f"{section}.{key}" for section in actual for key in actual[section]
               if actual[section][key] != baseline[section].get(key)}
    execution = {f"train.{key}" for key in adapter.EXECUTION_KEYS}
    assert changed - execution == ({f"model.{key}" for key in adapter.EXP_EXECUTION}
                                   | {f"train.{key}" for key, value in adapter.EXP_CAPTURE.items()
                                      if baseline["train"].get(key) != value})
    for change in ({"gradient_event_min_norm": 1.0}, {"gradient_event_max_states": 3}):
        with pytest.raises(ValueError, match="gradient_event"):
            adapter.check_recipe(replace(config, train=replace(config.train, **change)))
    with pytest.raises(ValueError, match="Head RMSNorm"):
        adapter.check_recipe(replace(config, model=replace(config.model, attention_head_rms_prescale="none")))


def test_the_exp_arms_continue_the_reruns_capture():
    for run, (key, _) in ARM_RUNS.items():
        if key == "exp":
            continuation = recipe(run).continuation
            assert continuation.parent_config == f"experiments/transformer_pp/runs/{RERUN}/config.yaml"
            assert continuation.parent_checkpoint.endswith(f"runs/{RERUN}/checkpoints/gradient_events/6376/6375")


@pytest.mark.parametrize("run", tuple(ARM_RUNS))
def test_an_arms_pilot_starts_at_the_spike_update_on_its_own_batch(run):
    config = recipe(run)
    skipped = config.continuation.skipped_sequences
    start = 6375 * 256 + skipped
    outcome = {"start_step": 6375, "restored_step": None, "data_start_sequence": start,
               "checkpoint_audit": {"first_update": {"step": 6376,
                                                     "batch_sha256": adapter.FIRST_UPDATE_BATCH_SHA256[skipped]}}}
    assert adapter.check_pilot(config, outcome, None)["data_start_sequence"] == start
    other = adapter.FIRST_UPDATE_BATCH_SHA256[256 - skipped]
    for broken in ({"data_start_sequence": 6375 * 256 + 256 - skipped},
                   {"checkpoint_audit": {"first_update": {"step": 6376, "batch_sha256": other}}},
                   {"start_step": 0}, {"restored_step": 6375}):
        with pytest.raises(RuntimeError, match="did not start at update 6376"):
            adapter.check_pilot(config, {**outcome, **broken}, None)
    assert adapter.check_pilot(recipe(RERUN), {}, None) == {}


def test_the_e_s_arms_qualify_on_one_h100_or_b200_and_the_exp_runs_on_one_b300_or_h100():
    arm, exp_arm, rerun = (str(STUDY / "runs" / run / "config.yaml")
                           for run in ("r88cd0e8185c9", "r0c649f9fdd1e", RERUN))
    for gpu in ("H100", "B200"):
        adapter.require_gpu_type([arm, "--gpu-type", gpu])
    with pytest.raises(ValueError, match="H100 or B200 only"):
        adapter.require_gpu_type([arm, "--gpu-type", "B300"])
    for config in (exp_arm, rerun):
        for gpu in ("B300", "H100"):
            adapter.require_gpu_type([config, "--gpu-type", gpu])
        with pytest.raises(ValueError, match="B300 or H100 only"):
            adapter.require_gpu_type([config, "--gpu-type", "B200"])
    for config in (arm, exp_arm, rerun):
        with pytest.raises(ValueError, match="one GPU"):
            adapter.require_gpu_type([config, "--gpu-type", "H100", "--gpu-count", "2"])


def test_each_run_selects_the_continuation_tests_and_the_exp_kernels_tests():
    for run in (*ARM_RUNS, RERUN):
        config = recipe(run)
        spec = adapter.experiment_spec(config, entry_module=adapter.__name__)
        assert "scaffolds/transformer/tests/test_continuation_own_schedule.py" in spec.cpu_tests
        assert "experiments/transformer_pp/tests/test_spike_batch_skip_acceptance.py" in spec.cpu_tests
        assert spec.required_backend == config.model.attention_backend
        exp_tests = set(adapter.key_width_acceptance.GPU_TESTS["exponential"])
        if adapter.parent_key(config) == "exp":
            assert exp_tests <= set(spec.gpu_tests)
        else:
            assert not exp_tests & set(spec.gpu_tests)
