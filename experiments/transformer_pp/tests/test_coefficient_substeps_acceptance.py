"""Both capture policies must qualify without relaxing the training recipe."""
import pytest

from experiments.transformer_pp import coefficient_substeps_acceptance as adapter
from scaffolds.transformer.configs import load_config


@pytest.mark.parametrize("run_id", ["r28dc68b54473", "r58ffd9f90a58", "re28074119f7e", "r003b246411ba", "r13a8f9f3a674"])
def test_capture_policy_is_independent_of_optimization(run_id):
    config = load_config(adapter.RUNS / run_id / "config.yaml")
    for capture in (False, True):
        config.train.gradient_event_capture = capture
        adapter.check_recipe(config)
    config.optim.learning_rate *= 2
    with pytest.raises(ValueError, match="Unrelated settings"):
        adapter.check_recipe(config)
