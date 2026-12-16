import jax
import jax.numpy as jnp
import numpy as np

from experiments.transformer_pp.query_spike_head_removal import recompute
from experiments.transformer_pp.query_spike_replay import split_step
from scaffolds.transformer.tests.test_coefficient_substeps import assert_trees_close, small_config
from scaffolds.transformer.training.optim import split_coefficient_params
from scaffolds.transformer.training.state import create_state


def test_one_gradient_path_removed():
    before = create_state(small_config("query", "split"), jax.random.PRNGKey(0))
    batch = jax.random.randint(jax.random.PRNGKey(1), (8, 1, 5), 0, 16)
    rngs = jax.random.split(jax.random.PRNGKey(2), 8)
    after, _, _, _, stats, history = split_step(before, batch, rngs)
    args = (before, after, history, batch, rngs)
    control, norms, losses, _ = recompute(*args, jnp.array([-1]*4))
    assert_trees_close(control.params, after.params)
    assert_trees_close(control.opt_state, after.opt_state)
    np.testing.assert_allclose(norms, stats["backbone_gradient_norm"], rtol=1e-5)
    changed, new_norms, new_losses, _ = recompute(*args, jnp.array([0, 5, 0, 1]))
    np.testing.assert_allclose(losses, new_losses)
    np.testing.assert_array_equal(np.flatnonzero(norms != new_norms), [2])
    assert_trees_close(changed.opt_state.coefficients, after.opt_state.coefficients)
    assert_trees_close(split_coefficient_params(changed.params)[0], split_coefficient_params(after.params)[0])
