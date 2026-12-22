"""Check the one-step intervention against independent full-group gradients."""
import jax
import numpy as np
import optax

from experiments.transformer_pp.query_spike_replay import factorial_states, intervention, split_step
from scaffolds.transformer.tests.test_coefficient_substeps import assert_trees_close, small_config
from scaffolds.transformer.training.loop import loss_and_grads
from scaffolds.transformer.training.optim import split_coefficient_params
from scaffolds.transformer.training.state import create_state


def test_backbone_intervention_preserves_coefficient_optimizer():
    before = create_state(small_config("query", "split"), jax.random.PRNGKey(0))
    batch = jax.random.randint(jax.random.PRNGKey(1), (8, 1, 5), 0, 16)
    rngs = jax.random.split(jax.random.PRNGKey(2), 8)
    after, _, _, _, stats, _ = split_step(before, batch, rngs)
    alt, fixed = intervention(before, after, batch, rngs)
    c0, b0 = split_coefficient_params(before.params)
    c4, b1 = split_coefficient_params(after.params)
    ca, ba = split_coefficient_params(alt.params)
    assert_trees_close(ca, c4)
    assert_trees_close(alt.opt_state.coefficients, after.opt_state.coefficients)
    assert int(alt.step) == 1
    grad = jax.jit(loss_and_grads)
    groups = [split_coefficient_params(grad(before, batch[i:i+2, 0], rngs[i])[1])[1] for i in range(0, 8, 2)]
    mean = jax.tree.map(lambda *xs: sum(xs) / 4, *groups)
    delta, opt = before.tx.backbone.update(mean, before.opt_state.backbone, b0)
    assert_trees_close(ba, optax.apply_updates(b0, delta))
    assert_trees_close(alt.opt_state.backbone, opt)
    assert any(np.any(x != y) for x, y in zip(jax.tree.leaves(ba), jax.tree.leaves(b1), strict=True))
    np.testing.assert_allclose(fixed["averaged_backbone_gradient_norm"], optax.tree.norm(mean), rtol=1e-5)
    np.testing.assert_allclose(fixed["backbone_gradient_norm"][0], stats["backbone_gradient_norm"][0], rtol=1e-5)
    pairs = factorial_states(before, after, alt)
    assert_trees_close(split_coefficient_params(pairs["coefficients_only"].params), (c4, b0))
    assert_trees_close(split_coefficient_params(pairs["backbone_only"].params), (c0, b1))
