import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.bottom_up.fixed_scores import (
    RULE_WEIGHTS, fit, initial_parameters, log_weights, sample_stream, sampled_loss,
)


def test_sampling_is_reproducible_and_color_assignments_are_paired_across_rules():
    rows, identity = sample_stream("independent", 2, 30000)
    repeat, same_identity = sample_stream("independent", 2, 30000)
    other, other_identity = sample_stream("redundant", 2, 30000)
    np.testing.assert_array_equal(rows, repeat)
    assert identity == same_identity
    np.testing.assert_array_equal(rows[:, :3], other[:, :3])
    assert identity["training_stream_sha256"] != other_identity["training_stream_sha256"]
    assert len(np.unique(rows[:, :3], axis=0)) == 6
    for rule, stream, provenance in (("independent", rows, identity), ("redundant", other, other_identity)):
        matches = stream[:, :3] == stream[:, 3, None]
        assert np.all(matches.sum(axis=1) == 1)
        np.testing.assert_equal(matches.sum(axis=0), provenance["target_counts_by_score"])
        expected = np.asarray(RULE_WEIGHTS[rule]) / sum(RULE_WEIGHTS[rule])
        np.testing.assert_allclose(matches.mean(axis=0), expected, rtol=0, atol=.01)


def test_sampled_loss_uses_next_color_and_is_invariant_to_color_names():
    # Every possible assignment selects the middle score's color.
    permutations = list(itertools.permutations(range(3)))
    batch = jnp.asarray([[*p, p[1]] for p in permutations])
    params = initial_parameters("poly4")
    expected = -math.log((65 / 24) / (1 + 65 / 24 + 7))
    np.testing.assert_allclose(sampled_loss("poly4", params, batch), expected, atol=2e-7)
    np.testing.assert_allclose(sampled_loss("poly4", params, 2 - batch), expected, atol=2e-7)
    for model in ("exp", "poly4"):
        grad = jax.grad(lambda p: sampled_loss(model, p, batch))(initial_parameters(model))
        assert np.isfinite(grad).all() and np.linalg.norm(grad) > 0


def test_taylor_initialization_and_polynomial_witnesses_both_rules():
    np.testing.assert_allclose(jnp.exp(log_weights("poly4", initial_parameters("poly4"))), [1, 65 / 24, 7],
                               rtol=5e-7)
    for rule, factors in (("redundant", [1, 3, -1, 0, 0]),
                          ("independent", [1, 2 * math.sqrt(3) - 3, 2 - math.sqrt(3), 0, 0])):
        weights = jnp.exp(log_weights("poly4", jnp.asarray(factors, jnp.float32)))
        np.testing.assert_allclose(weights, RULE_WEIGHTS[rule], rtol=5e-7)


@pytest.mark.parametrize("rule,r", [("independent", 3.0), ("redundant", (4 + math.sqrt(313)) / 11)])
def test_optimal_exponential_scale_matches_population_mean_and_loss_gradient(rule, r):
    weights = np.asarray(RULE_WEIGHTS[rule])
    params = jnp.asarray([math.log(math.log(r))], dtype=jnp.float32)
    probabilities = np.asarray(jax.nn.softmax(log_weights("exp", params)))
    np.testing.assert_allclose(np.dot(probabilities, [0., 1., 2.]), np.average([0., 1., 2.], weights=weights),
                               atol=2e-7)
    batch = jnp.asarray([[0, 1, 2, i] for i, count in enumerate(weights) for _ in range(count)])
    grad = jax.grad(lambda p: sampled_loss("exp", p, batch))(params)
    np.testing.assert_allclose(grad, 0.0, atol=2e-7)


def test_reports_exact_population_kl_including_initial_and_final_snapshots():
    rows, identity = fit("independent", "exp", 1, batch_size=8, steps=3, eval_every=2)
    assert [row["step"] for row in rows] == [0, 2, 3]
    assert [row["examples"] for row in rows] == [0, 16, 24]
    assert identity["examples"] == 24
    truth = np.asarray(RULE_WEIGHTS["independent"]) / 13
    for row in rows:
        probabilities = np.asarray(row["probabilities"])
        np.testing.assert_allclose(row["population_kl"], np.dot(truth, np.log(truth / probabilities)), atol=1e-12)
        np.testing.assert_allclose(row["relative_weights"], probabilities / probabilities[0], atol=1e-12)
    assert rows[0]["parameters"] == [0.]
    assert rows[-1]["parameters"] != rows[0]["parameters"]
