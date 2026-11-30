import math

import numpy as np
import pytest

from results.bottom_up.tag_evidence.probe import summarize_answers, summarize_heads
from scaffolds.transformer.data.corpora.tag_evidence import task


@pytest.mark.parametrize("rule,expected_ratio", [("redundant", 1.), ("independent", 3.)])
def test_full_vocab_kl_and_ratio(rule, expected_ratio):
    prefixes = task.heldout_prefixes(seed=1234, size=15)
    probs = np.full((len(prefixes), task.VOCAB_SIZE), .1 / (task.VOCAB_SIZE - 4))
    np.put_along_axis(probs, prefixes[:, task.VALUE_POSITIONS], .9 * task.record_probabilities(prefixes, rule), axis=1)
    result = summarize_answers(np.log(probs), prefixes, rule)
    assert math.isclose(result["overall"]["kl_nats"], -math.log(.9))
    assert math.isclose(result["overall"]["in_record_mass"], .9)
    assert math.isclose(result["queries"]["AB"]["both_to_single_ratio"], expected_ratio)
    assert math.isclose(result["query_sensitivity"]["predicted"], .9 * result["query_sensitivity"]["target"])
    assert result["query_sensitivity"]["target"] > 0


def test_head_summaries_undo_record_shuffling():
    tags = np.array([[1, 0, 3, 2], [3, 2, 1, 0]])
    weights = np.empty((2, 1, 1, 9))
    weights[..., :8:2] = tags[:, None, None] + 1
    weights[..., 1:8:2] = tags[:, None, None] + 6
    weights[..., 8] = 5
    head, = summarize_heads(2 * weights, weights, tags, np.ones((1, 1, 5)))
    np.testing.assert_allclose(head["tag"]["weight_by_tag"], [1, 2, 3, 4])
    np.testing.assert_allclose(head["value"]["score_by_tag"], [12, 14, 16, 18])
    assert (head["value"]["score_p05"], head["value"]["score_p95"]) == (12., 18.)
    np.testing.assert_allclose(head["value"]["full_row_share_by_tag"], np.array([6, 7, 8, 9]) / 45)
    assert head["polynomial_coefficients_ascending"] == [1.] * 5


def test_only_static_factors_are_reset():
    from types import SimpleNamespace

    import jax.numpy as jnp
    from flax import nnx

    from results.bottom_up.tag_evidence.probe import reset_factors
    from scaffolds.transformer.attention.nonnegative_polynomial import taylor_square_factors

    model = SimpleNamespace(attention_coefficient_parameterization="sum_of_squares",
                            attention_static_sos_parameterization="direct", attention_coefficient_initialization="taylor",
                            attention_coefficient_sharing="per_head", num_layers=2, num_heads=3, attention_degree=4)
    initial = np.broadcast_to(np.asarray(taylor_square_factors(4), dtype=np.float32), (2, 3, 5))
    params = nnx.from_flat_state([(("polynomial_square_factors",), nnx.Param(jnp.asarray(initial + 1.))),
                                  (("qk",), nnx.Param(jnp.asarray([9.0])))])
    reset, change = reset_factors(params, model)
    assert np.isclose(change, 1.)
    np.testing.assert_allclose(reset["polynomial_square_factors"][...], initial)
    np.testing.assert_allclose(params["polynomial_square_factors"][...], initial + 1.)
    assert reset["qk"] is params["qk"]
