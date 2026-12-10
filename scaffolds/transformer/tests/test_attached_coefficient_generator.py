"""A query generator attached to a fixed-Taylor parent reuses every parent array and starts at the parent's function,
so generator and static fits can share the Taylor backbone with its free coefficient tables."""
from dataclasses import replace

from flax import nnx
import numpy as np
import pytest

from scaffolds.transformer.configs import Config, config_to_dict
from scaffolds.transformer.models import build_model
from scaffolds.transformer.tests.test_coefficient_override import _config, _tokens
from scaffolds.transformer.training.checkpointing import state_sha256
from scaffolds.transformer.training.coefficient_fit import (
    attach_query_generator, attached_generator_model, conversion_reproduces_parent, make_conversion_diagnostics,
    make_generator_functions, qualify, split_generator_parameters,
)

# The coefficient settings that separate the query recipe r2b22f2ff6461 from the fixed Taylor recipe r816ab0fbe119.
QUERY = dict(attention_coefficients="learned", attention_coefficient_sharing="per_head",
             attention_coefficient_conditioning="query", attention_coefficient_activation="tanh",
             attention_coefficient_scale="factorial", attention_coefficient_amplitude_scale="factorial",
             attention_coefficient_projection_initial_std=0.05, attention_coefficient_amplitude_initial=0.0)


def _taylor():
    model = _config(attention_degree=4, attention_coefficients="fixed", attention_coefficient_sharing="global",
                    attention_coefficient_conditioning="static", attention_coefficient_activation="identity",
                    attention_coefficient_scale="none", attention_coefficient_amplitude_scale="none",
                    attention_coefficient_tanh_bias=False, attention_coefficient_projection_initial_std=0.0,
                    attention_coefficient_amplitude_initial=1.0)
    config = Config(model=model)
    return replace(config, data=replace(config.data, sequence_length=model.max_seq_len + 1,
                                        synthetic_vocab_size=model.vocab_size),
                   train=replace(config.train, dtype="float32", seed=3))


def _recipe(config, **changes):
    return {**config_to_dict(config)["model"], **changes}


def test_the_attached_generator_reuses_every_parent_array_and_starts_at_the_parent():
    config = _taylor()
    graph, params = nnx.split(build_model(config.model, nnx.Rngs(params=11)), nnx.Param)
    generator_model = attached_generator_model(config, _recipe(config, **QUERY))
    attached_graph, attached = attach_query_generator(config, generator_model, graph, params)
    generator, frozen = split_generator_parameters(attached)
    assert state_sha256(frozen) == state_sha256(params)
    flat = {str(path[-1]): value[...] for path, value in nnx.to_flat_state(generator)}
    assert set(flat) == {"query_polynomial_bias", "query_polynomial_amplitude", "query_polynomial_kernel"}
    np.testing.assert_array_equal(flat["query_polynomial_amplitude"], 0.0)
    assert np.any(flat["query_polynomial_kernel"] != 0)  # drawn, so the amplitude's gradient reaches W
    measured = make_conversion_diagnostics(graph, attached_graph)(params, attached, _tokens())
    assert bool(measured["all_finite"])
    assert float(measured["coefficient_relative_l2_error"]) <= 1e-6
    np.testing.assert_allclose(measured["converted_nll"], measured["original_nll"], rtol=0, atol=1e-6)
    assert float(measured["logit_max_absolute_error"]) <= 1e-5


def test_the_attached_generator_changes_coefficient_settings_alone_from_a_fixed_taylor_parent():
    config = _taylor()
    with pytest.raises(ValueError, match="coefficient settings alone"):
        attached_generator_model(config, _recipe(config, **QUERY, qk_norm=False))
    with pytest.raises(ValueError, match="zero amplitude"):
        attached_generator_model(config, _recipe(config, **{**QUERY, "attention_coefficient_amplitude_initial": 1.0}))
    static = replace(config, model=replace(config.model, attention_coefficients="learned",
                                           attention_coefficient_scale="factorial"))
    with pytest.raises(ValueError, match="fixed Taylor parent"):
        attached_generator_model(static, _recipe(static, **QUERY))



def test_an_attached_generators_parity_is_its_coefficients_and_nll_not_its_separately_rounded_logits():
    """r1eef696f4e4a's first B300 microbatch: identical coefficients, NLL within 9.1e-4, logits up to 0.203 apart."""
    measured = dict(all_finite=True, coefficient_relative_l2_error=0.0, logit_max_absolute_error=0.203125,
                    original_nll=np.array([2.622895, 2.877617, 2.850255, 2.407142]),
                    converted_nll=np.array([2.622895, 2.877954, 2.849679, 2.408053]))
    tolerance = dict(nll_rtol=0.0, nll_atol=0.002)
    assert conversion_reproduces_parent(measured, **tolerance, logit_bound=None)
    assert not conversion_reproduces_parent(measured, **tolerance, logit_bound=0.05)  # one kernel: logits must agree
    assert not conversion_reproduces_parent({**measured, "converted_nll": measured["converted_nll"] + 0.003},
                                            **tolerance, logit_bound=None)
    assert not conversion_reproduces_parent({**measured, "coefficient_relative_l2_error": 1e-3},
                                            **tolerance, logit_bound=None)
    assert not conversion_reproduces_parent({**measured, "all_finite": False}, **tolerance, logit_bound=None)


def test_a_zero_amplitude_generator_qualifies_once_its_kernel_receives_gradient(tmp_path):
    """At zero amplitude the kernel W has no gradient (dc/dW = a sech^2(W^T x) x). The first update's check waits for
    it; the check after one update, with the amplitude moved, requires it."""
    config = _taylor()
    graph, params = nnx.split(build_model(config.model, nnx.Rngs(params=11)), nnx.Param)
    attached_graph, attached = attach_query_generator(
        config, attached_generator_model(config, _recipe(config, **QUERY)), graph, params)
    functions = make_generator_functions(attached_graph, {"clip_norm": 1.0, "beta1": 0.9, "beta2": 0.95,
                                                          "epsilon": 1e-8})
    generator, _ = split_generator_parameters(attached)
    with pytest.raises(RuntimeError, match="no finite nonzero gradient"):
        qualify(tmp_path, functions, attached, _tokens(), generator, functions[1](generator), 0.001, generator=True)
    report = qualify(tmp_path, functions, attached, _tokens(), generator, functions[1](generator), 0.001,
                     generator=True, zero_amplitude_start=True)
    assert report["checkpoint_resume_exact"]

