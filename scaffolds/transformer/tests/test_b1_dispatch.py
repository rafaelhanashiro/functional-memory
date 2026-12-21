"""Full B1's explicit Triton dispatch, CPU receipt and training provenance."""
from dataclasses import replace
from types import SimpleNamespace

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scaffolds.transformer import acceptance, receipt
from scaffolds.transformer.attention import b1, backends
from scaffolds.transformer.attention.backends import selection
from scaffolds.transformer.configs import Config, ModelConfig, config_to_dict, validate_config
from scaffolds.transformer.training.diagnostics import attention_identity
from scaffolds.transformer.training.state import create_state


def _recipe(*, backend="fused", learned=True):
    model = ModelConfig(
        max_seq_len=2048, num_layers=1, num_heads=2, num_kv_heads=2, qk_head_dim=64, value_head_dim=64,
        attention_backend=backend, attention_blocked_implementation="strips", attention_normalization=False,
        attention_b1="full", attention_b1_cutoff=6., attention_b1_learn_cutoff=learned,
        qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer", qk_norm_head_scale=True,
        initialization="transformer_truncated_reference",
    )
    config = Config(model=model)
    config.data.sequence_length = 2049
    config.data.synthetic_vocab_size = model.vocab_size
    config.train.dtype = "bfloat16"
    validate_config(config)
    return config


@pytest.mark.parametrize("learned", [False, True])
def test_backend_selection_and_receipt(learned):
    fused = _recipe(learned=learned)
    blocked = _recipe(backend="blocked", learned=learned)
    assert selection.resolve_config_backend(fused, platform="cuda") == "fused"
    assert selection.resolve_config_backend(blocked, platform="cuda") == "blocked"
    assert receipt.model_key(fused.model) == receipt.model_key(blocked.model)
    identity = attention_identity(fused)
    assert identity["attention_backend_requested"] == identity["attention_backend"] == "fused"
    assert identity["attention_implementation"] == "triton_b1"
    assert identity["attention_b1_dot_precision"] == b1.FUSED_PRECISION
    assert identity["attention_kernel"] == "b1_full"
    assert identity["attention_weight_precision"] == "float32"
    assert identity["diagnostic_backend"] == "blocked"
    reference = attention_identity(blocked)
    assert reference["attention_implementation"] == "blocked_causal_strips"
    assert reference["attention_formula"] == identity["attention_formula"]


@pytest.mark.parametrize("kwargs", [
    dict(attention_backend="auto"), dict(attention_backend="cudnn"), dict(attention_b1="degree8"),
    dict(attention_b1="gated_softmax", attention_normalization=True, attention_b1_cutoff=None,
         attention_b1_learn_cutoff=False),
    dict(qk_head_dim=32), dict(value_head_dim=32),
])
def test_unsupported_mechanisms_and_widths(kwargs):
    with pytest.raises(ValueError, match="B1"):
        replace(_recipe().model, **kwargs)


@pytest.mark.parametrize("dtype,tokens", [("float32", 2048), ("bfloat16", 1024)])
def test_runtime_layout(dtype, tokens):
    config = _recipe()
    config.train.dtype = dtype
    config.data.sequence_length = tokens + 1
    with pytest.raises(ValueError, match="Fused B1"):
        validate_config(config)
    with pytest.raises(ValueError, match="Fused B1"):
        selection.resolve_config_backend(config, platform="cuda")


@pytest.mark.parametrize("device,capabilities", [
    ("cpu", None), ("gpu", None), ("gpu", ("8.0",)), ("gpu", ("9.0", "10.0")),
])
def test_explicit_request_rejects_other_devices(monkeypatch, device, capabilities):
    monkeypatch.setattr(selection, "_runtime_platform", lambda: device)
    monkeypatch.setattr(selection, "_cuda_compute_capabilities", lambda: capabilities)
    with pytest.raises(ValueError, match="sm90"):
        selection.resolve_config_backend(_recipe())


def test_qualification_and_runtime(monkeypatch):
    monkeypatch.setenv("XLA_FLAGS", "--xla_gpu_enable_command_buffer=FUSION --other-flag")
    config = _recipe()
    spec = acceptance.attention_spec(config, entry_module=__name__)
    assert spec.required_backend == "fused"
    assert spec.runtime_env["XLA_FLAGS"].split() == ["--other-flag", "--xla_gpu_enable_command_buffer="]
    assert spec.runtime_env["EJKERNEL_TRITON_CACHE_DIR"]
    recipe = config_to_dict(config)
    cpu = acceptance.test_paths(spec, recipe, resolved_backend="fused", cpu=True)
    gpu = acceptance.test_paths(spec, recipe, resolved_backend="fused", cpu=False)
    assert "scaffolds/transformer/tests/test_b1_dispatch.py" in cpu
    assert "scaffolds/transformer/tests/test_fused_b1.py" in gpu
    assert not any("unnormalized_fused" in path for path in gpu)


@pytest.mark.parametrize("learned", [False, True])
def test_model_routes_projected_coefficients_and_radius_to_triton(monkeypatch, learned):
    # Exercise the actual parameter owner, projections and dispatch on CPU. GPU
    # acceptance separately compares the invoked kernel's values and gradients.
    monkeypatch.setattr(selection, "_runtime_platform", lambda: "cuda")
    monkeypatch.setattr(selection, "_cuda_compute_capabilities", lambda: ("9.0",))
    calls = []

    def check(q, k, v, coefficients, radius, *, precision, bf16_cotangent):
        assert bf16_cotangent
        assert precision == b1.FUSED_PRECISION
        assert q.shape == k.shape == v.shape == (1, 2048, 2, 64)
        assert q.dtype == k.dtype == v.dtype == jnp.bfloat16
        assert coefficients.dtype == radius.dtype == jnp.float32
        calls.append((coefficients, radius))
        return jnp.zeros_like(v, dtype=jnp.float32)

    monkeypatch.setattr(backends, "fused_b1", SimpleNamespace(attention=check), raising=False)
    config = _recipe(learned=learned)
    state = create_state(config, jax.random.key(42))
    model = nnx.merge(state.graphdef, state.params)
    model(jnp.zeros((1, 2048), dtype=jnp.int32))
    (coefficients, radius), = calls
    np.testing.assert_array_equal(coefficients, np.broadcast_to([1., 0.], (1, 2048, 2, 2)))
    np.testing.assert_allclose(radius, [6., 6.], rtol=1e-6)
