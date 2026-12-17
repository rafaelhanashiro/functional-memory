"""CPU checks for the native FLA adapter. The actual attention kernels run in the GPU pilot."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fla")

from experiments.electricity import native, native_recipe


def test_prefix_normalization_and_targets():
    raw = np.random.default_rng(11).normal(size=(4, 432)).astype(np.float32)
    raw[0, :336] = 0.
    raw[1, :40] = 2.
    x, y = torch.from_numpy(raw[:, :336]), torch.from_numpy(raw[:, 336:])
    tokens, mean, scale = native.features(x)
    truth = native.targets(x, y)
    assert tokens.shape == (4, 42, 9) and truth.shape == (4, 42, 96)
    np.testing.assert_array_equal(tokens[:, :, -1], np.ones((4, 42)))
    for i, end in enumerate(range(8, 337, 8)):
        prefix = raw[:, :end].astype(np.float64)
        center = prefix.mean(axis=1, keepdims=True)
        spread = np.sqrt(prefix.var(axis=1, keepdims=True) + .01 * (prefix**2).mean(axis=1, keepdims=True) + 1e-6)
        np.testing.assert_allclose(mean[:, i], center, atol=1e-6)
        np.testing.assert_allclose(scale[:, i], spread, atol=1e-6)
        np.testing.assert_allclose(tokens[:, i, :8], (prefix[:, -8:] - center) / spread, atol=3e-6)
        np.testing.assert_array_equal(truth[:, i], raw[:, end:end + 96])


@pytest.mark.parametrize("peak", [.001, .0001])
def test_schedule(peak):
    config = dict(learning_rate=peak, min_learning_rate=peak / 10, warmup_steps=500, cosine_decay_steps=10000)
    rates = [native.schedule(config, step) for step in range(10001)]
    warm = np.linspace(0, peak, 500, endpoint=False)
    cosine = peak * (.1 + .9 * np.cos(np.linspace(0, np.pi / 2, 9501))**2)
    np.testing.assert_allclose(rates, np.concatenate((warm, cosine)), atol=1e-15, rtol=1e-12)


# Counts include patch/readout, exclude the language-model embedding, and vary
# with head count through the native gates and the shared output RMSNorm.
COUNTS = {
    (4, 128): {1: 870632, 2: 871280, 4: 873152},
    (8, 256): {1: 6895472, 2: 6898048, 4: 6905504},
    (12, 384): {1: 22979648, 2: 22986080, 4: 23004704},
}


@pytest.mark.parametrize("shape", COUNTS)
@pytest.mark.parametrize("heads", [1, 2, 4])
def test_forecast_parameters_and_decay(shape, heads):
    from fla.models.gated_deltanet import GatedDeltaNetModel

    model = native.Forecast(native_recipe.gdn_model(heads, shape=shape), ridge=None)
    assert isinstance(model.backbone, GatedDeltaNetModel)
    assert model.backbone.get_input_embeddings() is None
    for projection in (model.patch, model.readout):
        assert torch.count_nonzero(projection.bias) == 0
        assert projection.weight.detach().std().item() == pytest.approx(.02, rel=.12)
    params = dict(model.named_parameters())
    assert sum(p.numel() for p in params.values() if p.requires_grad) == COUNTS[shape][heads]
    assert all(p.dtype == torch.float32 for p in params.values())
    groups = native.optimizer_parameter_groups(model, .01)
    assignments = [(id(p), group["weight_decay"]) for group in groups for p in group["params"]]
    decay = dict(assignments)
    assert len(assignments) == len(decay) == len(params)
    for name, param in params.items():
        exempt = name.endswith((".bias", ".dt_bias", ".A_log", "norm.weight"))
        assert decay[id(param)] == (0. if exempt else .01), name
