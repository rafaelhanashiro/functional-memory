"""CPU checks for the native FLA adapter. The actual attention kernels run in the GPU pilot."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fla")

from experiments.electricity import native, native_recipe


@pytest.mark.parametrize("patch,constant", [(4, False), (8, False), (8, True), (24, False)])
def test_prefix_normalization_and_targets(patch, constant):
    raw = np.random.default_rng(11).normal(size=(4, 432)).astype(np.float32)
    raw[0, :336] = 0.
    raw[1, :40] = 2.
    x, y = torch.from_numpy(raw[:, :336]), torch.from_numpy(raw[:, 336:])
    tokens, mean, scale = native.features(x, patch, constant_feature=constant)
    truth = native.targets(x, y, patch)
    count = 336 // patch
    assert tokens.shape == (4, count, patch + int(constant)) and truth.shape == (4, count, 96)
    if constant:
        np.testing.assert_array_equal(tokens[:, :, -1], np.ones((4, count)))
    for i, end in enumerate(range(patch, 337, patch)):
        prefix = raw[:, :end].astype(np.float64)
        center = prefix.mean(axis=1, keepdims=True)
        spread = np.sqrt(prefix.var(axis=1, keepdims=True) + .01 * (prefix**2).mean(axis=1, keepdims=True) + 1e-6)
        np.testing.assert_allclose(mean[:, i], center, atol=1e-6)
        np.testing.assert_allclose(scale[:, i], spread, atol=1e-6)
        np.testing.assert_allclose(tokens[:, i, :patch], (prefix[:, -patch:] - center) / spread, atol=3e-6)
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


@pytest.mark.parametrize("objective", ["all", "last", "random"])
def test_early_loss(objective):
    class ZeroModel:
        patch_size = 8

        def __call__(self, x, *, last):
            assert last == (objective == "last")
            return torch.zeros((2, 96) if last else (2, 3, 96))

    engine = object.__new__(native.Engine)
    engine.model = ZeroModel()
    engine.objective = objective
    raw = torch.arange(240, dtype=torch.float32).reshape(2, 120)
    scale = torch.tensor([13., 4.])
    positions = torch.tensor([0, 1], dtype=torch.int32) if objective == "random" else None
    actual = engine.loss(raw[:, :24], raw[:, 24:], scale, positions)
    starts = {"all": [[8, 16, 24]] * 2, "last": [[24]] * 2, "random": [[8], [16]]}[objective]
    errors = [raw[b, h:h+96] / scale[b] for b in range(2) for h in starts[b]]
    torch.testing.assert_close(actual, torch.stack(errors).square().mean())


def test_early_recipe():
    control = dict(data=dict(dataset_config=dict(protocol="split_variance", context=336,
                                                 objective="all", patch=8, horizon=96,
                                                 constant_feature=True, customer_offset=32),
                             sequence_length=42, batch_size=64),
                   optim=dict(learning_rate=.0001, total_steps=40000, cosine_decay_steps=40000),
                   train=dict(seed=11, wandb_run_name="electricity-query4-all-l12d384-s11-split-variance",
                              workdir="parent", checkpoint_dir="parent/checkpoints", eval_every=1000),
                   model=dict(hidden_size=384, num_layers=12, num_heads=6, attention_degree=4,
                              attention_coefficient_conditioning="query"))
    recipe = native_recipe.early_recipe(control)
    assert "linear_variant" not in control["data"]["dataset_config"]
    settings, model = recipe["data"]["dataset_config"], recipe["model"]
    assert settings["customer_offset"] == 32 and settings["linear_variant"] == "gdn"
    assert recipe["train"]["wandb_run_name"] == "electricity-gdn-all-l16d320-s11-split-variance"
    assert recipe["train"]["eval_every"] == 1000 and recipe["optim"]["total_steps"] == 40000
    assert not {"workdir", "checkpoint_dir"} & recipe["train"].keys()
    assert (model["num_layers"], model["hidden_size"], model["num_heads"]) == (16, 320, 6)
    assert (model["qk_head_dim"], model["value_head_dim"]) == (40, 80)
    net = native.Forecast(model, ridge=None)
    assert 22_900_000 < sum(p.numel() for p in net.parameters()) < 23_100_000


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("patch,objective,shape,constant", [
    (4, "all", (4, 128), False),
    (24, "last", (4, 128), False),
    (8, "random", (12, 384), True),
])
def test_early_cuda_graph(patch, objective, shape, constant):
    heads = shape[1] // 64
    batch = 64
    recipe = dict(model=native_recipe.gdn_model(heads, shape=shape, positions=336 // patch),
                  train=dict(seed=11), optim=dict(weight_decay=.01, learning_rate=.0001, beta1=.9,
                                                  beta2=.95, eps=1e-8, grad_clip_norm=1., warmup_steps=500,
                                                  min_learning_rate=.00001, cosine_decay_steps=10000),
                  data=dict(batch_size=batch, dataset_config=dict(patch=patch, objective=objective,
                                                                  constant_feature=constant)))
    engine = native.Engine(recipe, ridge=None)
    rng = np.random.default_rng(11)
    inputs = (rng.normal(size=(batch, 336)).astype(np.float32),
              rng.normal(size=(batch, 96)).astype(np.float32), np.ones(batch, np.float32))
    if objective == "random":
        inputs += (rng.integers(336 // patch, size=batch, dtype=np.int32),)
    engine.capture(inputs)
    new = tuple(np.roll(x, 1, axis=0) for x in inputs)
    expected = engine.loss(*(torch.as_tensor(x, device="cuda") for x in new)).detach()
    replay = engine.update(new)
    assert torch.isfinite(replay).all()
    torch.testing.assert_close(replay[0], expected, atol=1e-6, rtol=1e-5)
