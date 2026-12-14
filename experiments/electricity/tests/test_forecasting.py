"""Scientific invariants for paired causal supervision, sampling and evaluation."""
from collections import Counter
import jax.numpy as jnp
import numpy as np
import pytest

from experiments.electricity import data, forecast, baselines, prepare
from scaffolds.transformer.models.architectures.continuous import create_continuous_state
from scaffolds.transformer.training import forecast as shared


def test_split_and_evaluation_origins():
    assert len(data.TRAIN_IDS) == 241
    assert len(data.TEST_IDS) == len(data.VAL_IDS) == 40
    assert sorted(np.r_[data.TRAIN_IDS, data.VAL_IDS, data.TEST_IDS]) == list(range(321))
    x = np.broadcast_to(np.arange(26304, dtype=np.float32), (321, 26304))
    for group, start, stop in [("validation", 15360, 17544), ("unseen", 17544, 26304), ("known", 17544, 26304)]:
        for length in data.CONTEXTS:
            test = data.panel(x, group, length, n_train=3)
            assert test.origins[0] == start and test.origins[-1] + 96 <= stop
            assert np.all(np.diff(test.origins) > 96)
            np.testing.assert_array_equal(test.history[:, -1]+1, test.targets[:, 0])
            assert test.history[0, 0] == start - length
            scores = test.scores(test.targets + 1, detail=True)
            assert scores["mse"] == pytest.approx(1/x[0, :15360].astype(float).var())
            assert scores["mase24"] == pytest.approx(1/24)
            assert len(scores["mse_by_lead"]) == 96


def test_sampler_and_replay():
    x = np.broadcast_to(np.arange(26304, dtype=np.float32), (321, 26304))
    with pytest.raises(ValueError):
        data.Sampler(x, data.TEST_IDS, 336)
    sample = data.Sampler(x, data.TRAIN_IDS[:4], 336)
    batches = list(sample.batches(11, 4, 5, 64))
    for (hist, target, scale), other in zip(batches, sample.batches(11, 4, 5, 64), strict=True):
        np.testing.assert_array_equal(hist, other[0])
        np.testing.assert_array_equal(target, other[1])
        np.testing.assert_array_equal(hist[:, -1]+1, target[:, 0])
        assert hist.min() >= 672 and target.max() < data.TRAIN_END
        assert np.isfinite(scale).all()
    assert not np.array_equal(batches[0][0], next(sample.batches(11, 5, 1, 64))[0])
    random = list(sample.batches(11, 4, 5, 64, random_patch=8))
    repeat = list(sample.batches(11, 4, 5, 64, random_patch=8))
    for expected, actual, again in zip(batches, random, repeat, strict=True):
        for lhs, rhs in zip(expected, actual[:3], strict=True):
            np.testing.assert_array_equal(lhs, rhs)
        position = actual[-1]
        np.testing.assert_array_equal(position, again[-1])
        assert position.shape == (64,) and 0 <= position.min() < position.max() < 42


def test_targets_at_every_patch():
    x, y = jnp.arange(336)[None], jnp.arange(336, 432)[None]
    actual = forecast.targets(x, y, 8)
    assert actual.shape == (1, 42, 96)
    for i in range(42):
        np.testing.assert_array_equal(actual[0, i], np.arange(96)+8*(i+1))


@pytest.mark.parametrize("variant", prepare.METHODS)
def test_earlier_forecasts_cannot_see_later_values(variant, tmp_path):
    cfg = prepare.neural(variant, "all", 11, .001, depth=1)
    state = create_continuous_state(cfg, input_dim=8, output_dim=96)
    state = state.replace(step=jnp.asarray(0, dtype=jnp.int32))
    x = np.random.default_rng(10).normal(size=(3, 48)).astype(np.float32)
    x[0] = 0
    x[1] = 8
    changed = x.copy()
    changed[:, 24:] += 1200
    y = np.ones((3, 96), np.float32)
    scale = np.arange(1, 4, dtype=np.float32)
    update, predict, forward, loss = forecast.functions(state.graphdef, 8, "all")
    a = forward(state.params, x, False)
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a[:, :3], forward(state.params, changed, False)[:, :3], atol=1.e-5)
    np.testing.assert_allclose(a[:, 2], predict(state.params, x[:, :24]), atol=2.e-5)
    np.testing.assert_allclose(a[:, -1], predict(state.params, x), atol=2.e-5)
    expected = forecast.targets(x, y, 8)
    np.testing.assert_allclose(loss(state.params, x, y, scale),
                               np.mean(((a-expected)/scale[:, None, None])**2), rtol=1.e-5)
    _, final_predict, _, final_loss = forecast.functions(state.graphdef, 8, "last")
    np.testing.assert_allclose(final_loss(state.params, x, y, scale),
                               np.mean(((a[:, -1]-y)/scale[:, None])**2), rtol=1.e-5)
    np.testing.assert_allclose(predict(state.params, x), final_predict(state.params, x))
    _, _, _, random_loss = forecast.functions(state.graphdef, 8, "random")
    # Averaging a single sampled position over its support recovers the dense loss.
    losses = [random_loss(state.params, x, y, scale, (jnp.arange(len(x)) + i) % a.shape[1])
              for i in range(a.shape[1])]
    np.testing.assert_allclose(np.mean(losses), loss(state.params, x, y, scale), rtol=1.e-5)
    final = jnp.full((len(x),), a.shape[1] - 1)
    np.testing.assert_allclose(random_loss(state.params, x, y, scale, final),
                               final_loss(state.params, x, y, scale), rtol=1.e-5)
    result = shared.pilot(state, update, predict, (x, y, scale), tmp_path)
    assert result["checkpoint_roundtrip"] == "exact"


def test_ridge_translation_and_scale():
    g = np.random.default_rng(7)
    inputs, coef = g.normal(size=(10, 32)), g.normal(size=(32, 96))
    np.testing.assert_allclose(baselines.predict_ridge(inputs*2+20, coef),
                               baselines.predict_ridge(inputs, coef)*2+20)


def test_customer_blocks_are_disjoint_and_change_only_train_and_known():
    x = np.broadcast_to(np.arange(26304, dtype=np.float32), (321, 26304))
    seen = set()
    for offset in range(0, 224, 32):
        ids = data.training_ids(32, offset)
        assert set(ids).isdisjoint(seen)
        seen.update(ids)
        np.testing.assert_array_equal(data.training_ids(8, offset), ids[:8])
        assert data.panel(x, "known", 336, 8, offset).ids == [f"T{i+1}" for i in ids[:8]]
        for group in ("unseen", "validation"):
            assert data.panel(x, group, 336, 8, offset).ids == data.panel(x, group, 336).ids
    assert seen <= set(data.TRAIN_IDS)
    with pytest.raises(ValueError):
        data.training_ids(32, 210)


def test_constant_coordinate_on_flat_history():
    cfg = prepare.neural("query", "last", 23, .0001, depth=2, constant_feature=True)
    state = create_continuous_state(cfg, input_dim=9, output_dim=96)
    state = state.replace(step=jnp.asarray(0, dtype=jnp.int32))
    update, predict, forward, _ = forecast.functions(state.graphdef, 8, "last", constant_feature=True)
    x = np.full((3, 48), 8., np.float32)
    x[1, 8:] = 7.
    x[2] = 0.
    full = forward(state.params, x, False)
    np.testing.assert_allclose(full[:, 0], predict(state.params, x[:, :8]), atol=2.e-5)
    _, stats = update(state, x, np.ones((3, 96), np.float32), np.ones(3, np.float32))
    assert np.isfinite(stats).all()


def test_primary_plan():
    import argparse
    args = argparse.Namespace(baselines=False, customers=[241], offsets=[0], rates=[.0001, .001], seeds=[11, 23, 37],
                              objectives=["all", "last"], methods=prepare.METHODS, degrees=[4],
                              depth=4, width=128, patch=8, context=336, steps=10000, constant_feature=False)
    plan = list(prepare.recipes(args))
    assert len(set(n for n, _ in plan)) == len(plan) == 48
    assert Counter(c["data"]["dataset_config"]["objective"] for _, c in plan) == {"last":24,"all":24}
    for _, cfg in plan:
        assert cfg["data"]["sequence_length"] == 42
        assert cfg["model"]["qk_norm_head_scale"] and cfg["model"]["initialization"]=="transformer_reference"
