"""Checks for customer-wise split variance, historical recipes and held-out scores."""
import numpy as np
import pytest
import yaml

from experiments.electricity import baselines, data, prepare, split_pilot


def test_training_scales_use_only_selected_training_histories():
    series = np.full((321, data.TRAIN_END + 1), np.nan, dtype=np.float32)
    ids = data.TRAIN_IDS[:2]
    series[ids, :data.TRAIN_END] = np.arange(data.TRAIN_END) * np.array([[1], [3]])
    sample = data.Sampler(series, ids, 336)
    x, y, sd = next(sample.batches(11, 1, 1, 1024))
    factor = x[:, 1] - x[:, 0]
    np.testing.assert_allclose(sd, factor * np.arange(data.TRAIN_END).std(), rtol=1.e-6)
    assert np.min(x[:, 0] / factor) < data.CALIBRATION
    assert np.max(y[:, -1] / factor) < data.TRAIN_END
    series[ids[0], :data.TRAIN_END] = 2.
    with pytest.raises(ValueError, match="positive finite"):
        data.Sampler(series, ids, 336)
    with pytest.raises(ValueError, match="protocol"):
        data.Sampler(series, ids, 336, protocol="typo")


@pytest.mark.parametrize("group, count", [("validation", 22), ("unseen", 90), ("known", 90)])
def test_customer_r_squared_on_exact_target_hours(group, count):
    series = np.broadcast_to(np.arange(data.TEST_END, dtype=np.float32), (321, data.TEST_END)).copy()
    series[::2] *= 20
    panel = data.panel(series, group, 336, n_train=4)
    assert len(panel.origins) == count
    target = panel.targets.reshape(len(panel.ids), -1).astype(float)
    np.testing.assert_allclose(panel.sd, target.std(axis=1))
    pred = target.mean(axis=1, keepdims=True) + .5 * (target - target.mean(axis=1, keepdims=True))
    score = panel.scores(pred.reshape(-1, 96), detail=True)
    np.testing.assert_allclose(score["mse"], .25)
    np.testing.assert_allclose(list(score["mse_by_customer"].values()), .25)
    np.testing.assert_allclose(np.mean(score["mse_by_lead"]), .25)
    assert score["standardized_windows"] == len(pred) * count
    assert score["zero_variance_raw_mse"] == {}
    # The skipped 97th hour may be used as history but is never a target.
    series[:, panel.origins[0] + 96] = 1.e8
    changed = data.panel(series, group, 336, n_train=4)
    np.testing.assert_array_equal(panel.sd, changed.sd)
    np.testing.assert_array_equal(panel.targets, changed.targets)


def test_constant_customer_is_reported_separately():
    series = np.broadcast_to(np.arange(data.TEST_END, dtype=np.float32), (321, data.TEST_END)).copy()
    series[data.TRAIN_IDS[0], data.VAL_END:] = 0.
    test = data.panel(series, "known", 336, n_train=2)
    result = test.scores(test.targets + 3., detail=True)
    assert result["zero_variance_raw_mse"] == {test.ids[0]: 9.}
    assert result["standardized_customers"] == 1
    assert result["standardized_windows"] == 90 and result["windows"] == 180
    assert set(result["mse_by_customer_day"]) == set(result["mse_by_customer"]) == {test.ids[1]}
    assert result["mse"] == pytest.approx(9. / test.sd[1]**2)
    assert result["mae"] == pytest.approx(3. / test.sd[1])
    with pytest.raises(ValueError, match="No valid"):
        data.panel(series, "known", 336, n_train=1)


def test_legacy_training_and_scoring_preserve_published_protocol():
    x = np.broadcast_to(np.arange(data.TEST_END, dtype=np.float32), (321, data.TEST_END))
    ids = data.TRAIN_IDS[:2]
    sample = data.Sampler(x, ids, 336, protocol=data.LEGACY)
    history, _, scale = next(sample.batches(11, 1, 1, 64))
    rng = np.random.default_rng([11, 1])
    rng.choice(ids, 64)
    starts = rng.integers(672, 15360 - 432 + 1, 64)
    np.testing.assert_array_equal(history[:, 0], starts)
    np.testing.assert_allclose(scale, np.sqrt(np.mean(np.arange(672)**2)))
    test = data.panel(x, "unseen", 336, protocol=data.LEGACY)
    np.testing.assert_allclose(test.sd, np.arange(15360).std())
    assert "standardized_windows" not in test.scores(test.targets)


def test_pilot_and_manifest_agree():
    assert yaml.safe_load((prepare.STUDY / "sweep.yaml").read_bytes())["dataset"] == data.manifest()
    baseline, *models = split_pilot.recipes()
    assert baseline[1]["protocol"] == data.SPLIT_VARIANCE
    assert "ridge" in baseline[1]["baselines"]
    assert len(models) == 2
    for name, cfg in models:
        settings = cfg["data"]["dataset_config"]
        assert cfg["train"]["wandb_run_name"] == name
        assert settings["protocol"] == data.SPLIT_VARIANCE
        assert cfg["optim"]["total_steps"] == 2 * cfg["train"]["eval_every"]
        assert settings["forecast_mode"] == "direct" and "ridge" not in settings


@pytest.mark.parametrize("protocol", [data.SPLIT_VARIANCE, data.LEGACY])
def test_standalone_ridge_validation_score(monkeypatch, protocol):
    x = np.random.default_rng(12).random((321, data.VAL_END), dtype=np.float32)
    batches = data.Sampler.batches

    def one_batch(self, seed, block, steps, size):
        return batches(self, seed, block, 1, size)

    monkeypatch.setattr(data.Sampler, "batches", one_batch)
    weights, fit = baselines.fit_ridge(x, 336, protocol=protocol)
    validation = data.panel(x, "validation", 336, protocol=protocol)
    pred = baselines.predict_ridge(validation.history, weights)
    assert fit["examples"] == 1024
    assert validation.scores(pred)["mse"] == pytest.approx(min(fit["validation_mse"].values()))
