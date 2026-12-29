import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from experiments.time_series_bea import prepare, status
from experiments.time_series_bea.prepare import MODELS, PANELS, decoder, recipe
from experiments.time_series_bea.run import batches, fit, resume
from scaffolds.transformer.models.architectures.patch_decoder import Decoder, PatchDecoder
from scaffolds.transformer.training import forecast, patch_forecast as patch
from scaffolds.transformer.training.checkpointing import state_sha256


def test_protocol():
    for mode in MODELS:
        c = recipe(mode)
        m = decoder(c)
        assert m.mechanism == mode and m.heads == 10 and m.width == 640 and m.layers == 20
        assert m.patch == 8 and m.horizon == 128 and c["model"]["max_seq_len"] == 2048
        assert c["data"]["batch_size"] * 2048 * c["optim"]["total_steps"] == 3_276_800_000
        assert m.scale == (1 if mode in ("softmax", "exp_hrms") else 1/6)
        assert m.dtype == "bfloat16" and m.remat
    assert list(batches(lambda i: i, 4, 13)) == list(range(4, 13))


def test_finer_patches():
    assert set(PANELS[4]) == set(MODELS) | {"exp_l2", "exp_geom"}
    for mode in PANELS[4]:
        c = recipe(mode, patch=4)
        d = decoder(c)
        assert d.require_fused and d.patch == 4 and d.horizon == 128
        assert c["data"]["sequence_length"] == c["model"]["max_seq_len"] == 4096
        assert c["data"]["dataset_config"]["context"] == 4096 * d.patch
        assert c["data"]["batch_size"] == 32
        assert c["optim"] == recipe("softmax")["optim"]
        if mode in MODELS:
            old = recipe(mode)
            old["data"]["sequence_length"] = old["model"]["max_seq_len"] = 4096
            old["data"]["dataset_config"]["patch"] = 4
            assert c == old
        else:
            matched = recipe(mode.replace("exp_", "tpa_"), patch=4)
            matched["model"].update(attention_kernel=mode, attention_score_transform="exp")
            assert c == matched


def test_p4_matched_token_budget():
    for mode in PANELS[4]:
        cfg = recipe(mode, 4, tokens=2048)
        assert cfg["data"]["dataset_config"]["context"] == 8192
        assert cfg["data"]["sequence_length"] == cfg["model"]["max_seq_len"] == 2048
        assert decoder(cfg).remat and decoder(cfg).dot_precision == "mixed"
        assert cfg["data"]["batch_size"] * 2048 * cfg["optim"]["total_steps"] == 3_276_800_000
        other = recipe(mode, 4)
        other["data"]["dataset_config"]["context"] = 8192
        other["data"]["sequence_length"] = other["model"]["max_seq_len"] = 2048
        assert other == cfg
    with pytest.raises(ValueError, match="Unsupported forecast panel"):
        recipe("softmax", 8, tokens=4096)


def test_p4_panels_are_independent(tmp_path, monkeypatch):
    # Use the same mechanism in both panels to exercise the allocation key.
    for module in (prepare, status):
        monkeypatch.setattr(module, "STUDY", tmp_path)
        monkeypatch.setattr(module, "PANELS", {4: ("softmax",)})
        monkeypatch.setattr(module, "load_run", lambda _: {"status": "planned", "receipt": {}})
    monkeypatch.setattr(prepare, "identities", lambda _: {})
    monkeypatch.setattr(prepare, "regenerate_index", lambda _: None)
    monkeypatch.setattr(prepare, "names", lambda _: [])
    monkeypatch.setattr(prepare, "BatchSampler",
                        lambda _: SimpleNamespace(manifest={"profile": "full", "corpora": []}))
    sweep = tmp_path / "sweep.yaml"
    sweep.write_text("run_ids: []")

    def create(study, config, *, label, defer_index):
        run = study / "runs" / label
        run.mkdir(parents=True)
        (run / "config.yaml").write_text(yaml.safe_dump(config))
        state = yaml.safe_load(sweep.read_text())
        state["run_ids"].append(label)
        sweep.write_text(yaml.safe_dump(state))
        return run

    monkeypatch.setattr(prepare, "create_run", create)
    prepare.allocate(tmp_path, 4)
    original = tmp_path / "runs/p4_softmax/config.yaml"
    original.write_text(yaml.safe_dump(recipe("softmax", 4, dot_precision="split")))
    prepare.allocate(tmp_path, 4, tokens=2048)
    prepare.allocate(tmp_path, 4, tokens=2048)
    assert len(yaml.safe_load(sweep.read_text())["run_ids"]) == 2
    assert status.progress(4)["softmax"][0] == "p4_softmax"
    name = status.progress(4, tokens=2048)["softmax"][0]
    assert name == "p4_t2048_softmax"
    assert decoder(yaml.safe_load(original.read_text())).dot_precision == "split"
    new = yaml.safe_load((tmp_path / "runs" / name / "config.yaml").read_text())
    assert new == recipe("softmax", 4, tokens=2048)


def test_fused_product_precision_and_checkpointing():
    for patch_size, modes in PANELS.items():
        for mode in modes:
            old = recipe(mode, patch_size, dot_precision="split")
            assert "attention_dot_precision" not in old["model"]
            assert decoder(old).dot_precision == "split" and decoder(old).remat
            for remat in (True, False):
                new = recipe(mode, patch_size, gradient_checkpointing=remat)
                cfg = decoder(new)
                assert cfg.require_fused and cfg.dot_precision == "mixed" and cfg.remat == remat
                assert new["data"] == old["data"] and new["optim"] == old["optim"]
    with pytest.raises(ValueError):
        recipe("softmax", 4, dot_precision="unknown")


def test_causal_welford():
    x = np.array([[np.nan, np.nan, 1000001., 1000002., 1000003., np.nan, 0., -1.]])
    mask = np.isfinite(x)
    feats, valid, mean, scale, count = patch.inputs(jnp.asarray(x), jnp.asarray(mask), 2)
    np.testing.assert_array_equal(valid, [[False, True, True, True]])
    np.testing.assert_array_equal(count[0, :, 0], [0, 2, 3, 5])
    np.testing.assert_array_equal(feats[0, 0], [0, 0, 1, 1, 0, 0])
    for i in range(1, 4):
        prefix = x[0, :2*(i+1)]
        np.testing.assert_allclose(mean[0, i, 0], np.nanmean(prefix), rtol=1e-6)
        np.testing.assert_allclose(scale[0, i, 0], np.nanstd(prefix), rtol=1e-6)
    assert np.isfinite(feats).all()


def test_dense_loss_masks_and_scale():
    # The first origin has only one observation. At the second, one valid
    # target has raw residual 2 and the full observed window has variance 1.25.
    valid = jnp.array([[False, True, True, True, True, False]])
    x = jnp.array([[0., 0., 1., 2., 3., jnp.nan]])
    shape = (1, 2, 1)
    sigma = jnp.array([[[.2], [1.]]])
    mean = jnp.ones(shape)
    count = jnp.array([[[1], [3]]])
    raw = jnp.zeros((1, 2, 2, 10))
    f = lambda out: patch.objective(out, x, valid, mean, sigma, count, 2)
    error = 2 / np.sqrt(1.25)
    np.testing.assert_allclose(f(raw), .5 * error**2 + error, rtol=1e-6)
    grad = jax.grad(f)(raw)
    assert np.isfinite(grad).all() and not grad[0, 0].any() and not grad[0, 1, 1].any()
    assert (grad[0, 1, 0] < 0).all()


@pytest.mark.parametrize("mode", PANELS[4])
def test_causality_and_identical_shared_weights(mode):
    def make(name):
        return PatchDecoder(Decoder(name, 2, 16, 2, patch=2, horizon=3, dtype="float32"), seed=11)
    network = make(mode)
    reference = make("softmax")
    np.testing.assert_array_equal(network.layers.attention.q_proj.kernel[...],
                                  reference.layers.attention.q_proj.kernel[...])
    np.testing.assert_array_equal(network.output_proj.kernel[...], reference.output_proj.kernel[...])
    x = jnp.arange(12, dtype=jnp.float32)[None, :]
    mask = jnp.arange(12)[None, :] >= 4
    def forecast_all(v):
        tok, valid, mean, sigma, _ = patch.inputs(v, mask, 2)
        return mean[..., None] + sigma[..., None] * network(tok, valid)
    y = forecast_all(x)
    assert y.shape == (1, 6, 3, 10) and np.isfinite(y).all()
    np.testing.assert_allclose(y[:, :4], forecast_all(x.at[:, 8:].set(-1000.))[:, :4], atol=1e-6)
    np.testing.assert_allclose(y, forecast_all(x.at[:, :4].set(1000.)), atol=1e-6)


def test_update_checkpoint_resume(tmp_path):
    cfg = Decoder("tpa_geom", 2, 16, 2, patch=2, horizon=4, dtype="float32")
    config = recipe("tpa_geom")
    config["optim"].update(total_steps=4, warmup_steps=1)
    config["train"].update(log_every=1, save_every=2)
    first, rate = patch.initialize(cfg, 11, config["optim"])
    update, predict, _ = patch.functions(first.graphdef, cfg)

    def sample(i):
        x = np.random.default_rng(i).normal(size=(2, 12)).astype(np.float32)
        return x, np.ones_like(x, bool)
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        (folder / "checkpoints").mkdir(parents=True)
    pilot = forecast.pilot(first, update, lambda p,x: predict(p, x[:, :-4], sample(0)[1][:, :-4]),
                           sample(0), tmp_path)
    assert pilot["status"] == "passed"
    full = fit(a, first, update, sample, rate, [], config, None)
    fit(b, first, update, sample, rate, [], {**config, "optim": {"total_steps": 2}}, None)
    restored, rows = resume(b, first)
    replay = fit(b, restored, update, sample, rate, rows, config, None)
    assert state_sha256(full) == state_sha256(replay)
    assert sorted(p.name for p in (b / "checkpoints").iterdir()) == ["4"]
    assert json.loads((b / "metrics.jsonl").read_text().splitlines()[-1])["step"] == 4
    (b / "checkpoints/4/state.msgpack").write_bytes(b"bad data")
    with pytest.raises(ValueError, match="checksum"):
        resume(b, first)



def test_flat_history_jump_uses_window_scale_only_for_loss():
    values = jnp.array([[0., 0., 0., 0., 3000., 3000.]])
    obs = jnp.ones(values.shape, dtype=bool)
    _, _, mean, sigma, count = patch.inputs(values[:, :-2], obs[:, :-2], 2)
    raw = jnp.zeros((1, 2, 2, 10))
    np.testing.assert_allclose(sigma, 1e-6)
    loss = patch.objective(raw, values, obs, mean, sigma, count, 2)
    err = 3000 / np.std([0., 0., 0., 0., 3000., 3000.])
    np.testing.assert_allclose(loss, (.5 * err**2 + err) / 2, rtol=1e-6)


def test_extreme_prefix_and_window_match_binary_change_of_units():
    # Mimic the Bitcoin series at step 786. Each patch and the merge of
    # patch means would overflow if the original units were squared in FP32.
    values = jnp.array([[0., 0., 1., 3., 4., 8., 13., 17., 6., 10.]], jnp.float32)
    mask = jnp.arange(values.shape[1])[None, :] >= 2
    raw = jnp.linspace(-1., 1., 80).reshape(1, 4, 2, 10)

    @jax.jit
    def evaluate(x):
        feats, _, mean, sigma, count = patch.inputs(x[:, :-2], mask[:, :-2], 2)
        loss, grad = jax.value_and_grad(patch.objective)(
            raw, x, mask, mean, sigma, count, 2)
        return feats, mean, sigma, loss, grad

    unit = 2.0**63
    f, mu, sd, loss, grad = evaluate(values * unit)
    ref = evaluate(values)
    for actual, expected in zip((f, mu / unit, sd[:, 1:] / unit, loss, grad),
                                (ref[0], ref[1], ref[2][:, 1:], ref[3], ref[4])):
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=2e-6)
    np.testing.assert_allclose(sd[0, 0], 1e-6)
    np.testing.assert_allclose(sd[0, -1], np.std(np.array(values[0, 2:-2], np.float64) * unit),
                               rtol=2e-6)
    np.testing.assert_array_equal(f[:, :2], evaluate((values * unit).at[:, 4:].set(0.))[0][:, :2])


def test_extreme_future_only_preserves_floor_and_loss():
    x = jnp.array([[0., 0., 0., 0., 2e20, 2e20]])
    obs = jnp.ones_like(x, dtype=bool)
    _, _, mu, sd, count = patch.inputs(x[:, :-2], obs[:, :-2], 2)
    np.testing.assert_allclose(sd, 1e-6)
    raw = jnp.zeros((1, 2, 2, 10))
    loss, grad = jax.value_and_grad(patch.objective)(raw, x, obs, mu, sd, count, 2)
    err = 2e20 / np.std(np.array(x, np.float64))
    np.testing.assert_allclose(loss, (.5 * err**2 + err) / 2, rtol=1e-6)
    assert np.isfinite(grad).all()
