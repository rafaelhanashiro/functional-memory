"""Compare nested training scans with independently recomputed, full-batch gradients."""
import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from scaffolds.transformer.configs import Config, ModelConfig, validate_config
from scaffolds.transformer.training import loop
from scaffolds.transformer.training.coefficient_substeps import probe_losses
from scaffolds.transformer.training.optim import split_coefficient_params
from scaffolds.transformer.training.state import create_state


def small_config(family, mode):
    config = Config()
    query = family != "static"
    sos = family == "sos"
    config.model = ModelConfig(
        vocab_size=16, max_seq_len=4, num_layers=1, hidden_size=8, num_heads=2, num_kv_heads=2,
        qk_head_dim=2, value_head_dim=4, intermediate_size=12, attention_backend="blocked",
        attention_degree=4, attention_normalization=False, attention_output_scaling="head_rms_norm",
        attention_coefficients="learned", attention_coefficient_sharing="per_head",
        attention_coefficient_conditioning="query" if query else "static",
        attention_coefficient_activation="tanh" if query else "identity",
        attention_coefficient_parameterization="sum_of_squares" if sos else "direct",
        attention_score_transform="softplus" if sos else "identity",
        attention_score_prefactor="exp" if sos else "none",
        attention_coefficient_kernel_weight_decay=query,
        qk_norm=True, qk_norm_type="rms_norm", qk_norm_sharing="per_layer", qk_norm_head_scale=True,
    )
    config.data.synthetic_vocab_size, config.data.sequence_length, config.data.batch_size = 16, 5, 8
    config.train.micro_batch_size = 1
    config.train.dtype = "float32"
    config.train.eval_every, config.train.eval_batches, config.train.ckpt_every, config.train.log_every = 2, 1, 2, 1
    config.optim.total_steps, config.optim.warmup_steps = 4, 0
    config.optim.learning_rate, config.optim.min_learning_rate = 0.005, 0.005
    config.optim.grad_clip_norm = 0.01
    config.optim.coefficient_substeps, config.optim.coefficient_batch_mode = 4, mode
    validate_config(config)
    return config


def assert_trees_close(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-4)


@pytest.mark.parametrize("family,mode", [("static", "split"), ("query", "repeat"), ("sos", "split")])
def test_matches_recomputed_gradients_and_fixed_backbone_probes(family, mode):
    config = small_config(family, mode)
    state = create_state(config, jax.random.PRNGKey(0))
    batch = jax.random.randint(jax.random.PRNGKey(1), (8, 5), 0, 16)
    heldout = (batch + 3) % 16
    rngs = jax.random.split(jax.random.PRNGKey(2), 8)
    actual, loss, numerical, stats, metrics, history = loop.accumulated_train_step(
        state, batch[:, None], rngs, check_all_gradients=True, collect_telemetry=True)
    assert int(actual.step) == 1 and stats
    coeffs, backbone = split_coefficient_params(state.params)
    opt = state.opt_state.coefficients
    backbone_grads, norms, losses = [], [], []
    forward = jax.jit(loop.loss_and_grads)
    snapshots = [state]
    for i in range(4):
        subset = batch if mode == "repeat" else batch[2*i:2*i+2]
        nll, grads = forward(snapshots[-1], subset, rngs[0])
        dc, db = split_coefficient_params(grads)
        backbone_grads.append(db)
        norms.append(float(optax.tree.norm(dc)))
        losses.append(float(nll))
        delta, opt = state.tx.coefficients.update(dc, opt, coeffs)
        coeffs = optax.apply_updates(coeffs, delta)
        assert_trees_close(jax.tree.map(lambda x: x[i], history), coeffs)
        snapshots.append(state.replace(params=nnx.merge_state(coeffs, backbone)))
    average = jax.tree.map(lambda *xs: sum(xs) / 4, *backbone_grads)
    delta, opt_b = state.tx.backbone.update(average, state.opt_state.backbone, backbone)
    assert_trees_close(actual.params, nnx.merge_state(coeffs, optax.apply_updates(backbone, delta)))
    assert_trees_close(actual.opt_state, state.opt_state._replace(coefficients=opt, backbone=opt_b))
    np.testing.assert_allclose(metrics["nll"], losses, rtol=1e-5)
    np.testing.assert_allclose(loss, np.mean(losses), rtol=1e-5)
    np.testing.assert_allclose(numerical[1], max(*norms, float(optax.tree.norm(average))), rtol=1e-4)
    probe = probe_losses(state, history, batch, heldout, loop.eval_step)
    for key, sample in (("train_nll", batch), ("heldout_nll", heldout)):
        expected = [loop.eval_step(s, sample) for s in snapshots]
        np.testing.assert_allclose(probe[key], expected, rtol=1e-5)


def test_validation_and_resume(tmp_path):
    config = small_config("query", "repeat")
    config.train.workdir = tmp_path
    config.train.micro_batch_size = config.data.batch_size
    interrupted = loop.run_training(config, stop_after_step=2, audit_checkpoint=True)
    resumed = loop.run_training(config, audit_checkpoint=True)
    first, second = interrupted["checkpoint_audit"], resumed["checkpoint_audit"]
    assert first["final_state_sha256"] == first["checkpoint_state_sha256"] == second["start_state_sha256"]
    assert first["next_update"] == second["first_update"]
    records = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in records] == [2, 4]
    for row in records:
        sub = row["coefficient_substeps"]
        assert sub["window_updates"] == 2 and sub["mode"] == "repeat"
        assert sub["coefficient_updates"] == 4 * row["step"]
        assert sub["backbone_updates"] == row["step"]
        assert len(sub["mean"]["coefficient_gradient_norm"]) == 4
        for losses in sub["probe"].values():
            assert len(losses) == 5 and np.isfinite(losses).all()
