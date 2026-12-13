"""Replay an actual test forecast and evaluate two other target intervals on small data."""
import hashlib
import json

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from experiments.etth1 import data, forecast, holdout
from experiments.etth1.prepare import neural_config
from scaffolds.transformer.configs import config_to_dict
from scaffolds.transformer.models.architectures.continuous import create_continuous_state


def test_replay_and_score(tmp_path, monkeypatch):
    monkeypatch.setattr(holdout, "WINDOW", {"context": 32, "horizon": 8})
    for key, stop in dict(train=220, val=300, test=380).items():
        monkeypatch.setitem(data.ENDS, key, stop)
    monkeypatch.setitem(data.SOURCE, "rows", 468)
    rng = np.random.default_rng(6)
    train = rng.normal(size=468).astype(np.float32)
    other = rng.normal(2, 1, size=468).astype(np.float32)
    monkeypatch.setattr(data, "load_series", lambda *args, **kwargs: other)
    cfg = neural_config("static", 11, 32, 8, 1, "residual")
    cfg.model.num_layers = 1
    state = create_continuous_state(cfg, input_dim=1, output_dim=8)
    state = state.replace(step=jnp.asarray(1, dtype=jnp.int32))
    path = tmp_path / "checkpoints" / "1"
    forecast.save(path, state)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config_to_dict(cfg)))
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"step": 1, "val_mse": 0.5}))
    digest = hashlib.sha256((path / "state.msgpack").read_bytes()).hexdigest()
    record = {"selected_checkpoint": {"step": 1, "files": [{"sha256": digest}]}}
    _, predict = forecast.functions(state.graphdef, 1, "residual")
    def score(series, split):
        x, y = data.windows(series, split, 32, 8)
        return forecast.scores(y, forecast.predictions(predict, state.params, x, 64))
    mse, mae = score(train, "test")
    report = {"best_step": 1, "test_mse": mse, "test_mae": mae}
    _, alpha = data.baselines(train, 32, 8)
    reference = {"baselines": {"linear": {"alpha": alpha}}}
    def completed(entry):
        return tmp_path, record, reference if entry["reference"] else report
    monkeypatch.setattr(holdout, "completed", completed)
    recipe = {"data": {"start": 380, "stop": 468}, "reference": {"reference": True},
              "parents": [{"reference": False, "seed": 11, "mechanism": "static", "centering": "residual"}],
              "transfer": {"manifest_sha256": holdout.checksum(holdout.TRANSFER_MANIFEST)}}
    evaluation = holdout.evaluate(recipe, train, None, None)
    assert evaluation["holdout_windows"] == 81
    assert evaluation["transfer_windows"] == 73
    row, = evaluation["forecasts"]
    assert row["mse"] == pytest.approx(score(train, "holdout")[0])
    assert row["transfer"]["mse"] == pytest.approx(score(other, "test")[0])
    assert len(row["disjoint_mse"]) == 11
    assert evaluation["max_abs_test_mse_difference"] < 1e-6
    record["selected_checkpoint"]["files"][0]["sha256"] = "incorrect"
    with pytest.raises(ValueError, match="Checkpoint hash"):
        holdout.evaluate(recipe, train, None, None)
