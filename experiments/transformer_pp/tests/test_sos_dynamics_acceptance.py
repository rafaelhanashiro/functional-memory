import numpy as np
import pytest

from experiments.transformer_pp import sos_dynamics_acceptance as acceptance
from scaffolds.records import load_run
from scaffolds.transformer.configs import load_config


def test_recipe_accepts_relocated_matching_data_and_checks_scientific_settings(tmp_path, monkeypatch):
    source = acceptance.RUNS / acceptance.SOURCE
    config = load_config(source / "config.yaml")
    config.train.query_gradient_dynamics = True
    config.train.source_commit = "7" * 40
    config.data.train_manifest = tmp_path / "train.json"
    config.data.eval_manifest = tmp_path / "eval.json"
    identity = load_run(source)["data_identity"]
    digests = {config.data.train_manifest: identity["train_manifest_sha256"],
               config.data.eval_manifest: identity["eval_manifest_sha256"]}
    monkeypatch.setattr(acceptance, "manifest_fingerprint", digests.__getitem__)
    acceptance.check_recipe(config)
    config.optim.learning_rate *= .5
    with pytest.raises(ValueError, match="differs from the source"):
        acceptance.check_recipe(config)
    config.optim.learning_rate *= 2
    digests[config.data.train_manifest] = digests[config.data.eval_manifest]
    with pytest.raises(ValueError, match="train manifest differs"):
        acceptance.check_recipe(config)


def test_learned_probe_requires_native_and_geometric_gradients():
    measured = {"nll": 2.}
    for role in ("bias", "amplitude"):
        measured.update({role + "_signed": np.array([-1.]), role + "_abs": np.array([1.5]),
                         role + "_relative_error": 1.e-6, role + "_geometry_relative_error": 1.e-4})
    acceptance.check_measurements(measured)
    for name in ("bias_relative_error", "amplitude_geometry_relative_error"):
        with pytest.raises(ValueError, match=name):
            acceptance.check_measurements({**measured, name: .5})
