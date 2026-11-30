from pathlib import Path

import pytest

from experiments.transformer_pp.query_fixed_base_acceptance import check_recipe
from scaffolds.transformer.configs import load_config


@pytest.mark.parametrize("run", ["rbda53543dfea", "r264b770b2b7f"])
def test_resolved_source_is_execution_provenance(run):
    config = load_config(Path(__file__).resolve().parents[1] / "runs" / run / "config.yaml")
    config.train.source_commit = "c" * 40
    check_recipe(config)
    config.train.seed += 1
    with pytest.raises(ValueError, match=r"train\.seed"):
        check_recipe(config)
