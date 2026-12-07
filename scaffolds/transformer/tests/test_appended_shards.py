from copy import deepcopy

import pytest

from scaffolds.transformer.data.packed import verify_appended_shards


def test_appended_training_requires_exact_checksummed_prefix():
    parent = dict(format="ofm-packed-sequences", version=1, dtype="uint16", sequence_length=65,
                  num_sequences=3, shards=[dict(sha256="1"*64, sequence_start=0, num_sequences=3)])
    extended = deepcopy(parent)
    extended["shards"].append(dict(sha256="2"*64, sequence_start=3, num_sequences=5))
    extended["num_sequences"] += 5
    verify_appended_shards(parent, extended)
    with pytest.raises(ValueError):
        verify_appended_shards(parent, parent)
    for field, value in (("sha256", "3"*64), ("sha256", None), ("sequence_start", 1), ("num_sequences", 2)):
        bad = deepcopy(extended)
        bad["shards"][0][field] = value
        with pytest.raises(ValueError):
            verify_appended_shards(parent, bad)


def test_saved_config_without_append_option_remains_resumable():
    from scaffolds.transformer.configs import Config, config_to_dict
    from scaffolds.transformer.configs.loader import config_dicts_equal

    current = config_to_dict(Config())
    old = deepcopy(current)
    del old["continuation"]["allow_appended_train_shards"]
    assert config_dicts_equal(old, current)
    current["continuation"]["allow_appended_train_shards"] = True
    assert not config_dicts_equal(old, current)
