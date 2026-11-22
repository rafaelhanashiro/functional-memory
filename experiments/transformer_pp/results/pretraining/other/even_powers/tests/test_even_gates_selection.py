import csv
from pathlib import Path

import yaml


def test_sigmoid_gate_roles_identify_the_frozen_recipes():
    topic = Path(__file__).resolve().parents[1]
    study = next(parent for parent in topic.parents if (parent / "sweep.yaml").is_file())
    roles = {
        "cosine_half_dk4": ("rms_norm_cosine", "zero", [2, 4, 6, 8]),
        "qk_half_dk4": ("rms_norm", "zero", [2, 4, 6, 8]),
        "qk_taylor_dk4": ("rms_norm", "logit_taylor", [2, 4, 6, 8]),
        "cosine_all_powers_m8_dk4": ("rms_norm_cosine", "zero", list(range(1, 9))),
        "cosine_all_powers_m16_dk4": ("rms_norm_cosine", "zero", list(range(1, 17))),
    }
    selection = yaml.safe_load((topic / "selection.yaml").read_text())
    selected = selection["runs"]
    comparisons = selection["settings"]["cosine_sigmoid_all_powers_dk4"]
    assert comparisons["parity_comparison_at_m8"] == ["cosine_half_dk4", "cosine_all_powers_m8_dk4"]
    assert comparisons["degree_comparison"] == ["cosine_all_powers_m8_dk4", "cosine_all_powers_m16_dk4"]
    with (topic / "summary.csv").open() as stream:
        summary = {row["role"]: row["run_id"] for row in csv.DictReader(stream)}
    for role, (score, bias, orders) in roles.items():
        entry, = (entry for entry in selected if entry["role"] == role)
        assert summary[role] == entry["run_id"]
        config = yaml.safe_load((study / "runs" / entry["run_id"] / "config.yaml").read_text())
        model = config["model"]
        assert model["qk_head_dim"] == 4
        assert model["attention_degree"] == max(orders)
        assert model["attention_coefficient_orders"] == orders
        assert model["attention_coefficient_activation"] == "sigmoid"
        assert model["attention_coefficient_conditioning"] == "query"
        assert model["attention_coefficient_input_normalization"] == "l2"
        assert model["attention_coefficient_input_source"] == "pre_rmsnorm"
        assert model["qk_norm_type"] == score
        assert model["attention_coefficient_sigmoid_bias_initial"] == bias
