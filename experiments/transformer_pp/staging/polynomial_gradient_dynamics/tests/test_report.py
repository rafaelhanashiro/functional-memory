import json

import pytest

from experiments.transformer_pp.staging.polynomial_gradient_dynamics.report import (
    BEGIN, END, HERE, dynamics_table, generated_tables, paired_loss, signed_value_table,
)


def test_paired_interval_uses_within_sequence_differences():
    mean, lo, hi = paired_loss([2, 11, 101], [1, 10, 100])
    assert (mean, lo, hi) == (1, 1, 1)
    mean, lo, hi = paired_loss([2, 4, 6], [1, 2, 3])
    assert mean == 2
    assert (lo, hi) == pytest.approx((0.8684143, 3.1315857))


def test_published_tables_reproduce():
    committed = (HERE / "README.md").read_text().split(BEGIN)[1].split(END)[0].strip()
    assert generated_tables() == committed


def test_dynamics_table_preserves_factorial_units_and_uses_all_heads(tmp_path):
    static = {"raw": [[[1, 1, 3], [1, 1, 5]]]}
    query = {"effective_summary": {
        "mean": [[[1, 0.8, 0.65], [1.2, 1.4, 0.8]]],
        "std": [[[0.1, 0.2, 0.2], [0.3, 0.5, 0.3]]],
    }}
    runs = {}
    for role, coefficients in (("learned_static_parent", static), ("static_dynamics", static),
                               ("query_dynamics", query)):
        path = tmp_path / f"{role}.jsonl"
        path.write_text(json.dumps({"step": 400, "attention_diagnostics": {"coefficients": coefficients}}) + "\n")
        runs[role] = {"run_id": role, "sources": {"metrics.jsonl": {"path": path.name}}}
    result = dynamics_table(runs, tmp_path, [400], [2])
    assert result.splitlines()[-1] == "| 400 | 4.000 / 4.000 | 0.250 | 0.350 |"


def test_signed_value_table_pools_mass_and_vector_energy_before_ratios():
    models = {role: {"parent_run_id": role + "-source", "checkpoint_step": step}
              for role, step in (("prefix", 500), ("trainable", 2000), ("frozen", 2000))}
    evaluation = {"sequence_indices": [0, 10], "models": models}
    # The two aligned sequences have unequal absolute mass and output energy.
    rows = []
    for role, model in models.items():
        for i, ix in enumerate(evaluation["sequence_indices"]):
            stats = {"row_count": 2, "causal_entry_count": 4, "negative_entry_count": 1,
                     "negative_mass": 2, "absolute_mass": [4, 12][i], "mass_row_count": 2,
                     "negative_mass_fraction_sum": 1, "full_sq": [4, 12][i], "negative_sq": [1, 3][i],
                     "full_nonzero_count": 2, "negative_norm_ratio_sum": 1,
                     "post_nonzero_count": [1, 2][i], "post_relative_change_sum": [0.5, 1.75][i],
                     "post_change_over_10pct_count": [0, 1][i], "cosine_row_count": 2, "post_cosine_sum": 2,
                     "post_full_sq": 2, "post_difference_sq": 1}
            rows.append({"condition": role, "sequence_index": ix, "sequence_sha256": str(ix),
                         "parent_run_id": model["parent_run_id"], "checkpoint_step": model["checkpoint_step"],
                         "sufficient_statistics": {key: [[value]] for key, value in stats.items()}})
    result = signed_value_table(list(reversed(rows)), evaluation)
    assert result.splitlines()[-1] == "| Frozen coefficients (step 2,000) | 25% | 25% | 50% | 50% | 75% | 33.33% |"
    rows[-1]["sequence_sha256"] = "different"
    with pytest.raises(ValueError, match="different held-out sequences"):
        signed_value_table(rows, evaluation)
