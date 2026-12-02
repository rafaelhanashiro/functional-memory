import json

import pytest

from experiments.transformer_pp.staging.polynomial_gradient_dynamics.report import (
    BEGIN, END, HERE, dynamics_table, generated_tables, historical_floor_table,
    ordinary_query_sign_crossings, query_spike_sign_crossings, signed_value_table, static_position_rotation_table,
    static_spike_sign_crossings,
)


def test_rotation_rates_use_defined_head_outputs_after_rmsnorm():
    first = dict(space="normalized", group="first", total=100, valid=80, gt_90=2, gt_175=1,
                 quantiles_deg={"p50": 0.2, "p99": 98.0}, max_deg=179.2)
    later = dict(first, group="later", total=1000, valid=1000, gt_90=1, gt_175=0)
    raw = dict(first, space="raw", gt_90=0, gt_175=0)
    lines = static_position_rotation_table([first, later, raw]).splitlines()
    assert "2 (2.5e+04) | 1 |" in lines[2]
    assert "1 (1e+03) | 0 |" in lines[3]
    with pytest.raises(ValueError, match="Invalid rotation counts"):
        static_position_rotation_table([first, dict(later, valid=0)])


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


def test_historical_floor_counts_windows_once_and_clips_by_update(tmp_path):
    (tmp_path / "config.yaml").write_text("model: {rms_norm_eps: 0.000001, num_layers: 2}")
    (tmp_path / "completion.json").write_text('{"final_step": 9}')
    # The first window has clipping and two below-floor layers; the second lands exactly at the floor.
    windows = []
    for start, stop, fraction, a, b in ((0, 3, 1, 1e-6, 5e-5), (3, 5, .5, .001, .002), (5, 9, .5, .1, .0009)):
        windows.append(dict(step=stop, training_window_start_step=start, train_gradient_norm_count=stop-start,
                            train_telemetry_update_count=stop-start, train_gradient_clipped_fraction=fraction,
                            train_telemetry={"layer_00/attention_output_head_rms_min": {"min": a},
                                             "layer_01/attention_output_head_rms_min": {"min": b}}))
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, windows)))
    sources = {name: {"path": name} for name in ("config.yaml", "completion.json", "metrics.jsonl")}
    runs = {role: {"run_id": role, "sources": sources} for role in ("raw_sos_parent", "query_dynamics")}
    settings = dict(rms_threshold=.001, clip_after_update=3)
    rows = historical_floor_table(runs, tmp_path, settings).splitlines()
    assert all(row.endswith("| 2/3 | 1e-06 | 3/6 |") for row in rows[2:])
    with pytest.raises(ValueError, match="cutoff inside a window"):
        historical_floor_table(runs, tmp_path, dict(settings, clip_after_update=4))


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


def test_sign_crossings_distinguish_saturated_batch_rows_from_the_spike_row():
    event = dict(weight_before=.0001, weight_after=-.5, rms_before=.0002, rms_after=1., output_cosine=-.9)
    example = dict(sequence=4, layer=2, head=1, weight_before=-.1, weight_after=.2,
                   rms_before=.01, rms_after=.035, output_cosine=-.95)
    row = dict(update=5117, total=53760, flips=15, saturated_both=53000, saturated_flips=2,
               saturation_floor_multiple=10, event_row=event, saturated_example=example)
    result = query_spike_sign_crossings(row)
    assert "**15 of 53,760**" in result and "**53,000**" in result and "**2** changed" in result
    assert "RMS $\\ge 10\\sqrt{\\epsilon}$" in result
    assert "| Spike row | +0.0001 | -0.5 | 0.0002 | 1 | -0.900000 |" in result
    assert "| Saturated crossing (sequence 4, layer 2, head 1) | -0.1 | +0.2 | 0.01 | 0.035 | -0.950000 |" in result
    no_saturated_flips = query_spike_sign_crossings(dict(row, saturated_flips=0, saturated_example=None))
    assert "**0** changed" in no_saturated_flips and "| Saturated crossing" not in no_saturated_flips
    with pytest.raises(ValueError, match="counts or example"):
        query_spike_sign_crossings(dict(row, flips=1))

def test_ordinary_update_shows_the_batch_and_requires_an_unchanged_state_sign_control():
    example = dict(sequence=3, token_id=93, layer=2, head=6, weight_before=-.5, weight_after=1.25,
                   rms_before=1., rms_after=2.)
    ordinary = dict(same_state=False, update=7500, gradient_norm_pre_clip=.1271, gradient_clip_scale=1.,
                    sequences=256, distinct_first_tokens=194, total=53760, flips=4, saturated_both=53000,
                    saturation_floor_multiple=10, saturated_flips=2, strongest_flip=example)
    control = dict(same_state=True, update=6376, sign_disagreements=0, total=53760, sequences=256, equal_weights=51555)
    text = ordinary_query_sign_crossings([ordinary, control])
    assert "pre-clip gradient norm was 0.1271" in text and "Of 53,000 outputs" in text
    assert "from -0.5 to +1.25" in text and "51,555 weights were bit-identical" in text
    with pytest.raises(ValueError, match="unchanged-state control"):
        ordinary_query_sign_crossings([ordinary, dict(control, sign_disagreements=1)])


def test_static_spikes_distinguish_batch_crossings_from_the_spike_heads():
    head = dict(sequence=2, layer=4, head=10, weight_before=-.001, weight_after=.1,
                rms_before=.0001, rms_after=.1, output_cosine=-.999)
    row = dict(update=1676, kind="spike", global_gradient_norm=2., clip_scale=.5, total=100, flips=3, saturated_both=96, saturated_flips=1,
               saturated_example=head, event_row=head, saturation_floor_multiple=10., floor_rms=.001)
    second = dict(row, update=4279, flips=0, saturated_flips=0, saturated_example=None,
                  event_row=dict(head, rms_before=.001, weight_after=-.1, output_cosine=.999))
    ordinary = dict(second, update=7501, kind="ordinary", global_gradient_norm=.25, clip_scale=1., event_row=None)
    third = dict(second, update=6376, event_row=None)
    targeted = dict(head, rms_before=.002, normalized_cosine=.91)
    winner = dict(sequence=2, head=10, position=0, native_rms=.002)
    target = dict(update=1676, sequence=2, layer=4, head=10, forward=targeted, attribution=targeted,
                  reference_rms=.002, winner_before=winner)
    text = static_spike_sign_crossings([second, ordinary, third, row],
                                       [target, dict(target, update=4279, reference_rms=.1)])
    assert "| 1,676 | Spike | 2 | 0.5 | 3 / 100 | 1 / 96 |" in text
    assert "| 4,279 | Spike | 2 | 0.5 | 0 / 100 | 0 / 96 |" in text
    assert "| 7,501 | Ordinary | 0.25 | 1 | 0 / 100 | 0 / 96 |" in text
    assert text.count("| 6,376 |") == 1
    assert "| 1,676 | 2, 4, 10 | Batch-wide forward | -0.001 → +0.1 | 0.0001 → 0.1 | Yes | -0.999000 |" in text
    assert "| 4,279 | 2, 4, 10 | Batch-wide forward | -0.001 → -0.1 | 0.001 → 0.1 | No | 0.999000 |" in text
    assert "| 1,676 | 2, 4, 10 | Gradient attribution | -0.001 → +0.1 | 0.002 → 0.1 | No | 0.910000 |" in text
    assert "At 1,676 the attribution probe reproduced" in text
    assert "At 4,279 the attribution probe did not reproduce" in text
    with pytest.raises(ValueError, match="Expected distinct static"):
        static_spike_sign_crossings([row, row])
    with pytest.raises(ValueError, match="different static rows"):
        static_spike_sign_crossings([row], [dict(target, head=0)])
