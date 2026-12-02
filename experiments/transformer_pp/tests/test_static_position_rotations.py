import csv
import io
import json

import jax.numpy as jnp
import numpy as np

from experiments.transformer_pp.evaluate_static_position_rotations import Angles, compare_vectors


def test_angles_across_scale_at_zero_and_at_both_poles():
    a = jnp.asarray([[1., 0.], [1., 0.], [1., 0.], [1., 0.], [0., 0.], [1e21, 0.]])
    b = jnp.asarray([[2., 0.], [-2., 0.], [0., 2.], [1., 1e-5], [1., 0.], [1e21, 1e17]])
    angles, _, _ = compare_vectors(a, b)
    np.testing.assert_allclose(angles, [0., 180., 90., np.degrees(1e-5), np.nan, np.degrees(1e-4)], rtol=1e-5)


def test_group_counts_quantiles_and_largest_row(tmp_path):
    result = Angles(tmp_path, "normalized", (4, 2, 2, 1))
    for layer in range(2):
        for seq in range(2):
            angles = np.array([1., 2., 3., 4.], np.float32).reshape(1, 4, 1) + seq + layer
            if layer == seq == 1:
                angles[0, 2, 0] = 176.
                angles[0, 0, 0] = np.nan
            rms = np.ones_like(angles)
            result.append(layer, seq, angles, rms, rms, .1*rms, .001)
    csv_out = io.StringIO()
    writer = csv.DictWriter(csv_out, fieldnames=["space","position",*result.counts])
    out = io.StringIO()
    result.emit(writer, out)
    rows = {v["group"]: v for v in map(json.loads, out.getvalue().splitlines())}
    assert rows["first"]["valid"] == 3 and rows["first"]["undefined"] == 1
    assert rows["later"]["gt_90"] == rows["2_3"]["gt_175"] == 1
    assert rows["later"]["total"] == 12 and rows["all"]["max_deg"] == 176
    max_row = rows["later"]["maximum_row"]
    assert (max_row["layer"], max_row["sequence"], max_row["position"], max_row["head"]) == (1, 1, 2, 0)
    assert rows["later"]["quantiles_deg"]["p50"] == np.median(result.values[1:])
