import csv
import hashlib
import json

import numpy as np
import pytest
import yaml

from results.bottom_up.fixed_scores import summarize as results
from scaffolds.records.selections import refresh_selection


def point(i, weights):
    return dict(step=i, examples=i * 64, relative_weights=weights, population_kl=.01)


def test_streak_requires_five_logged_points_through_the_end():
    near = [1., 8.5, 9.2]
    far = [1., 9., 7.9]
    rows = [point(i, w) for i, w in enumerate([near, near, far, near, near, near, near, near])]
    assert results.tolerance_milestones(rows, results.TARGETS["redundant"], .1, 5) == (0, 3 * 64)
    assert results.tolerance_milestones(rows[:-1], results.TARGETS["redundant"], .1, 5) == (0, None)
    assert results.tolerance_milestones(rows[3:] + [point(8, far)], results.TARGETS["redundant"], .1, 5) == (3 * 64, None)
    target = results.TARGETS["redundant"]
    assert results.tolerance_milestones([point(i, near) for i in range(5)], target, .1, 5) == (0, 0)
    assert results.tolerance_milestones([point(0, far), point(1, near)], target, .1, 5) == (64, None)
    assert results.tolerance_milestones([point(0, far)], target, .1, 5) == (None, None)


@pytest.mark.parametrize("rule,kl", [("independent", 0.), ("redundant", .098000609)])
def test_best_exponential_obeys_moment_equation(rule, kl):
    weights, optimum_kl = results.exponential_optimum(rule)
    target = np.asarray(results.TARGETS[rule])
    scores = np.arange(3)
    assert weights[2] == pytest.approx(weights[1] ** 2)
    assert np.average(scores, weights=weights) == pytest.approx(np.average(scores, weights=target))
    assert optimum_kl == pytest.approx(kl, abs=1e-8)


def test_regeneration_reports_incomplete_and_never_reached_seeds(tmp_path):
    directory = tmp_path / "results/bottom_up/fixed_scores"
    directory.mkdir(parents=True)
    selection = dict(study="experiments/bottom_up", runs=[],
                     analysis=dict(relative_weight_tolerance=.1, min_remaining_evaluations=5))
    for rule, weights in results.TARGETS.items():
        for model in results.MODELS:
            for seed in range(3):
                rid = f"{rule}-{model}-{seed}"
                identity = dict(rule=rule, model=model, seed=seed)
                selection["runs"].append(dict(run_id=rid, **identity))
                run = tmp_path / "experiments/bottom_up/runs" / rid
                run.mkdir(parents=True)
                recipe = dict(fixed_scores=identity, data=dict(batch_size=64),
                              optim=dict(total_steps=9), train=dict(eval_every=2))
                (run / "config.yaml").write_text(yaml.safe_dump(recipe))
                failed = model == "poly4" and seed == 2
                (run / "record.json").write_text(json.dumps(dict(status="numerical_failure" if failed else "complete")))
                if not failed:
                    measured = weights if seed != 1 else [1., 1., 1.]
                    (run / "metrics.jsonl").write_text("".join(json.dumps(point(i, measured)) + "\n" for i in (0, 2, 4, 6, 8, 9)))
    (directory / "selection.yaml").write_text(yaml.safe_dump(selection))
    refresh_selection(directory)
    results.summarize(directory)
    with (directory / "by_model.csv").open() as stream:
        redundant_poly = next(row for row in csv.DictReader(stream)
                              if (row["rule"], row["model"]) == ("redundant", "poly4"))
    assert [int(redundant_poly[key]) for key in ("selected", "completed", "sustained")] == [3, 2, 1]
    assert float(redundant_poly["sustained_examples_median"]) == 0
    assert int(redundant_poly["first_in_tolerance"]) == 1
    assert float(redundant_poly["first_in_tolerance_examples_mean"]) == 0
    files = ("learned_weights.png", "summary.csv", "by_model.csv")
    hashes = [hashlib.sha256((directory / name).read_bytes()).digest() for name in files]
    results.summarize(directory)
    assert hashes == [hashlib.sha256((directory / name).read_bytes()).digest() for name in files]

    first = selection["runs"][0]
    run = tmp_path / "experiments/bottom_up/runs" / first["run_id"]
    with (run / "metrics.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="differ from the selection"):
        results.load_runs(directory)
